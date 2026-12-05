"""Evaluate the frozen best checkpoint or predict one image."""
import argparse
import itertools
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from common import (MEAN, STD, OUT, amp, cuda_start, det_data, evaluate_pose, make_model, pose_data,
                    predict_detection, read_json, sha256, write_json)
from model import Attention, PROJECT, v3
from src.data.transforms import bbox_center_size, get_affine_matrix, warp_rgb
from src.metrics.decode import crop_to_image, decode_heatmaps, heatmap_to_input


def load_trained():
    done = read_json(OUT / "TRAIN_DONE.json")
    cfg = read_json(OUT / "FROZEN_CONFIG.json")
    path = OUT / "checkpoints" / "best.pth"
    digest = sha256(path)
    if digest != done["checkpoint_sha256"]["best.pth"]:
        raise RuntimeError("Best checkpoint differs from the completed training receipt")
    cuda_start(cfg["seed"])
    model, _ = make_model(cfg)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["cfg"] != cfg or checkpoint["epoch"] != done["best_epoch"]:
        raise RuntimeError("Best checkpoint metadata differs from the frozen run")
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), cfg, checkpoint["epoch"], digest


def dataset_evidence(sets):
    splits = ("train", "val", "test")
    audit = {}
    for key, field in (("ap", "file"), ("ap", "image_id"), ("wb", "file"), ("wb", "video")):
        members = {split: {item[field] for item in sets[key][split]} for split in splits}
        for a, b in itertools.combinations(splits, 2):
            shared = len(members[a] & members[b])
            audit[f"{key}/{field}/{a}-{b}"] = shared
            if shared:
                raise RuntimeError(f"Cross-split overlap detected in {key} {field}: {a}/{b}")
    return audit


def val_cutoffs(model, cfg, sets, path):
    thresholds, curves, pooled_correct = {}, {}, []
    for name, group in sets.items():
        items = group["val"]
        preds, _ = predict_detection(model, cfg, items)
        v3.save_preds(preds, path / f"pred_{name}_val.npz")
        thresholds[name], curves[name] = v3.choose_threshold(items, preds)
        pooled_correct += v3.op_metrics(items, preds, thresholds[name])["_conf_correct"]
    cutoff = float(np.percentile(pooled_correct, 5)) if pooled_correct else 0.0
    result = {"score_thresholds": thresholds, "unknown_threshold": cutoff,
              "n_correct_validation_detections": len(pooled_correct), "threshold_curves": curves}
    write_json(path / "validation_thresholds.json", result)
    return result


def pose_input(rgb, bbox, spec):
    side = spec["input_size"]
    center, extent = bbox_center_size(bbox, 1.0, spec["bbox_padding"])
    affine = get_affine_matrix(center, extent, (side, side))
    crop = warp_rgb(rgb, affine, (side, side))
    array = ((crop.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
    return torch.from_numpy(array).unsqueeze(0).cuda(), affine


def pose_output(output, affine, spec):
    xy, confidence = decode_heatmaps(output.float().cpu().numpy())
    coords = heatmap_to_input(xy[0], spec["input_size"], spec["heatmap_size"])
    return crop_to_image(coords, affine), confidence[0]


def macs_per_image(model, x, pose=False):
    counts = {}
    handles = []

    def count(module, args, out):
        if isinstance(module, nn.Linear):
            return out.numel() * module.in_features
        if isinstance(module, nn.Conv2d):
            return out.numel() * np.prod(module.kernel_size) * (module.in_channels // module.groups)
        if isinstance(module, nn.ConvTranspose2d):
            return args[0].numel() * np.prod(module.kernel_size) * (module.out_channels // module.groups)
        if isinstance(module, Attention):
            q, k = args[:2]
            return 2 * q.shape[0] * q.shape[1] * k.shape[1] * q.shape[2]
        if isinstance(module, nn.MultiheadAttention):
            q = args[0]
            b, length, d = q.shape
            return 4 * b * length * d**2 + 2 * b * length**2 * d
        if isinstance(module, v3.DecoderLayer):
            q, _, k, _, _ = args
            return 2 * q.shape[0] * q.shape[1] * k.shape[1] * q.shape[2]
        if isinstance(module, v3.RegionSpeciesHead):
            tokens, _, boxes, _ = args
            return tokens.numel() * boxes.shape[1]
        return 0

    def hook(name):
        def after(module, args, out):
            if isinstance(module, nn.Linear) and name.endswith(".sa.out_proj"):
                return  # Accounted for with the packed MHA projections.
            value = int(count(module, args, out))
            if value:
                group = "encoder" if name.startswith("backbone.") else name.split(".")[0]
                counts[group] = counts.get(group, 0) + value
        return after

    for name, layer in model.named_modules():
        handles.append(layer.register_forward_hook(hook(name)))
    try:
        with amp():
            result = model.pose(x) if pose else model(x)
        if not pose:
            v3.postprocess(model, result, model.cfg)
    finally:
        for handle in handles:
            handle.remove()
    return {"by_module": counts, "total": sum(counts.values())}


def benchmark(model, cfg, detection_item, pose_dataset):
    torch.cuda.empty_cache()
    output = {}
    for task in ("detector", "pose"):
        is_pose = task == "pose"
        ds = det_data(cfg, [{**detection_item, "boxes": []}])
        pose_ann = pose_dataset.instances[0]
        pose_spec = cfg["pose"]
        call = model.pose if is_pose else model
        if is_pose:
            tensor, _ = pose_input(pose_dataset.get_image(pose_ann["image_id"]), pose_ann["bbox"], pose_spec)
        else:
            tensor = ds[0]["img"].unsqueeze(0).cuda()
        macs = macs_per_image(model, tensor, pose=is_pose)
        for _ in range(5):
            with amp():
                call(tensor)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        forward_ms, e2e_ms = [], []
        for _ in range(20):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with amp():
                prediction = call(tensor)
            end.record()
            end.synchronize()
            forward_ms.append(start.elapsed_time(end))
            del prediction
        for _ in range(12):
            start = time.perf_counter()
            if is_pose:
                inp, affine = pose_input(pose_dataset.get_image(pose_ann["image_id"]), pose_ann["bbox"], pose_spec)
            else:
                inp = ds[0]["img"].unsqueeze(0).cuda()
            with amp():
                prediction = call(inp)
            if not is_pose:
                v3.postprocess(model, prediction, model.cfg)
            else:
                pose_output(prediction, affine, pose_spec)
            torch.cuda.synchronize()
            e2e_ms.append(1000 * (time.perf_counter() - start))
        output[task] = {"input_shape": list(tensor.shape), "forward_ms_median": float(np.median(forward_ms)),
                        "forward_ms_p95": float(np.percentile(forward_ms, 95)), "forward_ms_samples": forward_ms,
                        "end_to_end_ms_median": float(np.median(e2e_ms)), "end_to_end_ms_samples": e2e_ms,
                        "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, "macs": macs}
    return output


def recover_test(model, cfg, sets, dest, pose_dataset):
    """Verify saved raw results and resume after the full inference loops."""
    last_training_write = (OUT / "TRAIN_DONE.json").stat().st_mtime
    paths = [dest / "validation_thresholds.json", dest / "metrics_pose.json", dest / "pred_pose.json"]
    for name in sets:
        paths += [dest / f"metrics_{name}.json", dest / f"pred_{name}_test.npz", dest / f"pred_{name}_val.npz"]
    if any(path.stat().st_mtime < last_training_write for path in paths):
        raise RuntimeError("Saved predictions predate completion of this training run")
    results, predictions = {}, {}
    count = cfg["training"]["det_eval_batch"]
    for name, group in sets.items():
        items = group["test"]
        record = read_json(dest / f"metrics_{name}.json")
        preds = v3.load_preds(dest / f"pred_{name}_test.npz")
        if record["manifest_sha256"] != sha256(v3.MAN / f"{name}_test.json") or len(preds) != len(items):
            raise RuntimeError(f"The saved {name} result does not match the test manifest")
        check, _ = predict_detection(model, cfg, items[:count])
        for saved, fresh in zip(preds[:count], check, strict=True):
            for key in ("boxes", "scores", "probs"):
                np.testing.assert_allclose(saved[key], fresh[key], rtol=1e-5, atol=1e-5,
                                           err_msg=f"Saved {name} outputs differ from the best checkpoint")
        results[name], predictions[name] = record, preds
    pose = read_json(dest / "metrics_pose.json")
    raw_pose = read_json(dest / "pred_pose.json")
    if (pose["annotations_sha256"] != sha256(v3.AP / "annotations" / "ap10k-test-split1.json")
            or len(raw_pose["coords"]) != len(pose_dataset)):
        raise RuntimeError("The saved pose result does not match its test annotations")
    return results, predictions, pose


def evaluate(finish_analysis=False):
    from plots import visualise_test

    model, cfg, epoch, digest = load_trained()
    dest = OUT / "test"
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "metrics.json"
    if receipt.exists():
        metrics = read_json(receipt)
        if metrics["checkpoint_sha256"] != digest:
            raise RuntimeError("The saved test belongs to a different best checkpoint")
        print("Frozen test already completed", flush=True)
        return
    sets = {name: {split: v3.manifest(name + "_" + split) for split in ("train", "val", "test")} for name in ("wb", "ap")}
    overlap = dataset_evidence(sets)
    tests = {name: group["test"] for name, group in sets.items()}
    pose_dataset = pose_data(cfg, "test")
    if finish_analysis:
        print(f"Verifying saved test predictions against best epoch {epoch}", flush=True)
        cal = read_json(dest / "validation_thresholds.json")
        detection, predictions, pose = recover_test(model, cfg, sets, dest, pose_dataset)
    else:
        print(f"Evaluating validation thresholds and all held-out rows from epoch {epoch}", flush=True)
        cal = val_cutoffs(model, cfg, sets, dest)
        detection, predictions = {}, {}
        for name, items in tests.items():
            print(f"Running {name} test on {len(items)} images", flush=True)
            preds, _ = predict_detection(model, cfg, items)
            predictions[name] = preds
            v3.save_preds(preds, dest / f"pred_{name}_test.npz")
            result = v3.evaluate_set(items, preds, cal["score_thresholds"][name], cal["unknown_threshold"])
            detection[name] = {**result, "images": len(items), "boxes": sum(len(x["boxes"]) for x in items),
                               "manifest_sha256": sha256(v3.MAN / f"{name}_test.json")}
            write_json(dest / f"metrics_{name}.json", detection[name])
            print(f"{name} test box AP {result['class_agnostic']['AP50:95']:.5f}", flush=True)
        pose = evaluate_pose(model, cfg, pose_dataset, dest)
        pose["annotations_sha256"] = sha256(v3.AP / "annotations" / "ap10k-test-split1.json")
        write_json(dest / "metrics_pose.json", pose)
    metrics = {"best_epoch": epoch, "checkpoint_sha256": digest, "cross_split_overlaps": overlap,
               "thresholds": {k: v for k, v in cal.items() if k != "threshold_curves"}, "detection": detection,
               "pose": pose, "raw_predictions_reused": finish_analysis}
    print(f"AP-10K rhino OKS AP {metrics['pose']['AP']:.5f}; writing analysis", flush=True)
    metrics["timing_and_macs"] = benchmark(model, cfg, tests["wb"][0], pose_dataset)
    metrics["diagnostics"] = visualise_test(model, cfg, tests, predictions, pose_dataset, cal, dest)
    metrics["source"] = {"project_mount": str(PROJECT), "inference_sha256": sha256(Path(__file__))}
    write_json(receipt, metrics)


def predict_image(path, bbox, dest):
    model, cfg, epoch, digest = load_trained()
    if bbox is None:
        items = [{"file": str(path.resolve()), "boxes": []}]
        results, _ = predict_detection(model, cfg, items)
        result = results[0]
        predictions = {key: value.tolist() for key, value in result.items()}
        predictions["class_names"] = v3.FINE
    else:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(path)
        tensor, affine = pose_input(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bbox, cfg["pose"])
        with amp():
            output = model.pose(tensor)
        xy, scores = pose_output(output, affine, cfg["pose"])
        predictions = {"keypoints_xy": xy.tolist(), "scores": scores.tolist()}
    write_json(dest, {"image": str(path), "checkpoint_epoch": epoch, "checkpoint_sha256": digest, **predictions})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="A local image. Omit to evaluate all official test rows.")
    parser.add_argument("--bbox", nargs=4, type=float, metavar=("X", "Y", "W", "H"), help="Optional box for top-down pose.")
    parser.add_argument("--output", type=Path, default=OUT / "single_image.json")
    parser.add_argument("--finish-analysis", action="store_true", help="Verify and reuse already saved full-test predictions.")
    args = parser.parse_args()
    if args.bbox and (args.image is None or min(args.bbox[2:]) <= 0):
        parser.error("--bbox requires --image and positive W and H")
    if args.image and args.finish_analysis:
        parser.error("--finish-analysis applies to the full test")
    with torch.inference_mode():
        if args.image:
            predict_image(args.image, args.bbox, args.output)
        else:
            evaluate(args.finish_analysis)


if __name__ == "__main__":
    main()
