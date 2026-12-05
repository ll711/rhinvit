"""Held-out V3 detection, AP-10K pose and measured semantic-proxy evaluation."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from core import (BASE, BENCH, CONFIG, MODEL_IDS, POSE_LOSS, RESULTS, batches, checkpoint_path, cuda_init,
                  detect_manifest, digest, load_model, pause_point, pose_data, precision, read, v3, write)
from models.fusion import SemanticRhinoViT
from semantic_data import PoseFeatures
from src.engine import evaluate_predictions
from src.metrics.decode import crop_to_image, decode_heatmaps, heatmap_to_input


def split_evidence(names=("wb", "ap")):
    fields = {"wb": ("file", "video"), "ap": ("file", "image_id")}
    output = {}
    for name in names:
        groups = {k: v3.manifest(f"{name}_{k}") for k in ("train", "val", "test")}
        for field in fields[name]:
            by_split = {k: {row[field] for row in rows} for k, rows in groups.items()}
            for a, b in itertools.combinations(by_split, 2):
                value = len(by_split[a] & by_split[b])
                output[f"{name}/{field}/{a}-{b}"] = value
                if value:
                    raise RuntimeError(f"Unintended split overlap: {name} {field} {a} {b}")
    write(RESULTS / "accuracy/split_audit.json", output)


def rhino_ap(items, preds):
    code = v3.FINE.index("Rhinoceros")
    gt = [{**row, "boxes": [b for b in row["boxes"] if b["label"] == "Rhinoceros"]} for row in items]
    ranked = [{**p, "scores": p["scores"] * p["probs"][:, code]} for p in preds]
    return v3.coco_metrics(gt, ranked)


def validation_thresholds(model, name, canvas):
    path = RESULTS / "accuracy" / name / "operating_points.json"
    if path.exists():
        result = read(path)
        if result["checkpoint_sha256"] == digest(checkpoint_path(name)) and result["input_hw"] == list(canvas):
            return result
    cutoffs, curves, confidences = {}, {}, []
    for group in ("wb", "ap"):
        val = v3.manifest(f"{group}_val")
        val_predictions = detect_manifest(model, val, canvas)
        cutoffs[group], curves[group] = v3.choose_threshold(val, val_predictions)
        confidences += v3.op_metrics(val, val_predictions, cutoffs[group])["_conf_correct"]
    result = {"thresholds": cutoffs, "threshold_curves": curves,
              "unknown_threshold": float(np.percentile(confidences, 5)) if confidences else 0.0,
              "input_hw": canvas, "checkpoint_sha256": digest(checkpoint_path(name))}
    write(path, result)
    return result


def semantic_metrics(rows):
    result = {}
    for name, data in rows.items():
        pred = np.concatenate([x[0] for x in data])
        target = np.concatenate([x[1] for x in data])
        mask = np.concatenate([x[2] for x in data])
        error = (pred - target)[mask]
        summary = {"valid_scalars": int(mask.sum()), "mae": float(np.abs(error).mean()) if error.size else None}
        if name in ("head_xy", "body_xy"):
            visible = mask.reshape(len(mask), -1, 2).all(-1)
            err = np.linalg.norm((pred-target).reshape(len(mask), -1, 2), axis=-1)[visible]
            summary.update({"pck_at_0_10": float(np.mean(err < 0.1)) if err.size else None, "visible_points": len(err)})
        if name == "head_drop" and error.size:
            summary["mae_in_box_heights"] = float(np.abs(error).mean() * 2)
        if name.endswith("_rgb") and error.size:
            summary["mae_8bit_levels"] = float(np.abs(error).mean() * 255)
        result[name] = summary
    if "head_xy" in result and "body_xy" in result:
        groups = [result[k] for k in ("head_xy", "body_xy")]
        n = sum(g["visible_points"] for g in groups)
        result["geometry_pck"] = sum(g["pck_at_0_10"] * g["visible_points"] for g in groups) / n
    return result


@torch.inference_mode()
def evaluate_pose(name, model, out_dir):
    new = isinstance(model, SemanticRhinoViT)
    source = PoseFeatures("test") if new else pose_data("test", depth=name == "V1")
    original = source.pose if new else source
    predictions, scores, sem, sem_rows = {}, {}, {}, []
    losses = 0.0
    for b in batches(source, 4, 2):
        x = b["img"].cuda(non_blocking=True)
        with precision("bf16"):
            if new:
                heat, aux = model.pose_with_features(x)
            elif name == "V1":
                heat, aux = model(x, b["depth"].cuda(non_blocking=True)), {}
            else:
                heat, aux = model.pose(x), {}
        heat = heat.float()
        losses += float(POSE_LOSS(heat, b["heatmap"].cuda(), b["target_weight"].cuda())) * len(x)
        points, values = decode_heatmaps(heat.cpu().numpy())
        points = heatmap_to_input(points, original.input_size, original.heatmap_size)
        scalar_outputs = {}
        for key, score in aux.items():
            y = b["features"]["target"][key].numpy()
            m = b["features"]["mask"][key].numpy()
            p = score.float().sigmoid().cpu().numpy()
            sem.setdefault(key, []).append((p, y, m))
            scalar_outputs[key] = p
        for i, aid in enumerate(b["ann_id"]):
            aid = int(aid)
            predictions[aid] = crop_to_image(points[i], b["M"][i].numpy())
            scores[aid] = values[i]
            if scalar_outputs:
                sem_rows.append({"annotation": aid, "targets": {k: v[i].numpy() for k, v in b["features"]["target"].items()},
                                 "masks": {k: v[i].numpy() for k, v in b["features"]["mask"].items()},
                                 "predictions": {k: v[i] for k, v in scalar_outputs.items()}})
    stats, per_inst, per_point, coco = evaluate_predictions(original, predictions, scores)
    write(out_dir / "pose_predictions.json", {"coco": coco, "per_instance_oks": per_inst, "per_keypoint": per_point})
    if sem_rows:
        write(out_dir / "semantic_predictions.json", sem_rows)
    return {**stats, "instances": len(original), "images": len(original.images), "heatmap_loss": losses / len(original),
            "box_protocol": "AP-10K annotated reference boxes, not used in the video pipeline"}, semantic_metrics(sem)


def full(name, model):
    canvas = tuple(CONFIG["performance"]["base_canvas_hw"])
    dest = RESULTS / "accuracy" / name
    path = dest / "full_test.json"
    if path.exists():
        return read(path)
    dest.mkdir(parents=True, exist_ok=True)
    result = {"model": name, "input_hw": canvas, "precision": "bf16", "sha256": digest(checkpoint_path(name))}
    if name != "V1":
        cal = validation_thresholds(model, name, canvas)
        for group in ("wb", "ap"):
            stage = dest / f"{group}_full.json"
            if stage.exists():
                result[group] = read(stage)
                continue
            pause_point("accuracy", f"{name}/{group}")
            items = v3.manifest(f"{group}_test")
            print(f"{name} accuracy: {group} {len(items)} full test images", flush=True)
            preds = detect_manifest(model, items, canvas)
            v3.save_preds(preds, dest / f"{group}_pred.npz")
            detail = v3.evaluate_set(items, preds, cal["thresholds"][group], cal["unknown_threshold"])
            rhino = rhino_ap(items, preds)
            result[group] = {"images": len(items), "boxes": sum(len(row["boxes"]) for row in items),
                             "rhino_joint_score_ap50": rhino["AP50"], "rhino_joint_score_ap": rhino["AP50:95"],
                             "manifest_sha256": digest(v3.MAN / f"{group}_test.json"), **detail}
            write(stage, result[group])
    if name in ("A", "B", "C", "D", "E", "SingleConv", "V1"):
        result["pose"], result["semantics"] = evaluate_pose(name, model, dest)
    write(path, result)
    return result


def panel_manifest():
    from collections import defaultdict
    output = {}
    for source, quota, field in (("wb", 150, "video"), ("ap", 100, None)):
        groups = defaultdict(list)
        for row in v3.manifest(f"{source}_test"):
            key = row[field] if field else any(box["label"] == "Rhinoceros" for box in row["boxes"])
            groups[key].append(row)
        samples = []
        for subset in groups.values():
            n = min(len(subset), max(1, quota // len(groups)))
            samples.extend(subset[i] for i in np.linspace(0, len(subset)-1, n, dtype=int))
        output[source] = samples
    write(RESULTS / "accuracy/resolution_panel_files.json", {k: [row["file"] for row in v] for k, v in output.items()})
    return output


def panel(name, model, canvases):
    rows = panel_manifest()
    for canvas in canvases:
        height, width = canvas
        dest = RESULTS / "accuracy" / name / f"shape_{width}x{height}.json"
        if dest.exists():
            continue
        pause_point("resolution accuracy", f"{name}/{width}x{height}")
        result = {"model": name, "input_hw": canvas, "scope": "fixed held-out panel", "precision": "bf16"}
        try:
            for group, items in rows.items():
                pred = detect_manifest(model, items, canvas, batch=1 if width >= 640 else 4)
                box = v3.coco_metrics(items, pred)
                rhino = rhino_ap(items, pred)
                result[group] = {"images": len(items), "box_ap": box["AP50:95"], "box_ap50": box["AP50"],
                                 "rhino_ap": rhino["AP50:95"], "rhino_ap50": rhino["AP50"]}
        except (RuntimeError, ValueError) as exc:
            result["error"] = str(exc)
        write(dest, result)
        print(f"{name} accuracy panel: {width}x{height} {'failed' if 'error' in result else 'done'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODEL_IDS))
    parser.add_argument("--panel", action="store_true")
    args = parser.parse_args()
    if args.panel:
        image_receipt = BENCH / "stages" / "image_main.exit"
        if not image_receipt.exists() or image_receipt.read_text().strip() != "0":
            raise SystemExit("Resolution accuracy requires the completed image sweep")
    cuda_init()
    split_evidence()
    for name in args.models:
        model = load_model(name)
        if args.panel and name != "V1":
            path = BENCH / "resolution_benchmark.csv"
            import csv
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            canvases = [tuple(map(int, (r["height"], r["width"]))) for r in rows
                        if r["model"] == name and r["status"] == "ok" and r["mode"] == "gpu_detection"]
            panel(name, model, canvases)
        else:
            full(name, model)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
