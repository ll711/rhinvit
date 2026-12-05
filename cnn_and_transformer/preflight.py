"""Forward/backward geometry and throughput checks without optimizer updates."""
import argparse
import copy
import gc
import time

import torch

from common import (CONFIG, OUT, amp, cosine, cuda_start, det_data, det_forward, det_loss,
                    make_model, module_gradients, module_parameters, pose_data, pose_loss,
                    read_json, write_json)
from model import v3


def trial(model, cfg, canvas, batch_size, manifest, pose_batch, check):
    det_cfg = copy.deepcopy(cfg)
    det_cfg["detection"]["canvas"] = canvas
    ds = det_data(det_cfg, manifest[:batch_size])
    batch = v3.collate([ds[i] for i in range(len(ds))])
    model.train()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    output = det_forward(model, batch)
    loss, _ = det_loss(model, output, batch)
    loss.backward()
    del output
    torch.cuda.synchronize()
    detection_s = time.perf_counter() - start
    pose_objective = pose_loss(model, pose_batch)
    pose_objective.backward()
    torch.cuda.synchronize()
    gradients = module_gradients(model)
    if not all(0.0 < value < float("inf") for value in gradients.values()):
        raise RuntimeError(f"Missing, zero or non-finite gradient: {gradients}")
    peak = torch.cuda.max_memory_allocated() / 2**20
    reserved = torch.cuda.max_memory_reserved() / 2**20
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        det_forward(model, batch)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            det_forward(model, batch)
        torch.cuda.synchronize()
        infer_s = (time.perf_counter() - start) / 3
    result = {"canvas": canvas, "batch": batch_size, "status": "ok", "det_loss": float(loss.detach()),
              "pose_loss": float(pose_objective.detach()), "det_fwd_backward_s": detection_s,
              "det_fwd_s": infer_s, "peak_train_allocated_mib": peak, "peak_train_reserved_mib": reserved,
              "grad_norms": gradients}
    if check:
        result.update(diagnostics(model, batch, pose_batch))
    return result


def diagnostics(model, batch, pose_batch):
    det_image = batch["img"][:1].cuda()
    with torch.no_grad(), amp():
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            _, det = model.backbone(det_image, diagnostics=True)
        x = pose_batch["img"].cuda()
        _, first = model.backbone(x[:1], diagnostics=True)
        _, second = model.backbone(x[1:2], diagnostics=True)
        pose_shape = tuple(model.pose(x[:1]).shape)
    ops = [event.key for event in profile.key_averages() if "scaled_dot_product" in event.key]
    if not any("flash_attention" in op or "efficient_attention" in op for op in ops):
        raise RuntimeError(f"Fused SDPA was not observed: {ops}")
    delta = (first["gate"].float() - second["gate"].float()).abs().mean().item()
    if not delta > 0:
        raise RuntimeError("Changing the input did not change its fusion gate")
    if len([mod for mod in model.backbone.modules() if isinstance(mod, torch.nn.Conv2d)]) != 1:
        raise RuntimeError("Unexpected number of convolution modules in encoder")
    return {"ops": ops, "det_shapes": {k: v for k, v in det.items() if k.startswith("shape_")},
            "pose_shapes": {k: v for k, v in first.items() if k.startswith("shape_")},
            "pose_output": pose_shape, "det_dtypes": det["dtypes"],
            "pose_gate_mean_absolute_delta": delta, "attention_normalisation_error":
            float((det["cross_attention"].sum((-1, -2)) - 1).abs().max()),
            "first_pose_token_cosine": cosine(first["feature_out"])[0].cpu().tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=type(CONFIG), default=CONFIG)
    parser.add_argument("--canvases", nargs="+", default=["544x960", "224x384"])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4])
    args = parser.parse_args()
    cfg = read_json(args.config)
    cuda_start(cfg["seed"])
    model, provenance = make_model(cfg, initialise=True)
    pose = pose_data(cfg, "train")
    pose_batch = torch.utils.data.default_collate([pose[i] for i in range(2)])
    if not bool(pose_batch["target_weight"].sum() > 0):
        raise RuntimeError("Pose preflight samples lack usable keypoints")
    ap, wb = v3.manifest("ap_train"), v3.manifest("wb_train")
    items = [value for pair in zip(ap[:max(args.batches)], wb[:max(args.batches)]) for value in pair]
    out = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "parameters": module_parameters(model), "initialisation": provenance,
           "preflight_data": {"ap_train": len(ap), "wb_train": len(wb), "pose_train": len(pose)},
           "total_memory_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
           "master_dtype": str(next(model.parameters()).dtype), "checks": []}
    for shape in args.canvases:
        canvas = tuple(map(int, shape.split("x")))
        for index, batch in enumerate(args.batches):
            try:
                check = trial(model, cfg, canvas, batch, items, pose_batch, check=index == 0)
            except torch.OutOfMemoryError as exc:
                check = {"canvas": canvas, "batch": batch, "status": "oom", "error": str(exc)}
            out["checks"].append(check)
            write_json(OUT / "preflight.json", out)
            print({k: v for k, v in check.items() if not isinstance(v, (dict, list))}, flush=True)
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
