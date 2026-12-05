"""Run one resumable BF16 training schedule for the shared RhinoViT encoder."""
import argparse
import csv
import fcntl
import gc
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from common import (CONFIG, OUT, atomic_save, cuda_start, det_data, det_forward, det_loss,
                    evaluate_pose, loader, make_model, module_gradients, module_parameters,
                    pose_data, pose_loss, predict_detection, read_json, sha256, write_csv_row, write_json)
from model import ROOT, v3


class OrderedSamples(Dataset):
    """Repeatable augmentation for a sampled row, even if the job resumes mid-epoch."""

    def __init__(self, data, indices, seed, offset):
        self.data, self.indices, self.seed, self.offset = data, indices, seed, offset

    def __len__(self):
        return len(self.indices) - self.offset

    def __getitem__(self, index):
        index += self.offset
        random.seed(self.seed + index)
        np.random.seed((self.seed + index) % (2**32))
        return self.data[self.indices[index]]


def choose_microbatch(cfg):
    checks = read_json(OUT / "preflight.json")["checks"]
    free = torch.cuda.mem_get_info()[0] / 2**20
    candidates = [row["batch"] for row in checks if row["canvas"] == cfg["detection"]["canvas"]
                  and row["status"] == "ok" and row["peak_train_reserved_mib"] < 0.8 * free
                  and row["batch"] <= cfg["training"]["max_detection_microbatch"]]
    if not candidates:
        raise RuntimeError("No checked detection microbatch fits the available GPU memory")
    return max(candidates)


def slice_batch(batch, start, end):
    return {key: val[start:end] for key, val in batch.items()}


def backward(model, detection, pose, micro):
    size = len(detection["img"])
    parts = {}
    for start in range(0, size, micro):
        sub = slice_batch(detection, start, start + micro)
        fraction = len(sub["img"]) / size
        output = det_forward(model, sub)
        objective, losses = det_loss(model, output, sub)
        (objective * fraction).backward()
        for name, value in losses.items():
            parts[name] = parts.get(name, 0.0) + fraction * value
        del output, objective
    pose_objective = pose_loss(model, pose)
    pose_objective.backward()
    det_total = parts.pop("total")
    parts.pop("pose")  # Upstream detector has no supervised pose loss of its own.
    return {"joint_loss": det_total + float(pose_objective.detach()), "det_loss": det_total,
            "pose_loss": float(pose_objective.detach()), **parts}


def optimize(model, opt, detection, pose, micro, cfg):
    rng = torch.cuda.get_rng_state()
    pose_stats = {name: value.clone() for name, value in model.pose_head.named_buffers()}
    while True:
        opt.zero_grad(set_to_none=True)
        try:
            losses = backward(model, detection, pose, micro)
        except torch.OutOfMemoryError:
            if micro == 1:
                raise
        else:
            break
        opt.zero_grad(set_to_none=True)
        torch.cuda.set_rng_state(rng)
        for name, value in model.pose_head.named_buffers():
            value.copy_(pose_stats[name])
        gc.collect()
        torch.cuda.empty_cache()
        micro //= 2
        print(f"Retrying update with detection microbatch {micro}", flush=True)
    gradients = module_gradients(model)
    full_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
    if not all(math.isfinite(v) for v in losses.values()):
        raise RuntimeError(f"Non-finite training objective: {losses}")
    opt.step()
    return micro, losses, gradients, float(full_norm)


def epoch_batches(cfg, train_items, pose_train, epoch, start, iterations):
    spec = cfg["training"]
    rng = random.Random(cfg["seed"] * 1000 + epoch)
    items = []
    for name, group in train_items.items():
        items.extend(rng.sample(group, spec["images_per_epoch"][name]))
    rng.shuffle(items)
    rng_pose = random.Random(cfg["seed"] * 7000 + epoch)
    pose_order = []
    while len(pose_order) < iterations * spec["pose_batch"]:
        pose_order.extend(rng_pose.sample(range(len(pose_train)), len(pose_train)))
    pose_order = pose_order[:iterations * spec["pose_batch"]]
    seed = cfg["seed"] * 1000000 + epoch * 100000
    detection = OrderedSamples(det_data(cfg, items, train=True), range(len(items)), seed,
                               start * spec["effective_detection_batch"])
    pose = OrderedSamples(pose_train, pose_order, seed + 50000, start * spec["pose_batch"])
    return (loader(detection, spec["effective_detection_batch"], spec["workers"], seed),
            loader(pose, spec["pose_batch"], 2, seed + 1, pose=True))


def validation(model, cfg, val_items, pose_val):
    records = {}
    for name, items in val_items.items():
        predictions, loss = predict_detection(model, cfg, items, with_loss=True)
        records[name] = {"detection": v3.coco_metrics(items, predictions), "loss": loss, "images": len(items)}
    records["pose"] = evaluate_pose(model, cfg, pose_val)
    return records


def csv_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def trim_logs(path, field, max_value):
    rows = [row for row in csv_rows(path) if row.get(field) and int(row[field]) <= max_value]
    if not path.exists():
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    tmp.replace(path)


def run_training(cfg, resume):
    import pycocotools.cocoeval  # Require the existing evaluation protocol before scheduling the first update.

    ck = OUT / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    last, best_path, staged = ck / "last.pth", ck / "best.pth", ck / "pending_best.pth"
    steps_file, epochs_file = OUT / "steps.csv", OUT / "epochs.csv"
    frozen = OUT / "FROZEN_CONFIG.json"
    if (OUT / "TRAIN_DONE.json").exists():
        print("The frozen training schedule already finished", flush=True)
        return
    if last.exists() != resume:
        raise RuntimeError("Use --resume exactly when this run has last.pth")
    if frozen.exists() and read_json(frozen) != cfg:
        raise RuntimeError("Configuration differs from the frozen run")
    cuda_start(cfg["seed"])
    spec = cfg["training"]
    chosen = choose_microbatch(cfg)
    train_items = {name: v3.manifest(name + "_train") for name in ("wb", "ap")}
    val_items = {name: v3.manifest(name + "_val") for name in ("wb", "ap")}
    pose_train, pose_val = pose_data(cfg, "train"), pose_data(cfg, "val")
    counts = sum(spec["images_per_epoch"].values())
    iterations = math.ceil(counts / spec["effective_detection_batch"])
    total = spec["epochs"] * iterations
    warmup = max(1, round(total * spec["warmup_fraction"]))
    model, provenance = make_model(cfg, initialise=not resume)
    opt_cfg = {"lr_backbone": spec["lr_encoder"], "lr": spec["lr_heads"], "weight_decay": spec["weight_decay"]}
    opt = v3.make_optimizer(model, opt_cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, v3.lr_lambda({"warmup_iters": warmup}, total))
    dtype = {str(p.dtype) for p in model.parameters()}
    if dtype != {"torch.float32"}:
        raise RuntimeError(f"Expected FP32 master parameters, got {dtype}")
    if resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        torch.set_rng_state(state["cpu_rng"])
        micro = min(chosen, state["microbatch"])
        if staged.exists():
            candidate = torch.load(staged, map_location="cpu", weights_only=True)
            if candidate["epoch"] == state["best_epoch"]:
                staged.replace(best_path)
            else:
                staged.unlink()
        trim_logs(steps_file, "update", state["updates"])
        trim_logs(epochs_file, "epoch", state["epoch"])
    else:
        write_json(frozen, cfg)
        micro = chosen
        state = {"epoch": 0, "offset": 0, "updates": 0, "best": -1.0, "best_epoch": 0,
                 "train_s": 0.0, "val_s": 0.0, "peak_train_mib": 0.0, "peak_reserved_mib": 0.0}
        source_paths = [v3.MAN / f"{kind}_{split}.json" for kind in ("ap", "wb") for split in ("train", "val")]
        source_paths += [v3.AP / "annotations" / f"ap10k-{split}-split1.json" for split in ("train", "val")]
        code = [ROOT / file for file in ("model.py", "common.py", "train.py", "v3_reference/rhinovit_v3.py",
                                        "v3_reference/rhinovit_v1_model.py")]
        write_json(OUT / "training_manifest.json", {"initialisation": provenance,
            "parameters": module_parameters(model), "master_dtypes": sorted(dtype), "gpu": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda, "torch": torch.__version__, "microbatch_selected": micro,
            "microbatches_per_full_update": math.ceil(spec["effective_detection_batch"] / micro),
            "steps_per_epoch": iterations, "total_updates": total,
            "train_source_sizes": {key: len(value) for key, value in train_items.items()},
            "val_source_sizes": {key: len(value) for key, value in val_items.items()},
            "pose_train_instances": len(pose_train), "pose_val_instances": len(pose_val),
            "source_sha256": {path.relative_to(ROOT.parent).as_posix(): sha256(path) for path in source_paths + code}})

    def save_last():
        atomic_save(last, {**state, "cfg": cfg, "model": model.state_dict(), "microbatch": micro,
                           "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                           "cuda_rng": torch.cuda.get_rng_state(), "cpu_rng": torch.get_rng_state()})

    if not resume:
        save_last()
    print(f"One run: {spec['epochs']} epochs, {total} updates, detection microbatch {micro}", flush=True)
    for epoch in range(state["epoch"], spec["epochs"]):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        det_batches, pose_batches = epoch_batches(cfg, train_items, pose_train, epoch, state["offset"], iterations)
        for offset, (detection, pose) in enumerate(zip(det_batches, pose_batches, strict=True), state["offset"] + 1):
            lr_encoder, lr_heads = (group["lr"] for group in opt.param_groups)
            micro, losses, norms, full = optimize(model, opt, detection, pose, micro, spec)
            sched.step()
            state["offset"] = offset
            state["updates"] += 1
            write_csv_row(steps_file, {"update": state["updates"], "epoch": epoch + 1, "batch": len(detection["img"]),
                          "microbatch": micro, "lr_encoder": lr_encoder, "lr_heads": lr_heads, **losses,
                          "grad_global": full, **{"grad_" + key: norm for key, norm in norms.items()}})
            if state["updates"] % 25 == 0 or state["updates"] == 1:
                print(f"epoch {epoch + 1} update {state['updates']}/{total} | det {losses['det_loss']:.5f} | "
                      f"pose {losses['pose_loss']:.7f} | training "
                      f"{state['train_s'] + time.perf_counter() - t0:.0f}s", flush=True)
            if state["updates"] % spec["checkpoint_every_updates"] == 0:
                state["train_s"] += time.perf_counter() - t0
                state["peak_train_mib"] = max(state["peak_train_mib"], torch.cuda.max_memory_allocated() / 2**20)
                state["peak_reserved_mib"] = max(state["peak_reserved_mib"], torch.cuda.max_memory_reserved() / 2**20)
                save_last()
                t0 = time.perf_counter()
        state["train_s"] += time.perf_counter() - t0
        state["peak_train_mib"] = max(state["peak_train_mib"], torch.cuda.max_memory_allocated() / 2**20)
        state["peak_reserved_mib"] = max(state["peak_reserved_mib"], torch.cuda.max_memory_reserved() / 2**20)
        if state["offset"] != iterations:
            raise RuntimeError("Unexpected number of training updates")
        print(f"Epoch {epoch + 1} training complete; evaluating all validation rows", flush=True)
        t1 = time.perf_counter()
        metrics = validation(model, cfg, val_items, pose_val)
        state["val_s"] += time.perf_counter() - t1
        write_json(OUT / "validation" / f"epoch_{epoch + 1:02d}.json", metrics)
        wb_ap = metrics["wb"]["detection"]["AP50:95"]
        rows = [row for row in csv_rows(steps_file) if int(row["epoch"]) == epoch + 1]
        write_csv_row(epochs_file, {"epoch": epoch + 1, "train_updates": len(rows),
                      **{"train_" + key: float(np.mean([float(r[key]) for r in rows]))
                         for key in ("joint_loss", "det_loss", "pose_loss")},
                      "val_wb_loss": metrics["wb"]["loss"], "val_ap_loss": metrics["ap"]["loss"],
                      "val_pose_loss": metrics["pose"]["loss"], "val_wb_ap": wb_ap,
                      "val_ap_ap": metrics["ap"]["detection"]["AP50:95"], "val_pose_oks_ap": metrics["pose"]["AP"],
                      "train_s_cumulative": state["train_s"], "validation_s_cumulative": state["val_s"]})
        improved = wb_ap > state["best"]
        if improved:
            state["best"], state["best_epoch"] = wb_ap, epoch + 1
            atomic_save(staged, {"epoch": epoch + 1, "val": metrics, "cfg": cfg, "model": model.state_dict()})
        state["epoch"], state["offset"] = epoch + 1, 0
        save_last()
        if improved:
            staged.replace(best_path)
        print(f"Epoch {epoch + 1} validation | DA box AP {wb_ap:.5f} | AP-10K box AP "
              f"{metrics['ap']['detection']['AP50:95']:.5f} | rhino OKS AP {metrics['pose']['AP']:.5f}", flush=True)
    opt_dtypes = sorted({str(value.dtype) for step in opt.state.values() for value in step.values() if torch.is_tensor(value)})
    if opt_dtypes != ["torch.float32"]:
        raise RuntimeError(f"Expected FP32 AdamW state, got {opt_dtypes}")
    write_json(OUT / "TRAIN_DONE.json", {**state, "optimizer_dtypes": opt_dtypes, "master_dtypes": sorted(dtype),
               "checkpoint_sha256": {p.name: sha256(p) for p in (best_path, last)}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "train.lock").open("w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_training(read_json(args.config), args.resume)


if __name__ == "__main__":
    main()
