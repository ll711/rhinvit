"""Train the five predeclared variants on identical draws and validation sets."""
import csv
import fcntl
import gc
import math
import random
import time

import numpy as np
import torch
from torch.utils.data import Subset

from core import (BASE, CONFIG, FORMAL_INIT, POSE_LOSS, ROOT, batches, checkpoint_path, csv_write, cuda_init,
                  detect_manifest, digest, experiment, precision, read, save, v3, write)
from models.fusion import FEATURE_DIMS, SemanticRhinoViT
from semantic_data import DetectionFeatures, PoseFeatures, audit, detection_collate, feature_loss, primary_instances


def loaded_start(name):
    model = SemanticRhinoViT(BASE, CONFIG["variants"][name])
    state = torch.load(FORMAL_INIT, map_location="cpu", weights_only=True)["model"]
    reused = {key: state[key] for key, p in model.state_dict().items() if key in state and state[key].shape == p.shape}
    missing = set(model.state_dict()) - set(reused)
    if any(not key.startswith(("backbone.extractors.", "backbone.explicit_fusion.")) for key in missing):
        raise RuntimeError(f"Missing compatible archived weights: {sorted(missing)}")
    model.load_state_dict(reused, strict=False)
    return model.cuda(), len(reused), sorted(missing)


def optimizer(model):
    groups = {"encoder": [], "heads": [], "features": []}
    for name, p in model.named_parameters():
        if name.startswith(("backbone.extractors.", "backbone.explicit_fusion.")):
            groups["features"].append(p)
        elif name.startswith("backbone."):
            groups["encoder"].append(p)
        else:
            groups["heads"].append(p)
    spec = CONFIG["train"]
    return torch.optim.AdamW([{"params": params, "lr": spec["lr_" + group]} for group, params in groups.items() if params],
                             weight_decay=spec["weight_decay"])


def slice_features(features, start, end):
    return {name: {k: v[start:end] for k, v in data.items()} for name, data in features.items()}


def train_step(model, opt, detection, pose, variant):
    spec = CONFIG["train"]
    size = len(detection["img"])
    train_sem = variant["supervise"]
    aux = {key: 0.0 for key in FEATURE_DIMS}
    det_total = 0.0
    opt.zero_grad(set_to_none=True)
    for start in range(0, size, spec["micro"]):
        end = min(size, start + spec["micro"])
        part = (end - start) / size
        with precision("bf16"):
            out = model(detection["img"][start:end].cuda(non_blocking=True))
        targets = [{"boxes": b.cuda(non_blocking=True), "labels": l.cuda(non_blocking=True)}
                   for b, l in zip(detection["boxes"][start:end], detection["labels"][start:end])]
        task, _ = v3.compute_losses(model, out, targets, model.cfg)
        terms = feature_loss(out["semantic_logits"], slice_features(detection["features"], start, end)) if train_sem else {}
        det_total += part * float(task.detach())
        for key, val in terms.items():
            aux[key] += part * float(val.detach())
        ((task + spec["semantic_weight"] * sum(terms.values())) * part).backward()
        del out
    with precision("bf16"):
        heat, logits = model.pose_with_features(pose["img"].cuda(non_blocking=True))
    kp = POSE_LOSS(heat.float(), pose["heatmap"].cuda(non_blocking=True), pose["target_weight"].cuda(non_blocking=True))
    terms = feature_loss(logits, pose["features"]) if train_sem else {}
    for key, val in terms.items():
        aux[key] += float(val.detach())
    (kp + spec["semantic_weight"] * sum(terms.values())).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), spec["grad_clip"], error_if_nonfinite=True)
    opt.step()
    return {"detector_loss": det_total, "pose_loss": float(kp.detach()), "gradient_norm": float(norm),
            **{f"aux_{k}": v for k, v in aux.items()}}


def draw_epoch(groups, variant, epoch, annotations, pose_ds):
    spec = CONFIG["train"]
    seed = CONFIG["seed"] * 1000 + epoch
    rng = random.Random(seed)
    items = [row for kind, ds in groups.items() for row in rng.sample(ds, spec["draws"][kind])]
    rng.shuffle(items)
    steps = math.ceil(len(items) / spec["batch"])
    pose_indices = []
    while len(pose_indices) < steps * spec["pose_batch"]:
        pose_indices.extend(rng.sample(range(len(pose_ds)), len(pose_ds)))
    data = DetectionFeatures(items, BASE["detection"]["canvas"], True, annotations if variant["supervise"] else {})
    return (batches(data, spec["batch"], spec["workers"], collate=detection_collate, seed=seed),
            batches(Subset(pose_ds, pose_indices[:steps * spec["pose_batch"]]), spec["pose_batch"], 2, seed=seed+1))


def trim_steps(path, last_epoch):
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            existing = [row for row in reader if row.get("epoch") and int(row["epoch"]) <= last_epoch]
        if fields:
            csv_write(path, existing, fields)


def run(name, groups, wb_val, ap_annotations, pose_ds):
    folder = experiment(name)
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "TRAIN_DONE.json"
    if done.exists():
        print(f"{name}: previously completed", flush=True)
        return
    spec = CONFIG["train"]
    variant = CONFIG["variants"][name]
    best_path = checkpoint_path(name)
    last_path = best_path.with_name("last.pth")
    csv_path = folder / "train_steps.csv"
    last_epoch, best, global_step, best_epoch = 0, -1.0, 0, 0
    cuda_init(CONFIG["seed"])
    model, reused, new_keys = loaded_start(name)
    opt = optimizer(model)
    steps_per_epoch = math.ceil(sum(spec["draws"].values()) / spec["batch"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, v3.lr_lambda({"warmup_iters": 20}, spec["epochs"] * steps_per_epoch))
    started = time.time()
    epochs = []
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        last_epoch, best, global_step, best_epoch = (state[k] for k in ("epoch", "best", "step", "best_epoch"))
        epochs = state["epochs"]
    trim_steps(csv_path, last_epoch)
    print(f"{name}: {reused} archived tensors, {len(new_keys)} fresh tensors, {steps_per_epoch} updates per epoch", flush=True)
    for epoch in range(last_epoch + 1, spec["epochs"]+1):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        det, pose = draw_epoch(groups, variant, epoch, ap_annotations, pose_ds)
        rows = []
        for det_batch, pose_batch in zip(det, pose, strict=True):
            global_step += 1
            vals = train_step(model, opt, det_batch, pose_batch, variant)
            sched.step()
            row = {"epoch": epoch, "update": global_step, **vals}
            rows.append(row)
            csv_write(csv_path, [row], append=True)
            if global_step % 40 == 0 or global_step == 1:
                print(f"{name} epoch {epoch} update {global_step}: det {vals['detector_loss']:.3f}, "
                      f"pose {vals['pose_loss']:.6f}", flush=True)
        train_time = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 2**20
        t0 = time.perf_counter()
        model.eval()
        val_pred = detect_manifest(model, wb_val, BASE["detection"]["canvas"], batch=4)
        val = v3.coco_metrics(wb_val, val_pred)
        row = {"epoch": epoch, "train_s": train_time, "val_s": time.perf_counter() - t0,
               "peak_allocated_mib": peak, "val_wb_box_ap": val["AP50:95"], "val_wb_box_ap50": val["AP50"],
               **{k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("epoch", "update")}}
        epochs.append(row)
        csv_write(folder / "epochs.csv", epochs)
        state = {"variant": variant, "epoch": epoch, "model": model.state_dict(), "val_wb": val}
        if val["AP50:95"] > best:
            best, best_epoch = val["AP50:95"], epoch
            save(best_path, state)
        save(last_path, {**state, "step": global_step, "best": best, "best_epoch": best_epoch, "epochs": epochs,
                         "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                         "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()})
        print(f"{name} epoch {epoch}: full DA-val box AP {val['AP50:95']:.5f}, train {train_time:.1f}s", flush=True)
    write(done, {"model": name, "epochs": len(epochs), "optimizer_steps": global_step, "best_epoch": best_epoch,
                 "best_wb_val_ap": best, "weight_sha256": digest(best_path), "last_sha256": digest(last_path),
                 "elapsed_this_invocation_s": time.time()-started, "new_tensors": new_keys,
                 "reused_tensors": reused, "source_initial_sha256": digest(FORMAL_INIT), "parameter_dtype": "torch.float32",
                 "optimizer_state_dtypes": sorted({str(x.dtype) for s in opt.state.values() for x in s.values() if torch.is_tensor(x)}),
                 "epochs_detail": epochs})


def main():
    with (ROOT / "experiments" / "train.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = ROOT / "configs/FROZEN_TRAINING_CONFIG.json"
        scope = {k: v for k, v in CONFIG.items() if k != "performance"}
        if frozen.exists() and read(frozen)["config"] != scope:
            raise RuntimeError("This directory already has a different frozen training schedule")
        if not frozen.exists():
            write(frozen, {"config": scope, "input_hw": BASE["detection"]["canvas"], "torch": torch.__version__,
                           "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(),
                           "initial_checkpoint_sha256": digest(FORMAL_INIT)})
        if not (ROOT / "datasets/label_audit/semantic_audit.json").exists():
            result = audit()
            print("Label audit: " + str(result["splits"]), flush=True)
        groups = {k: v3.manifest(f"{k}_train") for k in ("wb", "ap")}
        validate = v3.manifest("wb_val")
        annotations = primary_instances("train")
        poses = PoseFeatures("train", train=True)
        for name in CONFIG["train_order"]:
            run(name, groups, validate, annotations, poses)
            gc.collect()
            torch.cuda.empty_cache()
        write(ROOT / "experiments/TRAINING_DONE.json", {"variants": CONFIG["train_order"], "finished_unix": time.time()})


if __name__ == "__main__":
    main()
