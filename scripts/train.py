"""Train one RhinoViT ablation model.  Validation AP selects the checkpoint;
the test split is never touched here.

  python scripts/train.py --config configs/rhinovit.yaml --seed 42
"""
import _bootstrap  # noqa: F401
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.engine import evaluate_predictions, make_dataset, make_loader, predict
from src.losses.heatmap_loss import KeypointMSELoss
from src.models.rhinovit import build_model
from src.utils.config import load_config, parse_overrides
from src.utils.seed import set_seed

ROOT = _bootstrap.ROOT


def lr_lambda_factory(warmup, total):
    def f(ep):
        if ep < warmup:
            return (ep + 1) / warmup
        p = (ep - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))
    return f


def grad_norm(params):
    g = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return torch.stack(g).norm().item() if g else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps")
    ap.add_argument("--no-ckpt", action="store_true", help="hyper-parameter search: do not write checkpoints")
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config, parse_overrides(args.opts))
    cfg["data"]["root"] = str(ROOT / cfg["data"]["root"])
    cfg["data"]["depth_cache"] = str(ROOT / cfg["data"]["depth_cache"])
    tc = cfg["train"]
    out = Path(args.out) if args.out else ROOT / "checkpoints" / cfg["name"] / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = "cuda"
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, None: None, "none": None}[tc.get("amp")]

    model = build_model(cfg["model"]).to(device)
    dc = model.backbone.data_config
    use_depth = model.uses_depth
    train_ds = make_dataset(cfg, "train", True, dc["mean"], dc["std"], use_depth)
    val_ds = make_dataset(cfg, "val", False, dc["mean"], dc["std"], use_depth)
    train_loader = make_loader(train_ds, tc["batch_size"], True, tc["num_workers"], args.seed, drop_last=True)
    val_loader = make_loader(val_ds, 32, False, 2, 0)

    groups = model.param_groups(tc["lr_backbone"], tc["lr_new"], tc.get("lr_alpha", tc["lr_new"]), tc["weight_decay"])
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(tc["warmup_epochs"], tc["epochs"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    loss_fn = KeypointMSELoss()

    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    with open(out / "config.json", "w") as f:
        json.dump({"config": cfg, "seed": args.seed, "params": n_params, "trainable": n_train,
                   "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                   "n_train_instances": len(train_ds), "n_val_instances": len(val_ds)}, f, indent=2)

    start_ep, best_ap, best_ep, bad, best_val = 0, -1.0, -1, 0, {}
    log_path = out / "log.csv"
    if args.resume and (out / "last.pth").exists():
        ck = torch.load(out / "last.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_ep, best_ap, best_ep, bad = ck["epoch"] + 1, ck["best_ap"], ck["best_ep"], ck["bad"]
        torch.set_rng_state(ck["rng_cpu"]); torch.cuda.set_rng_state(ck["rng_cuda"])
        print(f"resumed from epoch {ck['epoch']}")
    elif log_path.exists():
        log_path.unlink()

    fields = ["epoch", "lr_backbone", "lr_new", "train_loss", "val_loss", "AP", "AP50", "AP75", "AR", "alpha",
              "alpha_grad_abs", "depth_enc_grad_norm", "backbone_grad_norm", "tok_std", "pos2d_std",
              "edepth_std", "alpha_edepth_std", "nonfinite_steps", "epoch_time_s", "peak_mem_mb"]
    pe = model.backbone.pe
    step = 0
    t_start = time.time()
    for ep in range(start_ep, tc["epochs"]):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        tl, n, a_g, d_g, b_g, nonfinite, stats = 0.0, 0, [], [], [], 0, []
        for it, b in enumerate(train_loader):
            img = b["img"].to(device, non_blocking=True)
            depth = b["depth"].to(device, non_blocking=True) if use_depth else None
            pe.record_stats = it == 0
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = model(img, depth)
            loss = loss_fn(pred, b["heatmap"].to(device), b["target_weight"].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            total = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get("grad_clip", 1e9))
            if not torch.isfinite(total) or not torch.isfinite(loss):
                nonfinite += 1
                opt.zero_grad(set_to_none=True)
                scaler.update()
                continue
            if isinstance(pe.alpha, torch.nn.Parameter) and pe.alpha.grad is not None:
                a_g.append(pe.alpha.grad.abs().item())
            if pe.use_depth:
                d_g.append(grad_norm(pe.depth_encoder.parameters()))
            b_g.append(grad_norm(model.backbone.vit.parameters()))
            if it == 0:
                stats.append(dict(pe.last_stats))
            scaler.step(opt); scaler.update()
            tl += loss.item() * img.shape[0]; n += img.shape[0]; step += 1
            if args.max_steps and step >= args.max_steps:
                break
        pe.record_stats = False
        sched.step()
        preds, scores, vloss, _ = predict(model, val_loader, device, amp_dtype, loss_fn)
        vstats, _, _, _ = evaluate_predictions(val_ds, preds, scores)
        s0 = stats[0] if stats else {}
        row = {"epoch": ep, "lr_backbone": opt.param_groups[0]["lr"], "lr_new": opt.param_groups[1]["lr"],
               "train_loss": tl / max(n, 1), "val_loss": vloss, "AP": vstats["AP"], "AP50": vstats["AP50"],
               "AP75": vstats["AP75"], "AR": vstats["AR"], "alpha": float(pe.alpha.item()),
               "alpha_grad_abs": float(np.mean(a_g)) if a_g else 0.0,
               "depth_enc_grad_norm": float(np.mean(d_g)) if d_g else 0.0,
               "backbone_grad_norm": float(np.mean(b_g)) if b_g else 0.0,
               "tok_std": s0.get("tok_std", ""), "pos2d_std": s0.get("pos2d_std", ""),
               "edepth_std": s0.get("edepth_std", ""), "alpha_edepth_std": s0.get("alpha_edepth_std", ""),
               "nonfinite_steps": nonfinite, "epoch_time_s": time.time() - t0,
               "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
        new_file = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                w.writeheader()
            w.writerow(row)
        print(" ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        # model selection on VALIDATION AP (ties -> lower val loss is not used; first best kept)
        if vstats["AP"] > best_ap:
            best_ap, best_ep, bad = vstats["AP"], ep, 0
            best_val = dict(vstats, val_loss=vloss)
            if not args.no_ckpt:
                torch.save({"model": model.state_dict(), "epoch": ep, "val": vstats, "val_loss": vloss,
                        "config": cfg, "seed": args.seed}, out / "best.pth")
        else:
            bad += 1
        if not args.no_ckpt and (ep % tc.get("ckpt_every", 10) == 0 or bad >= tc["patience"] or ep == tc["epochs"] - 1):
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best_ap": best_ap, "best_ep": best_ep, "bad": bad,
                        "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, out / "last.pth")
        if args.max_steps and step >= args.max_steps:
            break
        if bad >= tc["patience"]:
            print(f"early stop at epoch {ep} (best {best_ep}, AP {best_ap:.4f})")
            break
    summary = {"name": cfg["name"], "seed": args.seed, "best_epoch": best_ep, "best_val_AP": best_ap,
               "best_val": best_val,
               "epochs_run": ep + 1, "train_time_s": time.time() - t_start, "final_alpha": float(pe.alpha.item())}
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if not args.max_steps:
        (out / "last.pth").unlink(missing_ok=True)   # keep only best.pth to save disk
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
