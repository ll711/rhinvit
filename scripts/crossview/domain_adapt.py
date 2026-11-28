"""OPTIONAL drone domain adaptation - reported SEPARATELY from the zero-shot main study.

Init      : a locked round-2 run (r2_<M>_s<seed>, M = D (main) or E), same seed.
Train     : DA-train drone crops (cache/crossview/da_train.pkl) + close-range TRAIN replay (keeps the real AP-10K pose
            supervision for C/D/E through the loss mask; drone crops never get keypoint loss).
            Sampling: 50 % drone / 50 % close-range, class-balanced within each domain.
Select    : checkpoint with the best DA-VAL coarse balanced accuracy (pre-registered; tie -> fine macro-F1).
Unknown   : tau = 5th percentile of the max-prob of correctly classified DA-VAL samples.
DA-test is never loaded here.

  python scripts/crossview/domain_adapt.py --init r2_D_s42 --seed 42 --exp-id da_r2_D_s42
"""
import argparse, csv, hashlib, json, pickle, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/crossview"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from evaluate import load_model
from src.crossview.data import CropDataset
from src.crossview.labels import FINE
from src.crossview.model import user_model
from src.utils.seed import set_seed, worker_init_fn
from train_species import predict, val_metrics

CACHE = ROOT / "cache/crossview"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--exp-id", required=True)
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--samples-per-epoch", type=int, default=8000); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--k-blocks", type=int, default=4); ap.add_argument("--lr-backbone", type=float, default=2e-5); ap.add_argument("--lr-heads", type=float, default=2e-4)
    ap.add_argument("--drone-frac", type=float, default=0.5); ap.add_argument("--lambda-pose", type=float, default=100.0)
    a = ap.parse_args()
    set_seed(a.seed)
    run = ROOT / "runs/crossview" / a.exp_id; ck = ROOT / "checkpoints/crossview" / a.exp_id; res = ROOT / "results/crossview" / a.exp_id
    for d in (run, ck, res):
        d.mkdir(parents=True, exist_ok=True)
    model, cfg = load_model(a.init); torch.manual_seed(a.seed)
    da_tr = pickle.load(open(CACHE / "da_train.pkl", "rb")); da_va = pickle.load(open(CACHE / "da_val.pkl", "rb"))
    close_tr = pickle.load(open(CACHE / "close_train.pkl", "rb"))
    vt, vv = {s["video"] for s in da_tr}, {s["video"] for s in da_va}
    assert not (vt & vv), "DA train/val video overlap"
    train = da_tr + close_tr
    dom = np.array([0] * len(da_tr) + [1] * len(close_tr)); y = np.array([s["label"] for s in train])
    w = np.zeros(len(train))
    for d_, frac in ((0, a.drone_frac), (1, 1 - a.drone_frac)):
        m = dom == d_; cls = np.unique(y[m])
        for c in cls:
            mc = m & (y == c); w[mc] = frac / len(cls) / mc.sum()
    dc = model.data_config
    dtr = CropDataset(train, True, cfg["aug"], cfg["depth"], cfg["pose"], dc["mean"], dc["std"])
    dva = CropDataset(da_va, False, cfg["aug"], cfg["depth"], False, dc["mean"], dc["std"])
    g = torch.Generator(); g.manual_seed(a.seed)
    L = DataLoader(dtr, a.bs, sampler=WeightedRandomSampler(torch.from_numpy(w), a.samples_per_epoch, replacement=True, generator=g),
                   num_workers=8, pin_memory=True, drop_last=True, worker_init_fn=worker_init_fn, persistent_workers=True)
    meta = {"exp_id": a.exp_id, "init": a.init, "cfg": cfg, "args": vars(a), "n_da_train": len(da_tr), "n_close_replay": len(close_tr), "n_da_val": len(da_va),
            "da_train_counts": {FINE[i]: int(c) for i, c in enumerate(np.bincount(y[dom == 0], minlength=len(FINE)))},
            "da_split_sha16": hashlib.sha256((ROOT / "datasets/manifests_crossview/da_split.json").read_bytes()).hexdigest()[:16],
            "code_sha16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], "command": " ".join(sys.argv)}
    json.dump(meta, open(run / "config.json", "w"), indent=1, default=str)
    model.train(); model.set_trainable(a.k_blocks, cfg["pose"], cfg["depth"])
    bb = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("spatial.backbone.")]
    other = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("spatial.backbone.")]
    opt = torch.optim.AdamW([{"params": other, "lr": a.lr_heads}, {"params": bb, "lr": a.lr_backbone}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(L))
    # epoch "-1" = the zero-shot initial model on DA-val (reference, never selected unless nothing improves)
    pf, yv, _ = predict(model, dva, cfg); m0 = val_metrics(pf, yv)
    best_key = (m0["coarse_balanced_acc"], m0["fine_macroF1"]); best_ep = -1
    torch.save({"model": model.state_dict(), "epoch": -1, "val": m0, "cfg": cfg, "seed": a.seed, "init": a.init}, ck / "best.pth")
    log = open(run / "log.csv", "w", newline=""); W = None; t0 = time.time()
    print(json.dumps({"epoch": -1, **{k: round(v, 4) for k, v in m0.items()}}), flush=True)
    for ep in range(a.epochs):
        model.train(); tl = []
        for b in L:
            img = b["img"].cuda(non_blocking=True); lab = b["label"].cuda()
            dep = (b["depth"].cuda(non_blocking=True), b["depth_valid"].cuda(non_blocking=True)) if cfg["depth"] else ()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(img, *dep, with_pose=cfg["pose"])
            loss = F.cross_entropy(o["species"].float(), lab, label_smoothing=0.1)
            if cfg["pose"]:
                valid = (b["hm_weight"] > 0).cuda()
                if bool(valid.any()):
                    loss = loss + a.lambda_pose * user_model.masked_heatmap_mse(o["heatmap"].float(), b["heatmap"].cuda(), valid)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); tl.append(loss.item())
        pf, yv, _ = predict(model, dva, cfg); m = val_metrics(pf, yv)
        row = {"epoch": ep, "train_loss": float(np.mean(tl)), **m, "elapsed_s": time.time() - t0}
        if W is None:
            W = csv.DictWriter(log, fieldnames=list(row)); W.writeheader()
        W.writerow(row); log.flush(); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        key = (m["coarse_balanced_acc"], m["fine_macroF1"])
        if key > best_key:
            best_key, best_ep = key, ep
            torch.save({"model": model.state_dict(), "epoch": ep, "val": m, "cfg": cfg, "seed": a.seed, "init": a.init}, ck / "best.pth")
    model.load_state_dict(torch.load(ck / "best.pth", map_location="cpu", weights_only=False)["model"])
    pf, yv, _ = predict(model, dva, cfg); m = val_metrics(pf, yv); correct = pf.argmax(1) == yv
    tau = float(np.percentile(pf.max(1)[correct], 5)) if correct.any() else 0.0
    m.update({"unknown_threshold": tau, "unknown_threshold_source": "DA-val", "best_epoch": best_ep, "zero_shot_daval": m0, "train_time_s": time.time() - t0})
    json.dump(m, open(res / "metrics_val.json", "w"), indent=1)
    np.savez_compressed(res / "pred_val.npz", probs=pf, labels=yv)
    print("DAVAL", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "zero_shot_daval"}))


if __name__ == "__main__":
    main()
