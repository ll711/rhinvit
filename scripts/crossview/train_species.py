"""Train one cross-view recognition model (core = the project's model.py RhinoSpatialModel) (close-range data only; WildBox is never loaded here).

  A RGB standard ViT | B + relative depth (HDPE) | C + pose aux | D + depth + pose | E D + cross-view aug

Stage 1: V1 baseline weights. Stage 2a: frozen backbone, species head only. Stage 2b: unfreeze the
last K transformer blocks (K selected on VALIDATION with model A). Pose loss only on samples with real
AP-10K keypoints (loss mask). Checkpoint selection, early stopping and the Unknown threshold use VAL only.
"""
import argparse, csv, hashlib, json, pickle, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from scripts_v2_helpers import best_ckpt
from src.crossview.data import CropDataset
from src.crossview.labels import COARSE, FINE, FINE_TO_COARSE
from src.crossview.model import build_species_model, user_model
from src.utils.seed import set_seed, worker_init_fn

MODELS = {"A": dict(depth=False, pose=False, aug="base"), "B": dict(depth=True, pose=False, aug="base"),
          "C": dict(depth=False, pose=True, aug="base"), "D": dict(depth=True, pose=True, aug="base"),
          "E": dict(depth=True, pose=True, aug="crossview")}
CACHE = ROOT / "cache/crossview"


def sha16(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


@torch.no_grad()
def predict(model, ds, cfg, bs=128):
    model.eval(); L = DataLoader(ds, bs, shuffle=False, num_workers=6, pin_memory=True)
    P, Y, Fe = [], [], []
    for b in L:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(b["img"].cuda(non_blocking=True), *((b["depth"].cuda(non_blocking=True), b["depth_valid"].cuda(non_blocking=True)) if cfg["depth"] else ()))
        P.append(torch.softmax(o["species"].float(), -1).cpu()); Y.append(b["label"]); Fe.append(o["feat"].float().cpu())
    return torch.cat(P).numpy(), torch.cat(Y).numpy(), torch.cat(Fe).numpy()


def coarse(pf):
    pc = np.zeros((len(pf), 3)); np.add.at(pc.T, np.array(FINE_TO_COARSE), pf.T)
    return pc


def val_metrics(pf, y):
    yh = pf.argmax(1); present = sorted(set(y))
    yc = np.array(FINE_TO_COARSE)[y]; ych = coarse(pf).argmax(1)
    rh = yc == 0
    return {"fine_macroF1": float(f1_score(y, yh, labels=present, average="macro", zero_division=0)),
            "fine_acc": float((yh == y).mean()), "coarse_balanced_acc": float(balanced_accuracy_score(yc, ych)),
            "coarse_macroF1": float(f1_score(yc, ych, average="macro", zero_division=0)),
            "rhino_recall": float((ych[rh] == 0).mean()) if rh.any() else float("nan"),
            "rhino_precision": float((yc[ych == 0] == 0).mean()) if (ych == 0).any() else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS)); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k-blocks", type=int, default=4); ap.add_argument("--exp-id", required=True)
    ap.add_argument("--epochs-frozen", type=int, default=2); ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--samples-per-epoch", type=int, default=8000); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lambda-pose", type=float, default=100.0); ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--protocol", choices=["r1", "r2"], default="r2",
                    help="r1 = round-1 behaviour (model.py create_model always seeded 17; pose head trained only after unfreezing); "
                         "r2 = run seed passed to create_model (new modules + worker RNG differ per seed); pose head trained in both stages")
    a = ap.parse_args()
    cfg = dict(MODELS[a.model]); set_seed(a.seed)
    run = ROOT / "runs/crossview" / a.exp_id; ck = ROOT / "checkpoints/crossview" / a.exp_id; res = ROOT / "results/crossview" / a.exp_id
    for d in (run, ck, res):
        d.mkdir(parents=True, exist_ok=True)
    train_s = pickle.load(open(CACHE / "close_train.pkl", "rb")); val_s = pickle.load(open(CACHE / "close_val.pkl", "rb"))
    # leakage guard: groups must be disjoint between train and val; no drone data in training
    gt, gv = {s.get("group") for s in train_s}, {s.get("group") for s in val_s}
    assert not (gt & gv), "group leakage train/val"
    assert not any(s["src"].startswith("wildbox") for s in train_s + val_s), "drone data must not be used"
    v1 = best_ckpt()
    model, rep = build_species_model(v1, cfg["depth"], seed=(a.seed if a.protocol == "r2" else 17)); model.cuda()
    dc = model.data_config
    dtr = CropDataset(train_s, True, cfg["aug"], cfg["depth"], cfg["pose"], dc["mean"], dc["std"])
    dva = CropDataset(val_s, False, cfg["aug"], cfg["depth"], False, dc["mean"], dc["std"])
    y = np.array([s["label"] for s in train_s]); cnt = np.bincount(y, minlength=len(FINE))
    w = 1.0 / np.maximum(cnt[y], 1)
    g = torch.Generator(); g.manual_seed(a.seed)
    sampler = WeightedRandomSampler(torch.from_numpy(w), a.samples_per_epoch, replacement=True, generator=g)
    L = DataLoader(dtr, a.bs, sampler=sampler, num_workers=8, pin_memory=True, drop_last=True, worker_init_fn=worker_init_fn, persistent_workers=True)
    meta = {"exp_id": a.exp_id, "model": a.model, "protocol": a.protocol, "cfg": cfg, "args": vars(a), "weight_transfer": rep,
            "train_counts": {FINE[i]: int(c) for i, c in enumerate(cnt)}, "n_val": len(val_s),
            "code_sha16": sha16(list((ROOT / "src/crossview").glob("*.py")) + [Path(__file__)]),
            "manifest_sha16": hashlib.sha256((ROOT / "datasets/manifests_crossview/MANIFEST_SHA256.json").read_bytes()).hexdigest()[:16],
            "command": " ".join(sys.argv), "gpu": torch.cuda.get_device_name(0)}
    json.dump(meta, open(run / "config.json", "w"), indent=1, default=str)
    log = open(run / "log.csv", "w", newline=""); W = None
    t0 = time.time(); best, bad, step = -1, 0, 0
    phases = [("frozen", a.epochs_frozen, 0), ("unfrozen", a.epochs, a.k_blocks)]
    ep_global = 0
    for phase, E, K in phases:
        # r2: new heads/modules (species head, model.py pose head, depth encoder) train in BOTH stages
        model.set_trainable(K, cfg["pose"] if a.protocol == "r2" else (cfg["pose"] and phase == "unfrozen"), cfg["depth"])
        bb = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("spatial.backbone.")]
        other = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("spatial.backbone.")]
        groups = [{"params": other, "lr": 1e-3 if phase == "frozen" else 5e-4}]
        if bb:
            groups.append({"params": bb, "lr": 5e-5})
        opt = torch.optim.AdamW(groups, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, E * len(L)))
        for ep in range(E):
            model.train(); tl, tp = [], []
            torch.cuda.reset_peak_memory_stats()
            for b in L:
                img = b["img"].cuda(non_blocking=True); lab = b["label"].cuda()
                dep = (b["depth"].cuda(non_blocking=True), b["depth_valid"].cuda(non_blocking=True)) if cfg["depth"] else (None, None)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(img, *dep, with_pose=cfg["pose"])
                loss = F.cross_entropy(o["species"].float(), lab, label_smoothing=0.1)
                if cfg["pose"]:
                    valid = (b["hm_weight"] > 0).cuda()                       # [B,17]; samples without keypoints are all-False
                    if bool(valid.any()):
                        lp = user_model.masked_heatmap_mse(o["heatmap"].float(), b["heatmap"].cuda(), valid)   # model.py loss
                        loss = loss + a.lambda_pose * lp; tp.append(lp.item())
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite loss")
                opt.zero_grad(set_to_none=True); loss.backward()
                gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                if not torch.isfinite(gn):
                    raise RuntimeError("non-finite grad")
                opt.step(); sched.step(); tl.append(loss.item()); step += 1
                if a.max_steps and step >= a.max_steps:
                    break
            pf, yv, _ = predict(model, dva, cfg)
            m = val_metrics(pf, yv)
            vloss = float(-np.log(np.clip(pf[np.arange(len(yv)), yv], 1e-8, 1)).mean())
            row = {"epoch": ep_global, "phase": phase, "k_blocks": K, "train_loss": float(np.mean(tl)), "train_pose_loss": float(np.mean(tp)) if tp else None,
                   "val_loss": vloss, **m, "alpha": model.alpha(),
                   "elapsed_s": time.time() - t0, "peak_mem_MB": torch.cuda.max_memory_allocated() / 2 ** 20}
            if W is None:
                W = csv.DictWriter(log, fieldnames=list(row)); W.writeheader()
            W.writerow(row); log.flush(); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            if m["fine_macroF1"] > best:
                best, bad = m["fine_macroF1"], 0
                torch.save({"model": model.state_dict(), "epoch": ep_global, "phase": phase, "val": m, "cfg": cfg, "seed": a.seed, "model_id": a.model}, ck / "best.pth")
            else:
                bad += 1 if phase == "unfrozen" else 0
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep_global, "phase": phase, "best": best}, ck / "last.pth")
            ep_global += 1
            if a.max_steps and step >= a.max_steps:
                break
            if phase == "unfrozen" and bad >= a.patience:
                break
        if a.max_steps and step >= a.max_steps:
            break
    model.load_state_dict(torch.load(ck / "best.pth", map_location="cpu", weights_only=False)["model"])
    pf, yv, fe = predict(model, dva, cfg)
    m = val_metrics(pf, yv)
    correct = pf.argmax(1) == yv
    tau = float(np.percentile(pf.max(1)[correct], 5)) if correct.any() else 0.0      # Unknown threshold from VALIDATION
    m.update({"unknown_threshold": tau, "val_unknown_rate": float((pf.max(1) < tau).mean()), "train_time_s": time.time() - t0, "best_val_fine_macroF1": best})
    json.dump(m, open(res / "metrics_val.json", "w"), indent=1)
    np.savez_compressed(res / "pred_val.npz", probs=pf, labels=yv)
    print("VAL", json.dumps(m))


if __name__ == "__main__":
    main()
