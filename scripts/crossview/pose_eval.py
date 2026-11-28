"""Pose-head check for the pose-supervised cross-view models (C, D, E): PCK on REAL AP-10K keypoints
of the close-range split (no keypoints are fabricated; WildBox has no keypoint labels, so drone pose
is visual only). model.py's PatchHeatmapHead (56x56) is decoded with argmax + quarter-pixel shift.

  PCK@a : fraction of visible keypoints with error <= a * L, L = max side of the GT animal box in the
          224-px model input (= 224 / 1.5 * 1.2 = 179.2 px for every crop of this protocol).
Reported for all AP-10K species and for rhinos only. close_test requires CONFIG_FROZEN.json.

  python scripts/crossview/pose_eval.py --split close_val|close_test [--exp-ids ...]
"""
import argparse, json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/crossview"))

import numpy as np
import torch

from evaluate import FROZEN, load_model
from src.crossview.rounds import SHARED, letter
from src.crossview.data import EVAL_ZOOM, S, CropDataset, center_affine
from src.data.ap10k_meta import KEYPOINT_NAMES as KP_NAMES
from src.metrics.decode import decode_heatmaps, heatmap_to_input

L_BOX = S / 1.5 * EVAL_ZOOM


@torch.no_grad()
def predict(model, cfg, samples, bs=128):
    dc = model.data_config
    ds = CropDataset(samples, False, "base", cfg["depth"], False, dc["mean"], dc["std"])
    L = torch.utils.data.DataLoader(ds, bs, shuffle=False, num_workers=6, pin_memory=True)
    out = []
    for b in L:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(b["img"].cuda(non_blocking=True), *((b["depth"].cuda(), b["depth_valid"].cuda()) if cfg["depth"] else ()), with_pose=True)
        out.append(o["heatmap"].float().cpu().numpy())
    hm = np.concatenate(out)
    c, mv = decode_heatmaps(hm)
    return heatmap_to_input(c, S, hm.shape[-1]), mv


def gt(samples):
    M = center_affine(EVAL_ZOOM, 0, 0, 0, False)
    xy, vis = [], []
    for s in samples:
        k = s["kpts"]; p = np.concatenate([k[:, :2], np.ones((17, 1))], 1) @ M.T; p = p[:, :2] / p[:, 2:3]
        inside = (p[:, 0] >= 0) & (p[:, 0] <= S - 1) & (p[:, 1] >= 0) & (p[:, 1] <= S - 1)
        xy.append(p); vis.append((k[:, 2] > 0) & inside)
    return np.stack(xy), np.stack(vis)


def pck(pred, gxy, vis, a):
    d = np.linalg.norm(pred - gxy, axis=-1)
    return float((d[vis] <= a * L_BOX).mean()) if vis.any() else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True, choices=["close_val", "close_test"])
    ap.add_argument("--exp-ids", nargs="*", default=None); a = ap.parse_args()
    if a.split == "close_test":
        assert FROZEN.exists(), "freeze first"
    exps = a.exp_ids or [e for e in json.load(open(FROZEN))["experiments"] if letter(e) in "CDE"]
    S_ = [s for s in pickle.load(open(ROOT / "cache/crossview" / f"{a.split}.pkl", "rb")) if "kpts" in s and s.get("n_vis_kpts", 0) > 0]
    gxy, vis = gt(S_); rh = np.array([s["label_name"] == "Rhinoceros" for s in S_])
    res = {"split": a.split, "normaliser_px": L_BOX, "n_instances": len(S_), "n_rhino_instances": int(rh.sum()),
           "n_visible_keypoints": int(vis.sum()), "n_visible_keypoints_rhino": int(vis[rh].sum()), "runs": {}}
    for e in exps:
        model, cfg = load_model(e)
        assert cfg["pose"], f"{e} has no pose supervision"
        p, mv = predict(model, cfg, S_)
        r = {f"PCK@{t}": pck(p, gxy, vis, t) for t in (0.05, 0.1, 0.2)}
        r.update({f"rhino_PCK@{t}": pck(p[rh], gxy[rh], vis[rh], t) for t in (0.05, 0.1, 0.2)})
        r["per_keypoint_PCK@0.1"] = {KP_NAMES[k]: pck(p[:, k:k + 1], gxy[:, k:k + 1], vis[:, k:k + 1], 0.1) for k in range(17)}
        r["mean_error_px"] = float(np.linalg.norm(p - gxy, axis=-1)[vis].mean())
        res["runs"][e] = r; print(e, {k: v for k, v in r.items() if not isinstance(v, dict)}, flush=True)
        del model; torch.cuda.empty_cache()
    SHARED.mkdir(parents=True, exist_ok=True); out = SHARED / f"pose_{a.split}.json"; json.dump(res, open(out, "w"), indent=1); print("saved", out)


if __name__ == "__main__":
    main()
