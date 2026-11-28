"""Phase 10 figures: depth maps / patch grid, training curves, alpha curves,
ablation comparison, predictions vs GT, heatmaps, attention & rollout, and
ALL test predictions sorted by OKS (failure cases are not cherry-picked)."""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data import transforms as T
from src.data.ap10k_meta import KEYPOINT_NAMES
from src.engine import make_dataset
from src.metrics.decode import decode_heatmaps, heatmap_to_input
from src.utils.attention import attention_rollout, get_attention_maps
from src.utils.vis import colorize, draw_grid, draw_pose, montage, overlay, save_rgb

ROOT = _bootstrap.ROOT
FIG = ROOT / "outputs/figures"
# categorical slots in fixed order (reference palette, light mode)
COLORS = {"baseline": "#2a78d6", "rhinovit": "#eb6834", "fixed_depth": "#1baf7a", "depth_only": "#eda100",
          "ctrl_const_depth": "#e87ba4", "ctrl_shuffle_depth": "#008300"}
LABELS = {"baseline": "A: 2D PE (baseline)", "depth_only": "B: depth-only PE", "fixed_depth": "C: 2D + fixed-α depth",
          "rhinovit": "D: RhinoViT (2D + learnable-α depth)", "ctrl_const_depth": "Dc: D-ctrl constant depth",
          "ctrl_shuffle_depth": "Ds: D-ctrl shuffled depth"}
ORDER = ["baseline", "depth_only", "fixed_depth", "rhinovit", "ctrl_const_depth", "ctrl_shuffle_depth"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "font.size": 9, "lines.linewidth": 2})


def depth_figures(cfg):
    ds = make_dataset(cfg, "val", False, (0.5,) * 3, (0.5,) * 3, True)
    tiles = []
    for inst in ds.instances[:8]:
        img = ds.get_image(inst["image_id"])
        raw = ds.get_depth(inst["image_id"]).astype(np.float32)
        s = ds.build(inst)
        crop, dep = s["img_uint8"], s["depth"]
        patch = cv2.resize(cv2.resize(dep, (14, 14), interpolation=cv2.INTER_AREA), (224, 224), interpolation=cv2.INTER_NEAREST)
        sc = 224 / img.shape[0]
        full = cv2.resize(img, (int(img.shape[1] * sc), 224)); fulld = cv2.resize(colorize(raw), (int(img.shape[1] * sc), 224))
        row = np.concatenate([full, fulld, draw_grid(crop, 14), colorize(dep, vmin=0, vmax=1),
                              draw_grid(colorize(patch, vmin=0, vmax=1), 14)], 1)
        tiles.append(row)
    w = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, w - t.shape[1]), (0, 0)), constant_values=255) for t in tiles]
    save_rgb(FIG / "depth_maps_val.jpg", montage(tiles, 1))
    print("depth fig ok")


def curves():
    logs = []
    for m in ORDER:
        for f in sorted((ROOT / "checkpoints" / m).glob("seed*/log.csv")):
            d = pd.read_csv(f); d["model"] = m; d["seed"] = f.parent.name; logs.append(d)
    if not logs:
        return
    L = pd.concat(logs)
    for metric, fname, title in [("train_loss", "curve_train_loss.png", "Training loss (heatmap MSE)"),
                                 ("val_loss", "curve_val_loss.png", "Validation loss"),
                                 ("AP", "curve_val_ap.png", "Validation OKS AP")]:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for m in ORDER:
            g = L[L.model == m]
            if g.empty:
                continue
            mean = g.groupby("epoch")[metric].mean()
            ax.plot(mean.index, mean.values, color=COLORS[m], label=LABELS[m])
        ax.set_xlabel("epoch"); ax.set_title(title + " (mean over seeds; runs stop early at different epochs)", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(FIG / fname, dpi=160); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for s, g in L[L.model == "rhinovit"].groupby("seed"):
        axs[0].plot(g.epoch, g.alpha, label=s, color=COLORS["rhinovit"], alpha=0.4 + 0.2 * len(axs[0].lines))
        axs[1].plot(g.epoch, g.alpha_grad_abs, label=s, color=COLORS["rhinovit"], alpha=0.4 + 0.2 * len(axs[1].lines))
    axs[0].set_title("Learnable fusion weight α (Model D)"); axs[0].set_xlabel("epoch"); axs[0].legend(frameon=False, fontsize=7)
    axs[1].set_title("|∂L/∂α| (mean per epoch)"); axs[1].set_xlabel("epoch"); axs[1].set_yscale("log")
    fig.tight_layout(); fig.savefig(FIG / "curve_alpha.png", dpi=160); plt.close(fig)
    sc = L[L.model == "rhinovit"].groupby("epoch")[["tok_std", "pos2d_std", "alpha_edepth_std"]].mean()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for c, col, lab in [("tok_std", "#2a78d6", "patch embedding E_patch"), ("pos2d_std", "#1baf7a", "2D pos-embed E_2D"),
                        ("alpha_edepth_std", "#eb6834", "α·E_depth")]:
        ax.plot(sc.index, sc[c], color=col, label=lab)
    ax.set_yscale("log"); ax.set_title("Token-level feature scale (std), Model D"); ax.set_xlabel("epoch"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "feature_scale.png", dpi=160); plt.close(fig)
    print("curves ok")


def ablation_bar(split):
    f = ROOT / f"outputs/eval/{split}/metrics_per_run.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
    for ax, met in zip(axs, ["AP", "AP50", "AP75"]):
        ms = [m for m in ORDER if m in set(d.model)]
        for i, m in enumerate(ms):
            v = d[d.model == m][met].values
            ax.bar(i, v.mean(), color=COLORS[m], width=0.7)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, color="#0b0b0b", capsize=3, lw=1)
            ax.scatter([i] * len(v), v, color="#0b0b0b", s=8, zorder=3)
            top = v.mean() + (v.std(ddof=1) if len(v) > 1 else 0)
            ax.text(i, top + 0.008, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([LABELS[m].split(":")[0] for m in ms])
        ax.set_title(f"{split} {met} (mean ± s.d., dots = seeds)")
        lo = max(0, d[met].min() - 0.1); ax.set_ylim(lo, min(1.0, d[met].max() + 0.06))
    fig.tight_layout(); fig.savefig(FIG / f"ablation_{split}.png", dpi=160); plt.close(fig)
    print("ablation fig ok")


def load_model(path):
    from scripts.evaluate import load
    return load(path)


def prediction_figures(seed):
    import sys; sys.path.insert(0, str(ROOT / "scripts"))
    from evaluate import load
    mA, cfgA, _ = load(ROOT / f"checkpoints/baseline/{seed}/best.pth")
    mD, cfgD, ckD = load(ROOT / f"checkpoints/rhinovit/{seed}/best.pth")
    for c in (cfgA, cfgD):
        c["data"]["root"] = str(ROOT / "datasets/ap10k/ap-10k"); c["data"]["depth_cache"] = str(ROOT / "depth_cache/da2_small")
    dc = mD.backbone.data_config
    ds = make_dataset(cfgD, "test", False, dc["mean"], dc["std"], True)
    oks = pd.read_csv(ROOT / "outputs/eval/test/per_instance_oks.csv")
    oksD = oks[(oks.model == "rhinovit") & (oks.seed == seed)].set_index("ann_id").oks
    oksA = oks[(oks.model == "baseline") & (oks.seed == seed)].set_index("ann_id").oks
    tiles, att_tiles, records = [], [], []
    order = sorted(range(len(ds)), key=lambda i: oksD.get(ds.instances[i]["id"], np.nan) if not np.isnan(oksD.get(ds.instances[i]["id"], np.nan)) else 9)
    for i in order:
        it = ds[i]; a = ds.instances[i]
        s = ds.build(a)
        x = it["img"][None].cuda(); dep = it["depth"][None].cuda()
        with torch.no_grad():
            hA = mA(x).float().cpu().numpy(); hD = mD(x, dep).float().cpu().numpy()
        cA, _ = decode_heatmaps(hA); cD, mvD = decode_heatmaps(hD)
        pA = heatmap_to_input(cA[0], 224, 56); pD = heatmap_to_input(cD[0], 224, 56)
        crop = s["img_uint8"]
        gt = draw_pose(crop, s["kpts"], s["vis"], label="GT")
        pa = draw_pose(crop, pA, np.ones(17), label=f"A  OKS={oksA.get(a['id'], np.nan):.2f}")
        pd_ = draw_pose(crop, pD, np.ones(17), label=f"D  OKS={oksD.get(a['id'], np.nan):.2f}")
        hm = overlay(crop, hD[0].max(0), 0.55)
        tiles.append(np.concatenate([gt, pa, pd_, hm, colorize(s["depth"], vmin=0, vmax=1)], 1))
        records.append({"ann_id": a["id"], "image_id": a["image_id"], "oks_D": oksD.get(a["id"]), "oks_A": oksA.get(a["id"]),
                        "num_keypoints": a["num_keypoints"]})
        if len(att_tiles) < 12 and i % 4 == 0 or i in order[:4]:
            row = [crop]
            for m, dd in ((mA, None), (mD, dep)):
                att = get_attention_maps(m, x, dd)
                roll = attention_rollout(att)[0, 0, 1:].reshape(14, 14).numpy()
                last = att[-1][0].mean(0)                        # [197,197]
                nose = pD[2]; patch = int(min(13, max(0, nose[1] // 16)) * 14 + min(13, max(0, nose[0] // 16)))
                q = last[1 + patch, 1:].reshape(14, 14).numpy()
                row += [overlay(crop, roll / roll.max(), 0.55), overlay(crop, q / q.max(), 0.55)]
            att_tiles.append(np.concatenate(row, 1))
    # all test instances, sorted worst -> best by Model D OKS (no cherry-picking)
    for k in range(0, len(tiles), 12):
        save_rgb(FIG / f"test_predictions_sorted_{k // 12:02d}.jpg", montage(tiles[k:k + 12], 1))
    save_rgb(FIG / "failure_cases_worst8.jpg", montage(tiles[:8], 1))
    save_rgb(FIG / "attention_A_vs_D.jpg", montage(att_tiles, 1))
    pd.DataFrame(records).to_csv(ROOT / "outputs/eval/test/visualised_instances.csv", index=False)
    # per-head CLS attention of last layer, one example
    x = ds[order[-1]]["img"][None].cuda(); dep = ds[order[-1]]["depth"][None].cuda()
    att = get_attention_maps(mD, x, dep)[-1][0]
    crop = ds.build(ds.instances[order[-1]])["img_uint8"]
    heads = [overlay(crop, (att[h, 0, 1:].reshape(14, 14) / att[h, 0, 1:].max()).numpy(), 0.55) for h in range(6)]
    save_rgb(FIG / "attention_heads_last_layer_D.jpg", montage(heads, 6))
    print("prediction figs ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="*", default=["depth", "curves", "ablation", "pred"])
    ap.add_argument("--seed", default="seed42")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    from src.utils.config import load_config
    cfg = load_config(ROOT / "configs/rhinovit.yaml")
    cfg["data"]["root"] = str(ROOT / cfg["data"]["root"]); cfg["data"]["depth_cache"] = str(ROOT / cfg["data"]["depth_cache"])
    if "depth" in args.what: depth_figures(cfg)
    if "curves" in args.what: curves()
    if "ablation" in args.what:
        ablation_bar("val"); ablation_bar("test")
    if "pred" in args.what: prediction_figures(args.seed)


if __name__ == "__main__":
    main()
