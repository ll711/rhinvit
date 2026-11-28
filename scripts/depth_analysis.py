"""Sanity analysis of the cached monocular depth (no ground-truth depth exists).

Proxy checks per rhino instance / image (train+val only, test untouched):
  * foreground separation: median relative inverse depth inside the GT box vs a
    surrounding ring (box enlarged x1.5 minus the box). >0 => rhino estimated closer.
  * ground-plane trend: Spearman correlation between image row and row-median
    disparity (expected positive for a ground-level oblique view: lower rows closer).
These are plausibility checks only; they do not measure metric accuracy and say
nothing direct about nadir/oblique UAV imagery, which AP-10K does not contain."""
import _bootstrap  # noqa: F401
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data.ap10k_dataset import load_rhino_split

ROOT = _bootstrap.ROOT


def main():
    rows, imgrows = [], []
    for split in ["train", "val"]:
        images, anns, _ = load_rhino_split(ROOT / "datasets/ap10k/ap-10k", split, 1)
        for iid, im in images.items():
            d = np.load(ROOT / f"depth_cache/da2_small/{split}/{iid}.npy").astype(np.float32)
            lo, hi = np.percentile(d, [2, 98]); dn = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
            rowmed = np.median(dn, 1)
            imgrows.append({"split": split, "image_id": iid, "row_trend_spearman": spearmanr(np.arange(len(rowmed)), rowmed)[0],
                            "raw_min": float(d.min()), "raw_max": float(d.max()), "nonfinite": int((~np.isfinite(d)).sum())})
            for a in [a for a in anns if a["image_id"] == iid]:
                x, y, w, h = a["bbox"]
                H, W = d.shape
                x0, y0, x1, y1 = int(max(0, x)), int(max(0, y)), int(min(W, x + w)), int(min(H, y + h))
                cx, cy = x + w / 2, y + h / 2
                X0, Y0 = int(max(0, cx - 0.75 * w)), int(max(0, cy - 0.75 * h)); X1, Y1 = int(min(W, cx + 0.75 * w)), int(min(H, cy + 0.75 * h))
                ring = np.zeros_like(dn, bool); ring[Y0:Y1, X0:X1] = True; ring[y0:y1, x0:x1] = False
                inside = dn[y0:y1, x0:x1]
                rows.append({"split": split, "ann_id": a["id"], "fg_minus_ring": float(np.median(inside) - np.median(dn[ring])) if ring.any() else np.nan,
                             "box_frac_of_image": w * h / (W * H)})
    inst = pd.DataFrame(rows); img = pd.DataFrame(imgrows)
    out = ROOT / "outputs/depth_analysis"; out.mkdir(parents=True, exist_ok=True)
    inst.to_csv(out / "instance_fg_separation.csv", index=False); img.to_csv(out / "image_row_trend.csv", index=False)
    summ = {"n_instances": len(inst), "frac_rhino_closer_than_ring": float((inst.fg_minus_ring > 0).mean()),
            "median_fg_minus_ring": float(inst.fg_minus_ring.median()),
            "frac_box_covers_>50pct_image": float((inst.box_frac_of_image > 0.5).mean()),
            "n_images": len(img), "frac_images_positive_row_trend": float((img.row_trend_spearman > 0).mean()),
            "median_row_trend_spearman": float(img.row_trend_spearman.median()), "nonfinite_total": int(img.nonfinite.sum())}
    json.dump(summ, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
