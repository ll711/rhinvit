"""Phase 4: pre-compute Depth Anything V2 Small relative inverse depth for every
rhino image of each split (FP16 .npy, original image resolution).

Cache layout: depth_cache/da2_small/<split>/<image_id>.npy + meta.json.
Valid cache entries (same model/revision/config, correct shape, finite) are skipped.
"""
import _bootstrap  # noqa: F401
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from src.data.ap10k_dataset import load_rhino_split
from src.models.depth_estimator import DEFAULT_MODEL, FrozenDepthEstimator

ROOT = _bootstrap.ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="depth_cache/da2_small")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = ROOT / args.out
    data = ROOT / "datasets/ap10k/ap-10k"
    save_dtype = np.float16 if args.dtype == "fp16" else np.float32
    est = FrozenDepthEstimator(args.model, "cuda", torch.float16)
    cfg = {"model_id": args.model, "revision": est.revision, "inference_dtype": "float16",
           "processor": est.processor.to_dict(), "cache_dtype": args.dtype, "resolution": "original image",
           "interpolation": "bicubic", "output_convention": est.output_convention}
    meta_path = out / "meta.json"
    old = json.load(open(meta_path)) if meta_path.exists() else {}
    same_cfg = old.get("config", {}).get("model_id") == cfg["model_id"] and old.get("config", {}).get("revision") == cfg["revision"] \
        and old.get("config", {}).get("cache_dtype") == cfg["cache_dtype"]
    report = {"config": cfg, "splits": {}}
    for split in ["train", "val", "test"]:
        images, _, _ = load_rhino_split(data, split, 1)
        (out / split).mkdir(parents=True, exist_ok=True)
        todo, skipped = [], 0
        for iid, im in images.items():
            p = out / split / f"{iid}.npy"
            if p.exists() and same_cfg and not args.force:
                try:
                    d = np.load(p, mmap_mode="r")
                    if d.shape == (im["height"], im["width"]) and np.isfinite(d).all():
                        skipped += 1
                        continue
                except Exception:
                    pass
            todo.append(iid)
        groups = defaultdict(list)
        for iid in todo:
            groups[(images[iid]["height"], images[iid]["width"])].append(iid)
        t0 = time.time(); nonfinite = 0; per_img = {}
        torch.cuda.synchronize()
        for _, ids in groups.items():
            for i in range(0, len(ids), args.batch):
                chunk = ids[i:i + args.batch]
                imgs = [cv2.cvtColor(cv2.imread(str(data / "data" / images[j]["file_name"])), cv2.COLOR_BGR2RGB) for j in chunk]
                deps = est.predict(imgs)
                for j, d in zip(chunk, deps):
                    bad = ~np.isfinite(d)
                    nonfinite += int(bad.sum())
                    if bad.any():
                        d = np.where(bad, np.nanmedian(np.where(bad, np.nan, d)), d)
                    np.save(out / split / f"{j}.npy", d.astype(save_dtype))
                    per_img[j] = {"min": float(d.min()), "max": float(d.max()), "p2": float(np.percentile(d, 2)),
                                  "p98": float(np.percentile(d, 98)), "file": images[j]["file_name"],
                                  "shape": list(d.shape)}
        torch.cuda.synchronize()
        dt = time.time() - t0
        files = list((out / split).glob("*.npy"))
        report["splits"][split] = {"images": len(images), "generated": len(todo), "skipped_valid": skipped,
                                   "gen_time_s": dt, "time_per_image_s": dt / max(1, len(todo)),
                                   "nonfinite_pixels_replaced": nonfinite,
                                   "storage_bytes": int(sum(f.stat().st_size for f in files)),
                                   "per_image": per_img or old.get("splits", {}).get(split, {}).get("per_image", {})}
        # correspondence check
        missing = [iid for iid in images if not (out / split / f"{iid}.npy").exists()]
        assert not missing, f"missing depth for {missing}"
        print(split, {k: v for k, v in report["splits"][split].items() if k != "per_image"})
    report["total_storage_MB"] = sum(s["storage_bytes"] for s in report["splits"].values()) / 2 ** 20
    with open(meta_path, "w") as f:
        json.dump(report, f, indent=1, default=str)
    print("total MB", report["total_storage_MB"])


if __name__ == "__main__":
    main()
