"""Evaluate trained checkpoints (GT-bbox top-down protocol).

  python scripts/evaluate.py --split val            # any time
  python scripts/evaluate.py --split test --final   # ONLY after the experiment config is frozen

Writes per-run metrics, per-keypoint errors, per-instance OKS and raw COCO-format
predictions to outputs/eval/<split>/ (JSON + CSV)."""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.ap10k_meta import GROUPS, KEYPOINT_NAMES
from src.engine import evaluate_predictions, make_dataset, make_loader, predict
from src.losses.heatmap_loss import KeypointMSELoss
from src.models.rhinovit import build_model

ROOT = _bootstrap.ROOT
FROZEN = ROOT / "outputs/EXPERIMENT_CONFIG_FROZEN.json"


def load(ckpt_path, device="cuda"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["model"], pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, ck


def eval_run(ckpt_path, split, device="cuda"):
    model, cfg, ck = load(ckpt_path, device)
    cfg["data"]["root"] = str(ROOT / "datasets/ap10k/ap-10k")
    cfg["data"]["depth_cache"] = str(ROOT / "depth_cache/da2_small")
    dc = model.backbone.data_config
    ds = make_dataset(cfg, split, False, dc["mean"], dc["std"], model.uses_depth)
    loader = make_loader(ds, 32, False, 2)
    preds, scores, loss, _ = predict(model, loader, device, torch.bfloat16, KeypointMSELoss())
    stats, per_inst, pk, results = evaluate_predictions(ds, preds, scores)
    stats["loss"] = loss
    return stats, per_inst, pk, results, ds, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--runs", nargs="*", default=None, help="checkpoint dirs (default: checkpoints/*/seed*)")
    args = ap.parse_args()
    if args.split == "test":
        assert args.final and FROZEN.exists(), "test evaluation requires a frozen experiment config"
    runs = [Path(r) for r in args.runs] if args.runs else sorted((ROOT / "checkpoints").glob("*/seed*"))
    out = ROOT / "outputs/eval" / args.split
    out.mkdir(parents=True, exist_ok=True)
    rows, pk_rows, inst_rows = [], [], []
    for r in runs:
        ckp = r / "best.pth"
        if not ckp.exists():
            continue
        stats, per_inst, pk, results, ds, ck = eval_run(ckp, args.split)
        model_name, seed = r.parent.name, r.name
        alpha = float(ck["model"].get("backbone.pe.alpha", torch.tensor(float("nan"))))
        rows.append({"model": model_name, "seed": seed, "best_epoch": ck["epoch"], "alpha": alpha, **stats})
        for k, n in enumerate(KEYPOINT_NAMES):
            pk_rows.append({"model": model_name, "seed": seed, "keypoint": n, "norm_err": pk["norm_err"][k],
                            "pck@0.1": pk["pck@0.1"][k], "n": pk["count"][k]})
        ann = {a["id"]: a for a in ds.coco_gt["annotations"]}
        for aid, o in per_inst.items():
            a = ann[aid]
            inst_rows.append({"model": model_name, "seed": seed, "ann_id": aid, "image_id": a["image_id"],
                              "oks": o, "num_keypoints": a["num_keypoints"], "area": a["area"]})
        with open(out / f"pred_{model_name}_{seed}.json", "w") as f:
            json.dump(results, f)
        print(model_name, seed, {k: round(v, 4) for k, v in stats.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_per_run.csv", index=False)
    pd.DataFrame(pk_rows).to_csv(out / "per_keypoint.csv", index=False)
    inst = pd.DataFrame(inst_rows)
    inst.to_csv(out / "per_instance_oks.csv", index=False)
    agg = df.groupby("model")[["AP", "AP50", "AP75", "AR", "loss", "alpha"]].agg(["mean", "std", "count"])
    agg.to_csv(out / "metrics_summary.csv")
    print(agg.round(4).to_string())
    # subgroup analysis: by number of labelled keypoints (visibility / occlusion proxy)
    if len(inst):
        inst["vis_bin"] = pd.cut(inst.num_keypoints, [0, 10, 13, 17], labels=["<=10", "11-13", "14-17"])
        inst["size_bin"] = pd.qcut(inst.area, 3, labels=["small_tercile", "mid_tercile", "large_tercile"])
        sub = pd.concat([inst.groupby(["model", "vis_bin"], observed=True).oks.agg(["mean", "count"]).reset_index().assign(group="visible_kpts").rename(columns={"vis_bin": "bin"}),
                         inst.groupby(["model", "size_bin"], observed=True).oks.agg(["mean", "count"]).reset_index().assign(group="size").rename(columns={"size_bin": "bin"})])
        sub.to_csv(out / "subgroup_oks.csv", index=False)
        pk = pd.DataFrame(pk_rows)
        grp = []
        for g, ids in GROUPS.items():
            names = [KEYPOINT_NAMES[i] for i in ids]
            s = pk[pk.keypoint.isin(names)].groupby("model")[["norm_err", "pck@0.1"]].mean().reset_index().assign(group=g)
            grp.append(s)
        pd.concat(grp).to_csv(out / "keypoint_group_errors.csv", index=False)


if __name__ == "__main__":
    main()
