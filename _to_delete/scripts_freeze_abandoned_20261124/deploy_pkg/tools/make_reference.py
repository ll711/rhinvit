"""Run ONCE on the reference GPU (RTX 5080 Laptop 16 GB) when the release is frozen:
  * golden reference outputs of every release model (bf16 + fp32) -> golden/reference_rtx5080.npz
  * end-to-end golden-frame outputs of the primary models -> golden/reference_rtx5080_frames.json
  * consistency of the release code with the predictions saved by the original experiments
    (golden/experiment_reference.npz, bf16) -> golden/experiment_consistency.json
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rhinovit_deploy.golden import compare_probs, crop_predictions, frame_predictions
from rhinovit_deploy.release import GOLDEN, gpu_info, models_config


def main():
    info = gpu_info(); print(json.dumps(info, indent=1), flush=True)
    preds = crop_predictions()
    np.savez_compressed(GOLDEN / "reference_rtx5080.npz", **preds)
    exp = np.load(GOLDEN / "experiment_reference.npz")
    cons = {"note": "release code (bf16, batch 128) vs predictions saved by the original evaluation scripts on the full test splits "
                    "(bf16, batch 128 in dataset order); small differences come from different batch composition", "pairs": {}}
    for k in exp.files:
        sname, mid = k.split("|")
        cons["pairs"][k] = compare_probs(exp[k], preds[f"{sname}|{mid}|bf16"], margin=0.0)
    mc = models_config()
    prim = [m for m, c in mc["models"].items() if c["role"] == "primary"]
    fr = frame_predictions(prim)
    json.dump({"gpu": info, "frames": fr}, open(GOLDEN / "reference_rtx5080_frames.json", "w", encoding="utf-8"), indent=1)
    worst = max(v["max_abs_diff"] for v in cons["pairs"].values()); agree = min(v["argmax_agreement"] for v in cons["pairs"].values())
    cons["summary"] = {"pairs": len(cons["pairs"]), "worst_max_abs_diff": worst, "min_argmax_agreement": agree}
    json.dump({"gpu": info, **cons}, open(GOLDEN / "experiment_consistency.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(cons["summary"], indent=1))


if __name__ == "__main__":
    main()
