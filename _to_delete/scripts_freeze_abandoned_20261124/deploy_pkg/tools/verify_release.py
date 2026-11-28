"""Verify a deployed copy of the frozen RhinoViT release on the current machine.

  1. SHA-256 of every file in SHA256SUMS.txt (weights, third-party models, code, configs, golden data)
  2. every release model: recompute the golden crop outputs (bf16 + fp32) and compare with the reference GPU
  3. primary models: end-to-end golden frames (OWLv2 proposals + depth + recognizer) vs the reference GPU
Writes results/verify_<gpu>.json and exits non-zero on failure.

Pass criteria (cross-GPU, different architectures are not bit-identical):
  fp32 : max |delta p| <= 2e-3 and no argmax flip where the reference top-1/top-2 margin > 0.01
  bf16 : mean |delta p| <= 5e-3 and no argmax flip where the reference margin > 0.05
  frames: every reference detection matched (IoU >= 0.9), same count, |delta score| <= 0.02,
          identical displayed labels (species / Unknown) for matched boxes whose confidence is >= 0.02 away from tau

  python code/tools/verify_release.py [--skip-sha] [--skip-frames]
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rhinovit_deploy.golden import compare_detections, compare_probs, crop_predictions, frame_predictions, iou
from rhinovit_deploy.release import GOLDEN, RESULTS, gpu_info, gpu_tag, models_config, verify_checksums


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-sha", action="store_true"); ap.add_argument("--skip-frames", action="store_true"); a = ap.parse_args()
    t0 = time.time(); R = {"started": time.strftime("%FT%T"), "gpu": gpu_info()}; ok = True
    if not a.skip_sha:
        R["sha256"] = verify_checksums(); ok &= R["sha256"]["ok"]
        print("SHA-256:", "OK" if R["sha256"]["ok"] else "FAILED", R["sha256"]["checked"], "files", flush=True)
    ref = np.load(GOLDEN / "reference_rtx5080.npz")
    new = crop_predictions()
    R["crops"] = {}
    for k in ref.files:
        if k.startswith("kp|"):
            d = float(np.abs(ref[k] - new[k]).max())
            R["crops"][k] = {"max_abs_keypoint_diff_px": d, "pass": d <= (1.0 if k.endswith("fp32") else 3.0)}
        else:
            prec = k.split("|")[-1]
            c = compare_probs(ref[k], new[k], margin=0.01 if prec == "fp32" else 0.05)
            c["pass"] = (c["max_abs_diff"] <= 2e-3 if prec == "fp32" else c["mean_abs_diff"] <= 5e-3) and c["argmax_disagreements_with_margin"] == 0
            R["crops"][k] = c
        ok &= R["crops"][k]["pass"]
    print("golden crops:", sum(v["pass"] for v in R["crops"].values()), "/", len(R["crops"]), "comparisons pass", flush=True)
    if not a.skip_frames:
        fref = json.load(open(GOLDEN / "reference_rtx5080_frames.json", encoding="utf-8"))["frames"]
        fnew = frame_predictions(list(fref["pipelines"]))
        taus = {m: c["unknown_threshold"] for m, c in models_config()["models"].items()}
        R["frames"] = {"detector": {f: compare_detections(fref["detector"][f], fnew["detector"][f]) for f in fref["detector"]}, "labels": {}}
        for f, c in R["frames"]["detector"].items():
            c["pass"] = c["matched"] == c["n_ref"] == c["n_new"] and c["max_score_diff"] <= 0.02; ok &= c["pass"]
        for mid, per in fref["pipelines"].items():
            agree = tot = 0
            for f, modes in per.items():
                for mode in ("detector_boxes", "gt_boxes"):
                    for r in modes[mode]:
                        best = max(fnew["pipelines"][mid][f][mode], key=lambda n: iou(r["bbox_xywh"], n["bbox_xywh"]), default=None)
                        if best is None or abs(r["confidence"] - taus[mid]) < 0.02:
                            continue
                        tot += 1; agree += best["species"] == r["species"]
            R["frames"]["labels"][mid] = {"compared": tot, "agree": agree, "pass": agree == tot}; ok &= agree == tot
        print("golden frames:", "OK" if all(v["pass"] for v in R["frames"]["detector"].values()) and all(v["pass"] for v in R["frames"]["labels"].values()) else "FAILED", flush=True)
    R["pass"] = bool(ok); R["elapsed_s"] = time.time() - t0
    RESULTS.mkdir(exist_ok=True); out = RESULTS / f"verify_{gpu_tag()}.json"
    json.dump(R, open(out, "w", encoding="utf-8"), indent=1)
    print("RESULT:", "PASS" if ok else "FAIL", "->", out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
