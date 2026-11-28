"""Golden-set evaluation shared by tools/make_reference.py (run once on the reference GPU when the release was
frozen) and tools/verify_release.py (run on any target GPU, e.g. RTX 4060 Laptop 8 GB)."""
import json, pickle

import numpy as np
import torch

from .pipeline import Pipeline
from .recognizer import FrozenRecognizer
from .release import GOLDEN, models_config
from .thirdparty import DepthEstimator, Detector

import cv2


def load_golden():
    G = pickle.load(open(GOLDEN / "golden_crops.pkl", "rb"))
    F = json.load(open(GOLDEN / "golden_frames.json", encoding="utf-8"))
    return G, F


def crop_predictions(models=None, precisions=("bf16", "fp32")):
    """{f'{set}|{model}|{precision}': probs, f'kp|{set}|{model}|{precision}': keypoints} for every release model."""
    G, _ = load_golden()
    out = {}
    for mid in (models or list(models_config()["models"])):
        rec = FrozenRecognizer(mid)
        for sname, samples in G["sets"].items():
            for prec in precisions:
                P, K, _ = rec.predict_samples(samples, prec, batch_size=128)
                out[f"{sname}|{mid}|{prec}"] = P.astype(np.float32)
                if K is not None:
                    out[f"kp|{sname}|{mid}|{prec}"] = K.astype(np.float32)
        del rec; torch.cuda.empty_cache()
    return out


def frame_predictions(models):
    """End-to-end outputs on the golden frames (detector proposals and ground-truth boxes) for the given models."""
    _, F = load_golden()
    det, dep = Detector(), DepthEstimator()
    out = {"detector": {}, "pipelines": {}}
    frames = {f["file"]: cv2.cvtColor(cv2.imread(str(GOLDEN / "frames" / f["file"])), cv2.COLOR_BGR2RGB) for f in F["frames"]}
    for f in F["frames"]:
        out["detector"][f["file"]] = det(frames[f["file"]])
    for mid in models:
        pipe = Pipeline(mid, detector=det, depth=dep)
        out["pipelines"][mid] = {f["file"]: {"detector_boxes": pipe(frames[f["file"]]),
                                             "gt_boxes": pipe(frames[f["file"]], boxes=[g["bbox"] for g in f["gt"]])} for f in F["frames"]}
        del pipe; torch.cuda.empty_cache()
    return out


def compare_probs(ref, new, margin=0.05):
    """Probability-level agreement; argmax disagreements are only counted where the reference top-1/top-2 margin
    exceeds `margin` (near-ties can legitimately flip between GPU architectures)."""
    ref, new = np.asarray(ref, np.float64), np.asarray(new, np.float64)
    d = np.abs(ref - new)
    srt = np.sort(ref, 1); mg = srt[:, -1] - srt[:, -2]
    agree = ref.argmax(1) == new.argmax(1)
    return {"n": int(len(ref)), "max_abs_diff": float(d.max()) if d.size else 0.0, "mean_abs_diff": float(d.mean()) if d.size else 0.0,
            "argmax_agreement": float(agree.mean()) if len(ref) else 1.0,
            "argmax_disagreements_with_margin": int((~agree & (mg > margin)).sum())}


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0); u = a[2] * a[3] + b[2] * b[3] - i
    return i / u if u > 0 else 0.0


def compare_detections(ref, new, iou_thr=0.9):
    """Greedy one-to-one matching of reference vs new detections of the same frame."""
    used, matched, sdiff = set(), 0, []
    for r in ref:
        best, bj = 0.0, -1
        for j, n in enumerate(new):
            if j not in used:
                v = iou(r[:4], n[:4])
                if v > best:
                    best, bj = v, j
        if best >= iou_thr:
            used.add(bj); matched += 1; sdiff.append(abs(r[4] - new[bj][4]))
    return {"n_ref": len(ref), "n_new": len(new), "matched": matched, "max_score_diff": float(max(sdiff)) if sdiff else 0.0}
