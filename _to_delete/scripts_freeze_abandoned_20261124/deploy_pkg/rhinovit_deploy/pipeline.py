"""Frozen end-to-end inference: frame (RGB uint8) -> OWLv2 animal boxes -> (depth) -> crops -> frozen recognizer
-> English species label / 'Unknown', confidence, coarse class and (pose-trained models) 17 keypoints.
Behaviour is NOT predicted (no human-reviewed behaviour labels exist; the behaviour head was never trained).
"""
import numpy as np
import torch

from src.data.ap10k_meta import KEYPOINT_NAMES

from .preprocess import make_samples
from .recognizer import FrozenRecognizer, keypoints_to_frame
from .release import inference_config
from .thirdparty import DepthEstimator, Detector


class Pipeline:
    def __init__(self, model_id, precision=None, detector=None, depth=None, device="cuda"):
        ic = inference_config()
        self.precision = precision or ic["recognizer"]["precision"]
        self.rec = FrozenRecognizer(model_id, device=device)
        self.det = detector or Detector(device=device)
        self.depth = (depth or DepthEstimator(device=device)) if self.rec.uses_depth else None
        self.kp_thr = float(ic["pose"]["draw_threshold"])

    @torch.inference_mode()
    def __call__(self, rgb, boxes=None, thr=None):
        """boxes=None -> OWLv2 proposals at the frozen operating threshold; otherwise externally supplied
        [x, y, w, h] boxes (e.g. ground truth) are classified."""
        dets = self.det(rgb, thr) if boxes is None else [list(b[:4]) + [None] for b in boxes]
        if not dets:
            return []
        dep = self.depth(rgb) if self.depth is not None else None
        samples, Ms = make_samples(rgb, dep, dets)
        P, K, V = self.rec.predict_samples(samples, self.precision)
        out = []
        for n, (d, dec) in enumerate(zip(dets, self.rec.decide(P))):
            r = {"bbox_xywh": [round(float(x), 1) for x in d[:4]], "detector_score": None if d[4] is None else round(float(d[4]), 4), **dec,
                 "probs": [round(float(x), 6) for x in P[n]], "behaviour": None}
            if K is not None:
                kf = keypoints_to_frame(K[n], Ms[n])
                r["keypoints"] = {KEYPOINT_NAMES[j]: [round(float(kf[j, 0]), 1), round(float(kf[j, 1]), 1), round(float(V[n, j]), 3)] for j in range(len(KEYPOINT_NAMES))}
                r["keypoint_draw_threshold"] = self.kp_thr
            out.append(r)
        return out


def label_text(r):
    return "Unknown" if r["unknown"] else f"{r['species']} | Confidence: {100 * r['confidence']:.1f}%"
