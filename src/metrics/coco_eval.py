"""AP-10K compatible OKS keypoint evaluation (pycocotools COCOeval with the
AP-10K per-keypoint sigmas) plus per-instance OKS and per-keypoint errors."""
import contextlib
import copy
import io

import numpy as np

from ..data.ap10k_meta import NUM_KEYPOINTS, OKS_SIGMAS

STAT_NAMES = ["AP", "AP50", "AP75", "APm", "APl", "AR", "AR50", "AR75", "ARm", "ARl"]


def coco_keypoint_eval(gt_dict, results, sigmas=OKS_SIGMAS):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not results:
        return {k: 0.0 for k in STAT_NAMES}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gt = COCO()
        gt.dataset = copy.deepcopy(gt_dict)
        gt.createIndex()
        dt = gt.loadRes(copy.deepcopy(results))
        E = COCOeval(gt, dt, "keypoints")
        E.params.kpt_oks_sigmas = np.asarray(sigmas)
        E.params.useSegm = None
        E.evaluate(); E.accumulate(); E.summarize()
    return {k: float(v) for k, v in zip(STAT_NAMES, E.stats)}


def oks(pred_xy, gt_kpts, area, sigmas=OKS_SIGMAS):
    """COCO OKS between one prediction [K,2] and GT [K,3] (labelled kpts only)."""
    g = np.asarray(gt_kpts, np.float64).reshape(NUM_KEYPOINTS, 3)
    v = g[:, 2] > 0
    if not v.any():
        return float("nan")
    var = (2 * np.asarray(sigmas)) ** 2
    d2 = ((pred_xy - g[:, :2]) ** 2).sum(-1)
    e = d2 / var / (area + np.spacing(1)) / 2
    return float(np.exp(-e[v]).mean())


def per_keypoint_errors(preds, gts):
    """preds: dict ann_id -> [K,2] image coords; gts: list of COCO annotations.
    Returns per-keypoint mean normalised error (by sqrt(area)), PCK@0.1 (by
    max bbox side) and counts over labelled keypoints."""
    err = [[] for _ in range(NUM_KEYPOINTS)]
    pck = [[] for _ in range(NUM_KEYPOINTS)]
    for a in gts:
        if a["id"] not in preds:
            continue
        g = np.asarray(a["keypoints"], np.float64).reshape(NUM_KEYPOINTS, 3)
        p = preds[a["id"]]
        d = np.linalg.norm(p - g[:, :2], axis=-1)
        L = max(a["bbox"][2], a["bbox"][3])
        for k in range(NUM_KEYPOINTS):
            if g[k, 2] > 0:
                err[k].append(d[k] / np.sqrt(max(a["area"], 1.0)))
                pck[k].append(float(d[k] / L < 0.1))
    return {"norm_err": [float(np.mean(e)) if e else float("nan") for e in err],
            "pck@0.1": [float(np.mean(p)) if p else float("nan") for p in pck],
            "count": [len(e) for e in err]}
