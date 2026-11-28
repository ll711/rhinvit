"""Per-instance box metadata for evaluation-time analysis (the cached crops store only box_px).

WildBox per-instance metadata for drone TEST samples (evaluation-time slicing only; nothing here
is used for training or model selection). Joins drone crops to WildBox annotations by
(file_path, track_id) and adds: bbox, box_wh, visibility, truncation and the camera elevation angle
relative to the animal (90 deg = top-down / nadir, 0 deg = horizontal side view), computed from the
annotated 3D box orientation R_cam (column 1 = animal vertical axis, see src/data/wildbox_motion.py)
and the 3D centre in camera coordinates."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WB = ROOT / "datasets/wildbox"
HEIGHT_COL = 1


def _index():
    idx = {}
    for sp in ("train", "val"):
        d = json.load(open(WB / f"WildBox_{sp}.json"))
        ims = {im["id"]: im["file_path"] for im in d["images"]}
        for a in d["annotations"]:
            idx[(ims[a["image_id"]], int(a["track_id"]))] = a
    return idx


def elevation_deg(a):
    if not a.get("valid3D", False) or a.get("R_cam") is None or a.get("center_cam") is None:
        return None
    up = np.asarray(a["R_cam"], float)[:, HEIGHT_COL]; c = np.asarray(a["center_cam"], float)
    to_cam = -c / max(np.linalg.norm(c), 1e-9)
    return float(np.degrees(np.arcsin(min(1.0, abs(float(up @ to_cam)) / max(np.linalg.norm(up), 1e-9)))))


def enrich(samples):
    """Adds metadata in place to WildBox animal crops (src == 'wildbox'); returns number matched."""
    idx = _index(); n = 0
    for s in samples:
        if s.get("src") != "wildbox" or not s.get("track"):
            continue
        tid = int(s["track"].rsplit("/t", 1)[-1])
        a = idx.get((s["file_path"], tid))
        if a is None:
            continue
        s["bbox"] = [float(v) for v in a["bbox"]]; s["box_wh"] = (float(a["bbox"][2]), float(a["bbox"][3]))
        s["visibility"] = float(a.get("visibility", np.nan)); s["truncation"] = float(a.get("truncation", np.nan))
        s["elevation_deg"] = elevation_deg(a); n += 1
    return n


def enrich_ap10k(samples):
    """Adds bbox / box_wh to AP-10K animal crops by matching (image_id, sqrt(w*h) == box_px) against the
    official split-1 annotations. Returns (matched, ambiguous_or_missing)."""
    from collections import defaultdict
    anns = defaultdict(list)
    for sp in ("train", "val", "test"):
        d = json.load(open(ROOT / f"datasets/ap10k/ap-10k/annotations/ap10k-{sp}-split1.json"))
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
    ok = bad = 0
    for s in samples:
        if s.get("src") != "ap10k":
            continue
        c = [a for a in anns.get(s["image_id"], []) if abs(np.sqrt(a["bbox"][2] * a["bbox"][3]) - s["box_px"]) < 1e-3]
        if len(c) == 1:
            s["bbox"] = [float(v) for v in c[0]["bbox"]]; s["box_wh"] = (float(c[0]["bbox"][2]), float(c[0]["bbox"][3])); ok += 1
        else:
            bad += 1
    return ok, bad
