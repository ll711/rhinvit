"""WildBox (rhino subset) loading, track-sequence index and clip sampling.

Design rules (RhinoViT V2):
  * A sample is a CLIP of consecutive annotated frames of ONE animal track,
    keyed by (video, segment, track_id) - never an isolated image.
  * Native frame numbers and per-step intervals are kept; no global resampling.
    Clips are only formed inside a contiguous run (no annotation gap).
  * Splits come from the official video-level JSONs; a clip never mixes splits
    (whole videos belong to one split).
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RHINO_CAT = 1004
FRAME_RE = re.compile(r"^(rhin\d)/([^/]+)/(seg\d+)/frame_(\d+)\.jpg$")
ANNOTATED_HZ = 10.0     # paper: "The frames are sampled at 10 Hz" (arXiv 2606.21309)


def parse_path(fp):
    m = FRAME_RE.match(fp)
    if not m:
        return None
    g, v, s, f = m.groups()
    return g, v, s, int(f)


def load_rhino(root, split):
    d = json.load(open(Path(root) / f"WildBox_{split}.json"))
    imgs = {}
    for im in d["images"]:
        p = parse_path(im["file_path"])
        if p:
            imgs[im["id"]] = dict(im, group=p[0], video=p[1], segment=p[2], frame=p[3], split=split)
    anns = [a for a in d["annotations"] if a["image_id"] in imgs]
    assert all(a["category_id"] == RHINO_CAT for a in anns), "non-rhino annotation inside rhino group"
    info = {k: v for k, v in d["info"].items()}
    return imgs, anns, info


def build_track_index(root, split):
    """Returns list of tracks; each track has ordered per-frame records and
    contiguous runs (split where the native-frame step exceeds the segment's
    modal step)."""
    imgs, anns, info = load_rhino(root, split)
    seg_frames = defaultdict(set)
    for im in imgs.values():
        seg_frames[(im["group"], im["video"], im["segment"])].add(im["frame"])
    seg_step = {}
    for k, fr in seg_frames.items():
        fr = sorted(fr)
        diffs = np.diff(fr)
        seg_step[k] = int(np.bincount(diffs).argmax()) if len(diffs) else 0
    tracks = defaultdict(list)
    for a in anns:
        im = imgs[a["image_id"]]
        tracks[(im["group"], im["video"], im["segment"], a["track_id"])].append(
            {"frame": im["frame"], "image_id": im["id"], "ann_id": a["id"], "file_path": im["file_path"],
             "bbox": a["bbox"], "truncation": a.get("truncation"), "visibility": a.get("visibility"),
             "center_cam": a.get("center_cam"), "R_cam": a.get("R_cam"), "dimensions": a.get("dimensions"),
             "valid3D": a.get("valid3D"), "bbox_source": a.get("bbox_source")})
    out = []
    for (g, v, s, tid), recs in sorted(tracks.items()):
        recs.sort(key=lambda r: r["frame"])
        frames = [r["frame"] for r in recs]
        if len(set(frames)) != len(frames):
            raise ValueError(f"duplicate frame in track {(v, s, tid)}")
        step = seg_step[(g, v, s)]
        runs, cur = [], [0]
        for i in range(1, len(frames)):
            if frames[i] - frames[i - 1] == step:
                cur.append(i)
            else:
                runs.append(cur); cur = [i]
        runs.append(cur)
        out.append({"split": split, "group": g, "video": v, "segment": s, "track_id": tid,
                    "key": f"{v}/{s}/t{tid}", "segment_step": step, "n": len(recs), "frames": recs,
                    "runs": [[r[0], r[-1] + 1] for r in runs],
                    "scene_scale": info.get("scene_scales", {}).get(f"rhino/{v}/{s}"),
                    "provenance": info.get("tracking_provenance", {}).get(f"rhino/{v}/{s}")})
    return out


class TrackClipSampler:
    """Enumerate clips of `length` annotated frames taken every `step` annotated
    frames (step=1 -> native 10 Hz; step=2 -> 5 Hz ...) inside contiguous runs.
    `hop` controls the offset between consecutive clips (hop=length -> no overlap).
    Returns (track_idx, [frame indices into track['frames']])."""

    def __init__(self, tracks, length=16, step=1, hop=None):
        self.tracks, self.length, self.step = tracks, int(length), int(step)
        self.hop = int(hop or length * step)
        self.clips = []
        span = (self.length - 1) * self.step + 1
        for ti, t in enumerate(tracks):
            for a, b in t["runs"]:
                for s in range(a, b - span + 1, self.hop):
                    self.clips.append((ti, list(range(s, s + span, self.step))))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        ti, idx = self.clips[i]
        t = self.tracks[ti]
        recs = [t["frames"][j] for j in idx]
        return {"key": t["key"], "split": t["split"], "frames": [r["frame"] for r in recs],
                "file_paths": [r["file_path"] for r in recs], "bboxes": np.array([r["bbox"] for r in recs], float),
                "dt_s": float(self.step / ANNOTATED_HZ)}   # nominal; native frame numbers are returned too


def clip_context_box(bboxes_xywh, context=2.0, img_wh=(1920, 1080)):
    """One square crop window for the WHOLE clip: union of the track's boxes,
    enlarged by `context` so vegetation / ground / neighbours stay visible and
    the crop does not jitter with the animal (camera motion stays visible)."""
    b = np.asarray(bboxes_xywh, float)
    x0, y0 = b[:, 0].min(), b[:, 1].min()
    x1, y1 = (b[:, 0] + b[:, 2]).max(), (b[:, 1] + b[:, 3]).max()
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * context
    return [cx - s / 2, cy - s / 2, s, s]
