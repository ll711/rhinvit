"""WildBox rhino sequence index / clip sampler checks (skipped if data absent)."""
import json
from pathlib import Path

import pytest

from src.data.wildbox import TrackClipSampler, build_track_index, clip_context_box

ROOT = Path(__file__).resolve().parents[1]
WB = ROOT / "datasets/wildbox"
pytestmark = pytest.mark.skipif(not (WB / "WildBox_val.json").exists(), reason="WildBox not downloaded")


@pytest.fixture(scope="module")
def tracks():
    return {s: build_track_index(WB, s) for s in ("train", "val")}


def test_counts_match_official_metadata(tracks):
    import pandas as pd
    m = pd.read_csv(WB / "metadata/tracks.csv")
    m = m[m.species == "rhino"]
    assert len(tracks["train"]) + len(tracks["val"]) == len(m) == 259
    for s in ("train", "val"):
        for t in tracks[s]:
            row = m[(m.video == t["video"]) & (m.segment == t["segment"]) & (m.track_id == t["track_id"])]
            assert len(row) == 1 and row.split.iloc[0] == s and int(row.n_annotations.iloc[0]) == t["n"]
            assert t["frames"][0]["frame"] == int(row.first_frame.iloc[0]) and t["frames"][-1]["frame"] == int(row.last_frame.iloc[0])


def test_videos_never_shared_between_splits(tracks):
    assert not ({t["video"] for t in tracks["train"]} & {t["video"] for t in tracks["val"]})


@pytest.mark.parametrize("L,step", [(8, 1), (16, 1), (32, 1), (16, 2)])
def test_clips_are_temporally_contiguous(tracks, L, step):
    for s in ("train", "val"):
        smp = TrackClipSampler(tracks[s], L, step)
        assert len(smp) > 0
        for i in range(0, len(smp), 97):
            c = smp[i]
            t = [t for t in tracks[s] if t["key"] == c["key"]][0]
            d = [b - a for a, b in zip(c["frames"][:-1], c["frames"][1:])]
            assert len(c["frames"]) == L and all(x == step * t["segment_step"] for x in d)
            assert c["split"] == s and all(p.startswith(t["group"] + "/" + t["video"] + "/" + t["segment"] + "/") for p in c["file_paths"])


def test_context_box_contains_all_boxes(tracks):
    c = TrackClipSampler(tracks["val"], 16, 1)[0]
    x, y, w, h = clip_context_box(c["bboxes"], 2.0)
    b = c["bboxes"]
    assert (b[:, 0] >= x).all() and (b[:, 1] >= y).all() and (b[:, 0] + b[:, 2] <= x + w).all() and (b[:, 1] + b[:, 3] <= y + h).all()
