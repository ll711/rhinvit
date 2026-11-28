import numpy as np
import pytest

from conftest import DATA
from src.data import transforms as T
from src.data.ap10k_dataset import AP10KRhinoDataset, load_rhino_split
from src.data.ap10k_meta import KEYPOINT_NAMES, NUM_KEYPOINTS, flip_permutation


@pytest.mark.parametrize("split,n_img,n_inst", [("train", 140, 179), ("val", 20, 26), ("test", 40, 57)])
def test_dataset_loading(split, n_img, n_inst):
    images, anns, gt = load_rhino_split(DATA, split, 1)
    assert len(images) == n_img and len(anns) == n_inst
    assert all(a["category_id"] == 45 for a in anns)
    ds = AP10KRhinoDataset(DATA, split, train=False, preload=False)
    assert len(ds) == n_inst          # evaluation keeps every GT instance
    item = ds[0]
    assert item["img"].shape == (3, 224, 224) and item["heatmap"].shape == (17, 56, 56)


def test_no_split_leakage():
    ids = {s: {a["image_id"] for a in load_rhino_split(DATA, s, 1)[1]} for s in ["train", "val", "test"]}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])


def test_keypoint_annotation():
    images, anns, gt = load_rhino_split(DATA, "train", 1)
    assert gt["categories"][0]["keypoints"] == KEYPOINT_NAMES and NUM_KEYPOINTS == 17
    for a in anns:
        kp = np.array(a["keypoints"]).reshape(17, 3)
        assert set(np.unique(kp[:, 2])) <= {0, 1, 2}
        assert (kp[:, 2] > 0).sum() == a["num_keypoints"]


def _first_rich_instance(ds):
    return max(ds.instances, key=lambda a: a["num_keypoints"])


def _coord_maps(h, w):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return xs, ys


@pytest.mark.parametrize("scale,rot,flip", [(1.0, 0.0, False), (0.8, 12.0, True), (1.2, -15.0, False), (1.0, 0.0, True)])
def test_rgb_depth_keypoint_alignment(scale, rot, flip):
    """RGB, depth and keypoints are transformed by the same affine matrix: a
    synthetic depth map that stores the source x/y coordinate must read back the
    keypoint's original coordinate at its transformed location."""
    ds = AP10KRhinoDataset(DATA, "train", train=True, preload=False)
    inst = _first_rich_instance(ds)
    im = ds.images[inst["image_id"]]
    xs, ys = _coord_maps(im["height"], im["width"])
    s = ds.build(inst, scale, rot, flip)
    M = s["M"]
    wx, vx = T.warp_depth(xs, M, (224, 224))
    wy, vy = T.warp_depth(ys, M, (224, 224))
    kp = np.array(inst["keypoints"], float).reshape(17, 3)
    perm = flip_permutation() if flip else np.arange(17)
    checked = 0
    for k in range(17):
        src = perm[k]                      # crop slot k holds source keypoint perm[k]
        if kp[src, 2] == 0:
            continue
        u, v = s["kpts"][k]
        if not (1 <= u <= 222 and 1 <= v <= 222):
            continue
        ui, vi = int(round(u)), int(round(v))
        assert vx[vi, ui] and vy[vi, ui]
        tol = 1.5 / (224 / max(s["size"]))  # one crop pixel in source pixels
        assert abs(wx[vi, ui] - kp[src, 0]) <= tol + 1e-3
        assert abs(wy[vi, ui] - kp[src, 1]) <= tol + 1e-3
        checked += 1
    assert checked >= 5


def test_augmentation_rgb_alignment():
    """Bright dots drawn at GT keypoints in the source image land on the
    transformed keypoint locations in the augmented crop."""
    ds = AP10KRhinoDataset(DATA, "train", train=True, preload=False)
    inst = _first_rich_instance(ds)
    im = ds.images[inst["image_id"]]
    kp = np.array(inst["keypoints"], float).reshape(17, 3)
    canvas = np.zeros((im["height"], im["width"], 3), np.uint8)
    r = 6
    for x, y, v in kp:
        if v > 0:
            canvas[int(y) - r:int(y) + r + 1, int(x) - r:int(x) + r + 1] = 255
    ds._img_cache[inst["image_id"]] = canvas
    s = ds.build(inst, 0.9, 10.0, True)
    for k in range(17):
        u, v = s["kpts"][k]
        if s["vis"][k] > 0 and 2 <= u <= 221 and 2 <= v <= 221:
            assert s["img_uint8"][int(round(v)), int(round(u))].mean() > 100


def test_horizontal_flip_keypoint_mapping():
    ds = AP10KRhinoDataset(DATA, "train", train=False, preload=False)
    inst = _first_rich_instance(ds)
    a = ds.build(inst, 1.0, 0.0, False)
    b = ds.build(inst, 1.0, 0.0, True)
    perm = flip_permutation()
    assert perm[0] == 1 and perm[5] == 8 and perm[13] == 16 and perm[2] == 2
    for k in range(17):
        j = perm[k]
        assert b["vis"][k] == a["vis"][j]
        if a["vis"][j] > 0:
            assert np.allclose(b["kpts"][k], [223 - a["kpts"][j][0], a["kpts"][j][1]], atol=1e-6)
    assert np.array_equal(perm[perm], np.arange(17))          # flip is an involution
    # the crop is mirrored: source sampling coordinates agree up to OpenCV's
    # fixed-point interpolation step (INTER_BITS=5 -> 1/32 px), pixels nearly identical
    im = ds.images[inst["image_id"]]
    xs, ys = _coord_maps(im["height"], im["width"])
    for cmap in (xs, ys):
        wa, _ = T.warp_depth(cmap, a["M"], (224, 224))
        wb, _ = T.warp_depth(cmap, b["M"], (224, 224))
        assert np.abs(wb - wa[:, ::-1])[2:-2, 2:-2].max() <= 1 / 32 + 1e-4
    diff = np.abs(b["img_uint8"].astype(int) - a["img_uint8"][:, ::-1].astype(int))
    assert diff.mean() < 0.1


def test_depth_normalisation_robust():
    d = np.random.rand(224, 224).astype(np.float32)
    d[0, 0] = np.nan
    w, valid = T.warp_depth(d, np.array([[1.0, 0, 0], [0, 1.0, 0]]), (224, 224))
    assert not valid[0, 0]
    n = T.normalize_depth(w, valid)
    assert np.isfinite(n).all() and n.min() >= 0 and n.max() <= 1
    const = T.normalize_depth(np.ones((224, 224), np.float32), np.ones((224, 224), bool))
    assert np.allclose(const, 0.5)
