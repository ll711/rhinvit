"""Synthetic checks of camera-motion compensation and the session protocols."""
import numpy as np

from src.data.wildbox_motion import SegmentGeometry, apply_h, wrap
from src.data.wildbox_protocols import build_protocols, check_disjoint


def _rot(axis, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return {"y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]])}[axis]


def test_static_point_has_zero_full3d_residual_under_camera_motion():
    K0 = np.array([[2000.0, 0, 960], [0, 2000, 540], [0, 0, 1]]); K1 = K0.copy(); K1[:2, :2] *= 1.3   # zoom
    R0, t0 = np.eye(3), np.zeros(3)
    R1 = _rot("y", 4) @ _rot("x", 2); t1 = np.array([0.05, -0.02, 0.03])
    Xw = np.array([0.1, 0.2, 1.0])
    p_obs = SegmentGeometry.project(K1, R1, t1, Xw)          # animal did not move
    p_pred = SegmentGeometry.project(K1, R1, t1, Xw)
    assert np.allclose(p_obs, p_pred)
    p0 = SegmentGeometry.project(K0, R0, t0, Xw)
    assert np.linalg.norm(p_obs - p0) > 50                    # raw image motion is large


def test_rotation_zoom_homography_exact_without_translation():
    K0 = np.array([[2000.0, 0, 960], [0, 2000, 540], [0, 0, 1]]); K1 = K0.copy(); K1[:2, :2] *= 1.2
    R0 = _rot("x", 10); R1 = _rot("y", 5) @ R0
    Xw = np.array([0.3, -0.1, 2.0])
    p0 = SegmentGeometry.project(K0, R0, np.zeros(3), Xw); p1 = SegmentGeometry.project(K1, R1, np.zeros(3), Xw)
    H = K1 @ R1 @ R0.T @ np.linalg.inv(K0)
    assert np.allclose(apply_h(H, p0), p1, atol=1e-6)


def test_wrap():
    assert np.isclose(wrap(np.radians(350)), np.radians(-10))


def test_protocols_disjoint():
    vids = {"DJI_20250218175311_0031_D": "val", "DJI_20250218175916_0033_D": "train", "DJI_20250225165243_0018_D": "val",
            "DJI_20250217155025_0002_D": "train", "DJI_20250218113812_0013_D": "train", "DJI_20250218123544_0017_D": "train",
            "DJI_20250224155903_0001_D": "train", "DJI_20250225095936_0004_D": "train", "DJI_20250225100239_0005_D": "val",
            "DJI_20250228114837_0003_D": "train", "DJI_20250303174548_0001_D": "train", "DJI_20250304161638_0001_D": "train",
            "DJI_20250305152334_0023_D": "train", "DJI_20250312171212_0026_D": "train"}
    P = build_protocols(vids)
    assert check_disjoint(P)
    assert "DJI_20250218175916_0033_D" in P["P1_purged"][0]["removed_from_train"]
    assert "DJI_20250225095936_0004_D" in P["P1_purged"][0]["removed_from_train"]
