"""Camera-motion compensation and temporal motion features for WildBox tracks.

Geometry (per segment, from the dataset):
  X_cam = R X_w + t            (cameras.json extrinsic, world = first frame camera)
  P2    = [K R_cam<-rect | 0]  (calib) ; rectified -Y = animal 'up'
  => up_w = R^T R_cam<-rect (0,-1,0)   (constant within a segment, verified)
Ground frame: origin = first camera centre projected along up, e1 = first camera
forward axis projected on the ground plane, e2 = up x e1. Positions are expressed
in BODY LENGTHS (track's largest box dimension, constant per track), so all
kinematics are scale-free (the dataset is only defined up to a per-segment scale).
"""
import json
from pathlib import Path

import numpy as np

HZ = 10.0
NATIVE_STEP = 6           # native frames between annotated frames (verified for all 100 segments)
LENGTH_COL, HEIGHT_COL = 0, 1   # R_cam columns: 0 = body length, 1 = height (vertical), 2 = width
# NOTE: annotated head/tail direction flips by ~180 deg in ~9% of frame steps -> treat
# heading as an AXIS (period pi); use axial differences / doubled-angle targets.


def read_P2(path):
    for line in open(path):
        if line.startswith("P2:"):
            return np.array([float(v) for v in line.split()[1:]]).reshape(3, 4)
    raise ValueError(path)


class SegmentGeometry:
    def __init__(self, seg_dir):
        seg_dir = Path(seg_dir)
        cams = json.load(open(seg_dir / "cameras.json"))["cameras"]
        self.cam = {}
        ups = []
        for c in cams:
            K = np.array(c["intrinsic"], float); E = np.array(c["extrinsic"], float)
            R, t = E[:, :3], E[:, 3]
            d = {"K": K, "R": R, "t": t, "C": -R.T @ t, "name": c["image_name"]}
            cp = seg_dir / "calib" / c["image_name"].replace(".jpg", ".txt")
            if cp.exists():
                Rcr = np.linalg.inv(K) @ read_P2(cp)[:, :3]
                u = R.T @ (Rcr @ np.array([0.0, -1.0, 0.0]))
                d["up_w"] = u / np.linalg.norm(u)
                ups.append(d["up_w"])
            self.cam[c["image_name"]] = d
        up = np.mean(ups, 0); self.up = up / np.linalg.norm(up)
        self.up_dev_deg = float(np.degrees(np.arccos(np.clip(np.array(ups) @ self.up, -1, 1))).max())
        first = self.cam[sorted(self.cam)[0]]
        f = first["R"].T @ np.array([0, 0, 1.0])            # first camera optical axis in world
        e1 = f - (f @ self.up) * self.up; e1 /= np.linalg.norm(e1)
        self.basis = np.stack([e1, np.cross(self.up, e1), self.up])   # rows: e1, e2, up
        self.origin = first["C"]

    def ground(self, Xw):
        """world point(s) -> (x, y, h) in the ground frame (h along up)."""
        return (np.atleast_2d(Xw) - self.origin) @ self.basis.T

    @staticmethod
    def project(K, R, t, Xw):
        p = K @ (R @ Xw + t)
        return p[:2] / p[2]

    def rot_zoom_homography(self, n0, n1):
        """Image homography explained by camera ROTATION + INTRINSICS change only
        (no translation parallax): x1 ~ K1 R1 R0^T K0^-1 x0. This is what image
        registration / gimbal telemetry could provide at inference time."""
        a, b = self.cam[n0], self.cam[n1]
        return b["K"] @ b["R"] @ a["R"].T @ np.linalg.inv(a["K"])


def apply_h(H, p):
    q = H @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def track_states(track, geom):
    """Per annotated frame states of one track (ordered). Returns dict of arrays."""
    fr = track["frames"]
    n = len(fr)
    L = float(np.median([max(r["dimensions"]) for r in fr]))
    out = {k: np.full(n, np.nan) for k in ("t", "x", "y", "h", "yaw", "range", "elev", "cam_x", "cam_y", "cam_h",
                                            "fx", "u", "v", "box_diag", "tilt")}
    out["frame"] = np.array([r["frame"] for r in fr])
    out["t"] = (out["frame"] - out["frame"][0]) / NATIVE_STEP / HZ
    out["L_units"] = L
    for i, r in enumerate(fr):
        c = geom.cam.get(Path(r["file_path"]).name)
        if c is None or not r["valid3D"]:
            continue
        Xc = np.array(r["center_cam"]); Xw = c["R"].T @ (Xc - c["t"])
        g = geom.ground(Xw)[0] / L
        out["x"][i], out["y"][i], out["h"][i] = g
        Rw = c["R"].T @ np.array(r["R_cam"])               # object axes in world
        # body LENGTH axis = R_cam column 0 (verified from bbox3D_cam corner extents on
        # 3000/3000 annotations; JSON 'dimensions' are stored in reverse column order)
        la = Rw[:, LENGTH_COL]
        hv = la @ geom.basis[0], la @ geom.basis[1]
        out["yaw"][i] = np.arctan2(hv[1], hv[0])
        ha = Rw[:, HEIGHT_COL]                              # box height axis
        out["tilt"][i] = np.degrees(np.arccos(min(1.0, abs(ha @ geom.up))))
        cg = geom.ground(c["C"])[0] / L
        out["cam_x"][i], out["cam_y"][i], out["cam_h"][i] = cg
        d = c["C"] - Xw
        out["range"][i] = np.linalg.norm(d) / L
        out["elev"][i] = np.degrees(np.arcsin((d @ geom.up) / np.linalg.norm(d)))
        out["fx"][i] = c["K"][0, 0]
        p = geom.project(c["K"], c["R"], c["t"], Xw)
        out["u"][i], out["v"][i] = p
        b = r["bbox"]; out["box_diag"][i] = np.hypot(b[2], b[3])
    return out


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def axial_diff(a, b):
    """Difference between two axes (period pi), in [-pi/2, pi/2)."""
    return wrap(2 * (a - b)) / 2


def window_features(s, i0, i1, geom=None, track=None):
    """Kinematics between annotated frames i0 < i1 (window = t[i1]-t[i0] seconds).
    Ground-plane quantities are camera-motion compensated by construction."""
    T = s["t"][i1] - s["t"][i0]
    dx, dy = s["x"][i1] - s["x"][i0], s["y"][i1] - s["y"][i0]
    disp = np.hypot(dx, dy)
    seg = np.arange(i0, i1 + 1)
    path = np.nansum(np.hypot(np.diff(s["x"][seg]), np.diff(s["y"][seg])))
    ax = lambda a: np.angle(np.nanmean(np.exp(2j * a))) / 2      # robust axial mean (flip-invariant)
    yaw0 = ax(s["yaw"][i0:i0 + 3]) if i1 - i0 >= 4 else s["yaw"][i0]
    yaw1 = ax(s["yaw"][i1 - 2:i1 + 1]) if i1 - i0 >= 4 else s["yaw"][i1]
    mv = np.arctan2(dy, dx)
    yaw_mid = s["yaw"][(i0 + i1) // 2]
    to_cam = np.arctan2(s["cam_y"][i0] - s["y"][i0], s["cam_x"][i0] - s["x"][i0])
    return {
        "window_s": T, "speed_BL_s": disp / T, "straightness": disp / path if path > 0 else np.nan,
        "yaw_rate_deg_s": np.degrees(abs(axial_diff(yaw1, yaw0))) / T,  # axial (flip-invariant)
        "move_vs_body_deg": np.degrees(abs(axial_diff(mv, yaw_mid))),    # 0 = along body axis, 90 = sideways
        "move_vs_drone_deg": np.degrees(abs(wrap(mv - to_cam))),           # 0 = toward drone, 180 = away
        "range_rate_pct_s": 100 * (s["range"][i1] - s["range"][i0]) / s["range"][i0] / T,
        "dh_BL": s["h"][i1] - s["h"][i0],
        "elev_deg": np.nanmean(s["elev"][i0:i1 + 1]), "range_BL": np.nanmean(s["range"][i0:i1 + 1]),
        "cam_speed_BL_s": np.hypot(s["cam_x"][i1] - s["cam_x"][i0], s["cam_y"][i1] - s["cam_y"][i0]) / T,
        "cam_dh_BL_s": (s["cam_h"][i1] - s["cam_h"][i0]) / T,
        "zoom_rate_pct_s": 100 * (s["fx"][i1] / s["fx"][i0] - 1) / T,
    }


def image_motion_estimates(s, track, geom, i0, i1):
    """Animal image motion over [i0, i1] (px, normalised by box diagonal) under
    three compensation levels: none / rotation+zoom homography / full 3D."""
    r0, r1 = track["frames"][i0], track["frames"][i1]
    n0, n1 = Path(r0["file_path"]).name, Path(r1["file_path"]).name
    p0 = np.array([s["u"][i0], s["v"][i0]]); p1 = np.array([s["u"][i1], s["v"][i1]])
    c0, c1 = geom.cam[n0], geom.cam[n1]
    Xw0 = c0["R"].T @ (np.array(r0["center_cam"]) - c0["t"])
    p_full = geom.project(c1["K"], c1["R"], c1["t"], Xw0)       # static-world prediction, full 3D
    p_h = apply_h(geom.rot_zoom_homography(n0, n1), p0)          # rotation+zoom only
    d = np.nanmean([s["box_diag"][i0], s["box_diag"][i1]])
    return {"raw": np.linalg.norm(p1 - p0) / d, "homog": np.linalg.norm(p1 - p_h) / d, "full3d": np.linalg.norm(p1 - p_full) / d,
            "cam_full_px": np.linalg.norm(p_full - p0), "homog_vs_full_px": np.linalg.norm(p_h - p_full)}


def noise_sigma(x):
    """Per-frame position noise estimate from 2nd differences (smooth-motion assumption):
    sigma ~ std(d2x)/sqrt(6) - an upper bound when there is real acceleration."""
    d2 = np.diff(x[np.isfinite(x)], 2)
    if len(d2) < 5:
        return np.nan
    mad = np.median(np.abs(d2 - np.median(d2))) * 1.4826
    return float(mad / np.sqrt(6))
