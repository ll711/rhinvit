"""Diagnostics: (1) which R_cam column is the body length axis (from bbox3D corners),
(2) heading flip statistics, (3) ground-plane homography vs rotation-only compensation,
(4) motion-direction-vs-drone by session."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
from collections import Counter

import numpy as np
import pandas as pd

from src.data.wildbox_motion import SegmentGeometry, apply_h

ROOT = Path(__file__).resolve().parents[2]
WB = ROOT / "datasets/wildbox"
OUT = ROOT / "outputs/v2/motion"


def main():
    d = json.load(open(WB / "WildBox_val.json"))
    anns = [a for a in d["annotations"] if a["category_id"] == 1004][:3000]
    col_of_dim, col_longest, dimorder = Counter(), Counter(), Counter()
    for a in anns:
        c = np.array(a["center_cam"]); R = np.array(a["R_cam"]); V = np.array(a["bbox3D_cam"])
        ext = [np.ptp((V - c) @ R[:, j]) for j in range(3)]
        dims = np.array(a["dimensions"])
        col_longest[int(np.argmax(ext))] += 1
        # which dims entry matches each column extent
        dimorder[tuple(int(np.argmin(np.abs(dims - e))) for e in ext)] += 1
    rep = {"R_col_with_longest_corner_extent": dict(col_longest), "dims_index_matching_cols(0,1,2)": {str(k): v for k, v in dimorder.items()}}
    # heading flips using the correct axis
    idx = json.load(open(ROOT / "outputs/v2/wildbox_rhino_track_index.json"))
    tracks = idx["train"] + idx["val"]
    geoms = {}
    jumps, n = [], 0
    for t in tracks:
        k = (t["group"], t["video"], t["segment"])
        g = geoms.setdefault(k, SegmentGeometry(WB / k[0] / k[1] / k[2]))
        col = max(col_longest, key=col_longest.get)
        yaw = []
        for r in t["frames"]:
            c = g.cam[Path(r["file_path"]).name]
            ax = c["R"].T @ np.array(r["R_cam"])[:, col]
            yaw.append(np.arctan2(ax @ g.basis[1], ax @ g.basis[0]))
        dy = np.degrees(np.abs((np.diff(yaw) + np.pi) % (2 * np.pi) - np.pi))
        jumps += list(dy); n += len(dy)
    jumps = np.array(jumps)
    rep["yaw_step_deg_with_col"] = {"col": int(col), "n_steps": int(n), "q50_q90_q99": np.percentile(jumps, [50, 90, 99]).round(2).tolist(),
                                    "n_gt_90": int((jumps > 90).sum()), "n_gt_150": int((jumps > 150).sum()), "n_30_150": int(((jumps > 30) & (jumps <= 150)).sum())}
    # plane-induced homography vs rotation+zoom homography, on 16-frame clip endpoints
    rows = []
    for t in tracks:
        k = (t["group"], t["video"], t["segment"]); g = geoms[k]
        for a, b in t["runs"]:
            for i0 in range(a, b - 15, 15):
                r0, r1 = t["frames"][i0], t["frames"][i0 + 15]
                n0, n1 = Path(r0["file_path"]).name, Path(r1["file_path"]).name
                c0, c1 = g.cam[n0], g.cam[n1]
                Xw = c0["R"].T @ (np.array(r0["center_cam"]) - c0["t"])
                Hgt = np.array(r0["dimensions"])[1]
                Xb = Xw - 0.5 * Hgt * g.up                          # ground contact point
                for name, X in (("centroid", Xw), ("ground_contact", Xb)):
                    p0 = g.project(c0["K"], c0["R"], c0["t"], X); p_full = g.project(c1["K"], c1["R"], c1["t"], X)
                    Hr = g.rot_zoom_homography(n0, n1)
                    # plane through the contact point, normal = up
                    Rrel = c1["R"] @ c0["R"].T; trel = c1["t"] - Rrel @ c0["t"]
                    nc0 = c0["R"] @ g.up; dist = -(nc0 @ (c0["R"] @ Xb + c0["t"]))
                    Hp = c1["K"] @ (Rrel - np.outer(trel, nc0) / dist) @ np.linalg.inv(c0["K"])
                    cam_px = np.linalg.norm(p_full - p0)
                    rows.append({"key": t["key"], "pt": name, "cam_px": cam_px,
                                 "rot_resid_px": np.linalg.norm(apply_h(Hr, p0) - p_full),
                                 "plane_resid_px": np.linalg.norm(apply_h(Hp, p0) - p_full),
                                 "cam_trans_BL": np.linalg.norm(c1["C"] - c0["C"]) / max(r0["dimensions"])})
    D = pd.DataFrame(rows); D.to_csv(OUT / "homography_diagnostics.csv", index=False)
    D["tr_bin"] = pd.qcut(D.cam_trans_BL, 3, labels=["low", "mid", "high"])
    s = D.groupby(["pt", "tr_bin"], observed=True)[["cam_px", "rot_resid_px", "plane_resid_px"]].apply(lambda g: pd.Series({
        "n": len(g), "cam_px_med": g.cam_px.median(),
        "rot_resid_frac_med": (g.rot_resid_px / g.cam_px.clip(lower=1e-6)).median(),
        "plane_resid_frac_med": (g.plane_resid_px / g.cam_px.clip(lower=1e-6)).median(),
        "plane_resid_px_med": g.plane_resid_px.median(), "rot_resid_px_med": g.rot_resid_px.median()})).round(3)
    rep["homography_by_camera_translation_tercile"] = s.reset_index().to_dict("records")
    C = pd.read_csv(OUT / "clip_features.csv"); g16 = C[(C.cfg == "L16_s1") & (C.speed_BL_s >= 0.20)]   # "moving" threshold
    rep["move_vs_drone_moving_L16_by_session"] = g16.groupby("session").move_vs_drone_deg.agg(["count", "median"]).round(1).reset_index().to_dict("records")
    rep["move_vs_drone_frac_away_gt120"] = float((g16.move_vs_drone_deg > 120).mean())
    rep["move_vs_drone_frac_toward_lt60"] = float((g16.move_vs_drone_deg < 60).mean())
    json.dump(rep, open(OUT / "geometry_diagnostics.json", "w"), indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
