"""RhinoViT V2 - camera-motion compensation & temporal motion-feature feasibility on
WildBox rhino tracks. No model is trained. Outputs -> outputs/v2/motion/."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data.wildbox import TrackClipSampler
from src.data.wildbox_motion import (HZ, SegmentGeometry, image_motion_estimates, noise_sigma, track_states,
                                     window_features, wrap)
from src.data.wildbox_protocols import build_protocols, check_disjoint

ROOT = Path(__file__).resolve().parents[2]
WB = ROOT / "datasets/wildbox"
OUT = ROOT / "outputs/v2/motion"; FIG = ROOT / "outputs/v2/figures"
CLIP_CFGS = [(8, 1), (8, 2), (16, 1), (32, 1)]          # (length, step in annotated frames)
WINDOWS_S = [1.0, 1.5, 3.0]
TAU_STATIC, TAU_MOVING = 0.05, 0.20                     # BL/s (checked against the noise floor below)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
C3 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def state(v, tau_s, tau_m):
    return "stationary" if v < tau_s else ("moving" if v >= tau_m else "slow")


def main():
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    idx = json.load(open(ROOT / "outputs/v2/wildbox_rhino_track_index.json"))
    tracks = idx["train"] + idx["val"]
    official = {t["video"]: t["split"] for t in tracks}
    P = build_protocols(official); check_disjoint(P)
    sess, days = P["sessions"], P["days"]
    (ROOT / "outputs/v2/protocols").mkdir(parents=True, exist_ok=True)
    json.dump(P, open(ROOT / "outputs/v2/protocols/wildbox_protocols.json", "w"), indent=1)
    # ---------------- per-track states
    geoms, states = {}, []
    for t in tracks:
        k = (t["group"], t["video"], t["segment"])
        if k not in geoms:
            geoms[k] = SegmentGeometry(WB / t["group"] / t["video"] / t["segment"])
        states.append(track_states(t, geoms[k]))
    rep = {"protocol_disjointness_checked": True}
    rep["geometry"] = {"max_up_dev_deg_within_segment": max(g.up_dev_deg for g in geoms.values()),
                       "dims_constant_per_track": int(sum(len({tuple(np.round(r["dimensions"], 9)) for r in t["frames"]}) == 1 for t in tracks)),
                       "n_tracks": len(tracks)}
    tilt = np.concatenate([s["tilt"] for s in states]); rep["geometry"]["box_tilt_deg_quantiles"] = np.nanpercentile(tilt, [50, 90, 99, 100]).round(3).tolist()
    elev = np.concatenate([s["elev"] for s in states]); rng = np.concatenate([s["range"] for s in states])
    camh = np.concatenate([s["cam_h"] - s["h"] for s in states])
    rep["viewing_geometry"] = {"elevation_deg_q": np.nanpercentile(elev, [5, 25, 50, 75, 95]).round(1).tolist(),
                               "range_BL_q": np.nanpercentile(rng, [5, 25, 50, 75, 95]).round(1).tolist(),
                               "camera_height_above_animal_BL_q": np.nanpercentile(camh, [5, 25, 50, 75, 95]).round(1).tolist()}
    yaw_jumps = sum(int((np.abs(wrap(np.diff(s["yaw"][np.isfinite(s["yaw"])]))) > np.pi / 2).sum()) for s in states)
    rep["geometry"]["frame_to_frame_yaw_jumps_gt90deg"] = yaw_jumps
    # ---------------- noise floor
    nz = [{"key": t["key"], "sig_x": noise_sigma(s["x"]), "sig_y": noise_sigma(s["y"]),
           "sig_yaw_deg": noise_sigma(np.degrees(np.unwrap(s["yaw"][np.isfinite(s["yaw"])]))),
           "sig_range_pct": noise_sigma(100 * s["range"] / np.nanmedian(s["range"]))} for t, s in zip(tracks, states)]
    NZ = pd.DataFrame(nz); NZ.to_csv(OUT / "noise_per_track.csv", index=False)
    sig = float(np.nanmedian(np.hypot(NZ.sig_x, NZ.sig_y)) / np.sqrt(2))   # per-axis
    sig_yaw = float(np.nanmedian(NZ.sig_yaw_deg))
    rep["noise"] = {"pos_sigma_BL_per_axis_median": sig, "pos_sigma_BL_p90": float(np.nanpercentile(np.hypot(NZ.sig_x, NZ.sig_y) / np.sqrt(2), 90)),
                    "yaw_sigma_deg_median": sig_yaw, "range_sigma_pct_median": float(np.nanmedian(NZ.sig_range_pct)),
                    "speed_noise_BL_s_by_window": {str(w): sig * np.sqrt(2) * np.sqrt(2) / w for w in [0.1, 0.7, 1.0, 1.4, 1.5, 3.0, 3.1]},
                    "yaw_rate_noise_deg_s_by_window": {str(w): sig_yaw / np.sqrt(3) * np.sqrt(2) / w for w in [0.7, 1.0, 1.5, 3.1]},
                    "note": "endpoint-difference noise: speed sigma = sqrt(2)*sigma_2D/W, sigma_2D = sqrt(2)*sigma_axis; yaw uses 3-frame medians"}
    # ---------------- sliding windows (stride 0.5 s) for >=1 s windows
    W = []
    for t, s in zip(tracks, states):
        for a, b in t["runs"]:
            for w in WINDOWS_S:
                n = int(round(w * HZ))
                for i0 in range(a, b - n, 5):
                    f = window_features(s, i0, i0 + n)
                    f.update({"key": t["key"], "video": t["video"], "split": t["split"], "session": sess[t["video"]], "t0": s["t"][i0]})
                    W.append(f)
    W = pd.DataFrame(W); W.to_csv(OUT / "window_features.csv", index=False)
    # yaw sign semantics: direction of motion vs body length axis, for clearly moving windows
    mv = W[(W.window_s.round(1) == 3.0) & (W.speed_BL_s > 0.2)].move_vs_body_deg
    rep["heading_semantics"] = {"n_moving_3s_windows": int(len(mv)), "frac_move_within_45deg_of_axis": float((mv < 45).mean()),
                                "frac_move_within_45deg_of_reverse_axis": float((mv > 135).mean()),
                                "frac_sideways_45_135": float(((mv >= 45) & (mv <= 135)).mean())}
    # ---------------- clip-level features + compensation comparison
    C = []
    for L, st in CLIP_CFGS:
        smp = TrackClipSampler(tracks, L, st)
        for ti, ids in smp.clips:
            t, s = tracks[ti], states[ti]
            g = geoms[(t["group"], t["video"], t["segment"])]
            i0, i1 = ids[0], ids[-1]
            f = window_features(s, i0, i1)
            im = image_motion_estimates(s, t, g, i0, i1)
            f.update({f"img_{k}": v for k, v in im.items()})
            f.update({"cfg": f"L{L}_s{st}", "L": L, "step": st, "span_s": (L - 1) * st / HZ, "key": t["key"],
                      "video": t["video"], "split": t["split"], "session": sess[t["video"]], "day": days[t["video"]]})
            C.append(f)
    C = pd.DataFrame(C); C.to_csv(OUT / "clip_features.csv", index=False)
    comp = []
    for cfg, g in C.groupby("cfg"):
        row = {"cfg": cfg, "span_s": g.span_s.iloc[0], "n_clips": len(g)}
        for k in ("raw", "homog", "full3d"):
            row[f"spearman_{k}_vs_ground_speed"] = float(spearmanr(g[f"img_{k}"], g.speed_BL_s, nan_policy="omit")[0])
        row["homog_residual_over_cam_motion_median"] = float(np.nanmedian(g.img_homog_vs_full_px / g.img_cam_full_px.clip(lower=1e-6)))
        row["homog_residual_px_median"] = float(g.img_homog_vs_full_px.median())
        row["cam_motion_px_median"] = float(g.img_cam_full_px.median())
        comp.append(row)
    CP = pd.DataFrame(comp); CP.to_csv(OUT / "compensation_comparison.csv", index=False)
    rep["compensation"] = CP.round(4).to_dict("records")
    # ---------------- supervision feasibility: motion-state labels per clip config and protocol
    labels = []
    for cfg, g in C.groupby("cfg"):
        span = g.span_s.iloc[0]
        noise_v = sig * 2 / span
        ts = max(TAU_STATIC, 3 * noise_v)
        g = g.assign(state=[state(v, ts, TAU_MOVING) for v in g.speed_BL_s],
                     ambiguous=[(abs(v - ts) < 0.2 * ts) or (abs(v - TAU_MOVING) < 0.2 * TAU_MOVING) for v in g.speed_BL_s])
        C.loc[g.index, "state"] = g.state
        labels.append({"cfg": cfg, "span_s": span, "speed_noise_BL_s": noise_v, "tau_static_used": ts,
                       **{f"n_{k}": int(v) for k, v in g.state.value_counts().items()}, "frac_ambiguous": float(g.ambiguous.mean()),
                       "tracks_with_any_moving": int(g[g.state == "moving"].key.nunique()),
                       "sessions_with_moving": int(g[g.state == "moving"].session.nunique()),
                       "sessions_with_stationary": int(g[g.state == "stationary"].session.nunique())})
    LB = pd.DataFrame(labels); LB.to_csv(OUT / "motion_state_label_feasibility.csv", index=False)
    C.to_csv(OUT / "clip_features.csv", index=False)          # re-save with motion-state labels
    rep["motion_state_labels"] = LB.round(4).to_dict("records")
    # per protocol/fold distribution for the 16x1 config
    g16 = C[C.cfg == "L16_s1"]
    pr = []
    for pname in ("P0_official", "P1_purged", "P2_session_cv", "P3_day_cv"):
        for fi, f in enumerate(P[pname]):
            for part in ("train", "val"):
                gg = g16[g16.video.isin(f[part])]
                vc = gg.state.value_counts()
                pr.append({"protocol": pname, "fold": fi, "part": part, "videos": len(f[part]), "tracks": gg.key.nunique(),
                           "clips16": len(gg), "stationary": int(vc.get("stationary", 0)), "slow": int(vc.get("slow", 0)),
                           "moving": int(vc.get("moving", 0)), "sessions": len({sess[v] for v in f[part]}),
                           "val_label": f.get("val_day", f.get("val_sessions", ""))})
    PR = pd.DataFrame(pr); PR.to_csv(OUT / "protocol_label_distribution_L16.csv", index=False)
    # other candidate targets: distributions (16x1 clips, 1.5 s)
    rep["other_targets_L16"] = {
        "yaw_rate_deg_s_q": g16.yaw_rate_deg_s.quantile([.25, .5, .75, .9]).round(2).tolist(),
        "range_rate_pct_s_q": g16.range_rate_pct_s.quantile([.05, .25, .5, .75, .95]).round(3).tolist(),
        "zoom_rate_pct_s_q": g16.zoom_rate_pct_s.quantile([.05, .5, .95]).round(3).tolist(),
        "frac_clips_with_zoom_gt_1pct_s": float((g16.zoom_rate_pct_s.abs() > 1).mean()),
        "cam_speed_BL_s_q": g16.cam_speed_BL_s.quantile([.25, .5, .75, .95]).round(3).tolist(),
        "move_vs_drone_deg_for_moving_clips_q": g16[g16.state == "moving"].move_vs_drone_deg.quantile([.25, .5, .75]).round(1).tolist()}
    per_sess = g16.groupby("session").agg(tracks=("key", "nunique"), clips=("key", "size"), speed_med=("speed_BL_s", "median"),
                                          frac_moving=("state", lambda x: (x == "moving").mean()), elev_med=("elev_deg", "median"),
                                          range_med=("range_BL", "median")).round(3)
    per_sess.to_csv(OUT / "per_session_summary_L16.csv")
    # herd context: nearest-neighbour distance (BL) per annotated frame
    nn = []
    for k, g in geoms.items():
        ts = [(t, s) for t, s in zip(tracks, states) if (t["group"], t["video"], t["segment"]) == k]
        if len(ts) < 2:
            continue
        frames = sorted(set(np.concatenate([s["frame"] for _, s in ts])))
        pos = {}
        for t, s in ts:
            for f, x, y in zip(s["frame"], s["x"] * s["L_units"], s["y"] * s["L_units"]):
                pos.setdefault(f, []).append((x, y, s["L_units"]))
        for f in frames[::10]:
            p = np.array(pos[f])
            if len(p) < 2:
                continue
            Lm = np.median(p[:, 2]); d = np.linalg.norm(p[:, None, :2] - p[None, :, :2], axis=-1) / Lm
            np.fill_diagonal(d, np.inf); nn += list(d.min(1))
    rep["herd_nn_distance_BL_q"] = np.percentile(nn, [10, 25, 50, 75, 90]).round(2).tolist() if nn else []
    json.dump(rep, open(OUT / "motion_feasibility_summary.json", "w"), indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float)[:9000])
    print(PR.to_string()); print(per_sess.to_string())
    # ---------------- figures
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    ws = np.array([0.1, 0.5, 0.7, 1.0, 1.4, 1.5, 2.0, 3.1])
    axs[0].plot(ws, sig * 2 / ws, color=C3[0], lw=2, label="speed noise σ (BL/s)")
    axs[0].axhline(TAU_STATIC, color=C3[1], ls="--", lw=1, label="τ_static 0.05"); axs[0].axhline(TAU_MOVING, color=C3[2], ls="--", lw=1, label="τ_moving 0.20")
    axs[0].axvline(1.0, color="#52514e", lw=1); axs[0].set_yscale("log"); axs[0].set_xlabel("window (s)"); axs[0].set_title("Noise floor of ground speed"); axs[0].legend(frameon=False, fontsize=7)
    for j, (cfg, g) in enumerate(C.groupby("cfg")):
        axs[1].hist(g.speed_BL_s.clip(0, 1), bins=40, histtype="step", lw=2, density=True, color=C3[j], label=f"{cfg} ({g.span_s.iloc[0]:.1f} s)")
    axs[1].set_title("Clip ground speed (camera-compensated)"); axs[1].set_xlabel("BL/s"); axs[1].legend(frameon=False, fontsize=7)
    g = C[C.cfg == "L16_s1"]
    for j, k in enumerate(("raw", "homog", "full3d")):
        axs[2].scatter(g.speed_BL_s, g[f"img_{k}"], s=3, alpha=0.35, color=C3[j], label=f"{k} (ρ={spearmanr(g[f'img_{k}'], g.speed_BL_s)[0]:.2f})")
    axs[2].set_xlim(0, 0.8); axs[2].set_ylim(0, 3); axs[2].set_xlabel("ground speed (BL/s)"); axs[2].set_ylabel("image motion / box diag (1.5 s)")
    axs[2].set_title("Image-space motion vs compensation level (L16)"); axs[2].legend(frameon=False, fontsize=7, markerscale=3)
    fig.tight_layout(); fig.savefig(FIG / "motion_noise_compensation.png", dpi=150); plt.close(fig)
    # per-protocol label distribution
    fig, ax = plt.subplots(figsize=(12, 3.6))
    sub = PR[PR.part == "val"].reset_index(drop=True)
    xs = np.arange(len(sub)); bottom = np.zeros(len(sub))
    for j, c in enumerate(("stationary", "slow", "moving")):
        ax.bar(xs, sub[c], bottom=bottom, color=C3[j], label=c, width=0.8); bottom += sub[c]
    ax.set_xticks(xs); ax.set_xticklabels([f"{p.split('_')[0]}-f{f}" for p, f in zip(sub.protocol, sub.fold)], rotation=60, fontsize=7)
    ax.set_title("Validation-side 16-frame clip counts by motion state, per protocol / fold"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "protocol_label_distribution.png", dpi=150); plt.close(fig)
    # example ground-plane trajectories with heading
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
    order = np.argsort([-np.nanmax(s["x"]) + np.nanmin(s["x"]) for s in states])
    pick = [order[0], order[len(order) // 4], order[len(order) // 2], order[-1]]
    for ax, i in zip(axs, pick):
        s = states[i]; t = tracks[i]
        ax.plot(s["x"], s["y"], color=C3[0], lw=1.5, label="rhino centroid")
        ax.quiver(s["x"][::20], s["y"][::20], np.cos(s["yaw"][::20]), np.sin(s["yaw"][::20]), color=C3[1], scale=12, width=0.006, label="body axis")
        ax.plot(s["cam_x"], s["cam_y"], color="#52514e", lw=1, ls="--", label="drone (ground proj.)")
        ax.set_aspect("equal", "datalim"); ax.set_title(f"{t['key']}  ({t['split']})", fontsize=7); ax.set_xlabel("BL"); ax.legend(fontsize=6, frameon=False)
    fig.suptitle("Ground-plane trajectories in body lengths (camera motion removed)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "ground_trajectories.png", dpi=150); plt.close(fig)
    print("figs ok")


if __name__ == "__main__":
    main()
