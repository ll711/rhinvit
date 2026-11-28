"""WildBox rhino: multi-scale motion analysis (annotation jitter vs real motion,
camera vs animal), storage accounting and visualisations."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import os
from collections import Counter, defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.wildbox import ANNOTATED_HZ, TrackClipSampler, clip_context_box
from src.utils.vis import montage, save_rgb

ROOT = Path(__file__).resolve().parents[2]
WB = ROOT / "datasets/wildbox"
OUT = ROOT / "outputs/v2/wildbox"
FIG = ROOT / "outputs/v2/figures"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def cams_for(t):
    p = WB / t["group"] / t["video"] / t["segment"] / "cameras.json"
    return {c["image_name"]: c for c in json.load(open(p))["cameras"]}


def world(rec, cam):
    E = np.array(cam["extrinsic"]); X = np.array(rec["center_cam"])
    return E[:, :3].T @ (X - E[:, 3])


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    idx = json.load(open(ROOT / "outputs/v2/wildbox_rhino_track_index.json"))
    tracks = idx["train"] + idx["val"]
    cam_cache = {}
    rows, cam_rows = [], []
    for t in tracks:
        key = (t["group"], t["video"], t["segment"])
        if key not in cam_cache:
            cam_cache[key] = cams_for(t)
        cams = cam_cache[key]
        for a, b in t["runs"]:
            recs = [r for r in t["frames"][a:b]]
            W = []
            for r in recs:
                c = cams.get(Path(r["file_path"]).name)
                W.append(world(r, c) if (c and r["valid3D"]) else np.full(3, np.nan))
            W = np.array(W)
            L = np.nanmedian([max(r["dimensions"]) for r in recs if r["dimensions"]])
            for w in (1, 10, 50):
                if len(W) > w:
                    d = np.linalg.norm(W[w:] - W[:-w], axis=1) / L / (w / ANNOTATED_HZ)
                    for v in d[np.isfinite(d)][:: max(1, w // 2)]:
                        rows.append({"split": t["split"], "key": t["key"], "window_s": w / ANNOTATED_HZ, "speed_BL_s": v})
    S = pd.DataFrame(rows)
    q = S.groupby("window_s").speed_BL_s.quantile([.1, .25, .5, .75, .9, .99]).unstack().round(3)
    q.to_csv(OUT / "animal_speed_by_window.csv")
    # camera centre speed per segment (gauge check: units are per-segment normalised, median depth ~1)
    for (g, v, s), cams in cam_cache.items():
        names = sorted(cams)
        C = np.array([-np.array(cams[n]["extrinsic"])[:, :3].T @ np.array(cams[n]["extrinsic"])[:, 3] for n in names])
        st = np.linalg.norm(np.diff(C, axis=0), axis=1) * ANNOTATED_HZ
        net = np.linalg.norm(C[-1] - C[0])
        cam_rows.append({"video": v, "segment": s, "cam_speed_units_s_median": float(np.median(st)), "cam_net_disp_units": float(net),
                         "cam_path_units": float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum()), "n": len(C)})
    CR = pd.DataFrame(cam_rows); CR.to_csv(OUT / "camera_translation.csv", index=False)
    summ = {"animal_speed_BL_per_s_quantiles_by_window_s": {str(k): v for k, v in q.to_dict("index").items()},
            "share_of_1s_windows_below_0.05_BL_s": float((S[S.window_s == 1.0].speed_BL_s < 0.05).mean()),
            "share_of_5s_windows_below_0.05_BL_s": float((S[S.window_s == 5.0].speed_BL_s < 0.05).mean()),
            "camera_speed_units_s_median": float(CR.cam_speed_units_s_median.median()),
            "camera_net_disp_units_median": float(CR.cam_net_disp_units.median()),
            "segments_camera_net_disp_lt_0.05": int((CR.cam_net_disp_units < 0.05).sum()), "n_segments": len(CR)}
    # ---- storage
    st = defaultdict(int); zips = 0
    for g in ("rhin1", "rhin2"):
        for root, _, files in os.walk(WB / g):
            for f in files:
                n = os.path.getsize(os.path.join(root, f))
                ext = Path(f).suffix.lower()
                if ext == ".zip":
                    zips += n
                else:
                    st[ext or Path(f).name] += n
    st["json_top_level(all species)"] = sum((WB / f).stat().st_size for f in ("WildBox_train.json", "WildBox_val.json"))
    summ["storage_bytes"] = {"zips_original": zips, **st, "extracted_total": sum(v for k, v in st.items() if not k.startswith("json_top"))}
    # image resolution check (sample)
    shapes = Counter()
    for t in tracks[::25]:
        im = cv2.imread(str(WB / t["frames"][0]["file_path"]))
        shapes[str(im.shape)] += 1
    summ["sampled_image_shapes"] = dict(shapes)
    json.dump(summ, open(OUT / "motion_storage_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))

    # ---- figures
    T = pd.read_csv(OUT / "tracks_audit.csv"); SG = pd.read_csv(OUT / "segments_audit.csv")
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.2))
    axs[0].hist([T[T.split == "train"].n_frames, T[T.split == "val"].n_frames], bins=20, color=[BLUE, ORANGE], label=["train", "val"]); axs[0].set_title("Track length (annotated frames @10 Hz)"); axs[0].legend(frameon=False)
    axs[1].hist([np.sqrt(T[T.split == s].bbox_w_med * T[T.split == s].bbox_h_med) for s in ("train", "val")], bins=20, color=[BLUE, ORANGE]); axs[1].set_title("Median box size sqrt(w·h) [px @1920×1080]")
    for w, c in ((0.1, "#9aa0a6"), (1.0, BLUE), (5.0, ORANGE)):
        v = S[S.window_s == w].speed_BL_s.clip(0, 2)
        axs[2].hist(v, bins=40, histtype="step", lw=2, color=c, density=True, label=f"{w:g} s window")
    axs[2].set_title("Rhino speed (body lengths / s)"); axs[2].legend(frameon=False)
    axs[3].scatter(T.cam_induced_px_per_s_med, T.animal_induced_px_per_s_med, s=10, c=[BLUE if s == "train" else ORANGE for s in T.split])
    m = np.nanmax([T.cam_induced_px_per_s_med.max(), T.animal_induced_px_per_s_med.max()]); axs[3].plot([0, m], [0, m], color="#52514e", lw=1)
    axs[3].set_xlabel("camera-induced px/s"); axs[3].set_ylabel("animal-induced px/s"); axs[3].set_title("Per-track image motion decomposition")
    fig.tight_layout(); fig.savefig(FIG / "wildbox_stats.png", dpi=150); plt.close(fig)
    # timelines per video
    V = sorted({(t["split"], t["video"]) for t in tracks})
    fig, axs = plt.subplots(len(V), 1, figsize=(12, 0.55 * len(V) + 1), sharex=False)
    for ax, (sp, v) in zip(axs, V):
        tv = [t for t in tracks if t["video"] == v]
        for i, t in enumerate(sorted(tv, key=lambda t: (int(t["segment"][3:]), t["track_id"]))):
            for a, b in t["runs"]:
                f0, f1 = t["frames"][a]["frame"], t["frames"][b - 1]["frame"]
                ax.plot([f0, f1], [i, i], lw=2, color=BLUE if sp == "train" else ORANGE)
        ax.set_yticks([]); ax.set_ylabel(f"{sp}\n{v[4:12]}_{v[-6:-2]}", rotation=0, ha="right", va="center", fontsize=7)
        ax.grid(False)
    axs[-1].set_xlabel("native frame number (gaps between segments are unannotated)")
    fig.suptitle("WildBox rhino tracks per video (one line per track; blue=train, orange=val)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "wildbox_track_timelines.png", dpi=130); plt.close(fig)
    # clip strips with a fixed context window per clip
    smp = TrackClipSampler(tracks, length=16, step=1)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(smp), 8, replace=False)
    strips = []
    for i in pick:
        c = smp[int(i)]
        box = clip_context_box(c["bboxes"], context=2.0)
        x, y, s, _ = box
        M = np.array([[256 / s, 0, -x * 256 / s], [0, 256 / s, -y * 256 / s]])
        tiles = []
        for j in range(0, 16, 2):
            im = cv2.cvtColor(cv2.imread(str(WB / c["file_paths"][j])), cv2.COLOR_BGR2RGB)
            b = c["bboxes"][j]
            cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[0] + b[2]), int(b[1] + b[3])), (255, 80, 0), 4)
            tiles.append(cv2.warpAffine(im, M, (256, 256), borderValue=(0, 0, 0)))
        row = np.concatenate(tiles, 1)
        cv2.putText(row, f"{c['split']} {c['key']} frames {c['frames'][0]}-{c['frames'][-1]}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        strips.append(row)
    save_rgb(FIG / "wildbox_clip_strips_len16.jpg", montage(strips, 1))
    # full-frame overview: first frame of each video with all boxes + track ids
    tiles = []
    for sp, v in V:
        tv = [t for t in tracks if t["video"] == v and t["segment"] == "seg1"] or [t for t in tracks if t["video"] == v]
        f0 = min(r["frame"] for t in tv for r in t["frames"])
        fp = [r["file_path"] for t in tv for r in t["frames"] if r["frame"] == f0][0]
        im = cv2.cvtColor(cv2.imread(str(WB / fp)), cv2.COLOR_BGR2RGB)
        for t in tv:
            for r in t["frames"]:
                if r["frame"] == f0:
                    b = r["bbox"]; cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[0] + b[2]), int(b[1] + b[3])), (255, 80, 0), 5)
                    cv2.putText(im, f"t{t['track_id']}", (int(b[0]), int(b[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 0), 3)
        cv2.putText(im, f"{sp} {v}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)
        tiles.append(cv2.resize(im, (480, 270)))
    save_rgb(FIG / "wildbox_videos_overview.jpg", montage(tiles, 4))
    # camera vs animal trajectories (world X-Z plane, segment gauge) for 4 segments
    segs = sorted({(t["group"], t["video"], t["segment"]) for t in tracks})
    sel = [segs[i] for i in rng.choice(len(segs), 4, replace=False)]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, key in zip(axs, sel):
        cams = cam_cache[key]; names = sorted(cams)
        C = np.array([-np.array(cams[n]["extrinsic"])[:, :3].T @ np.array(cams[n]["extrinsic"])[:, 3] for n in names])
        ax.plot(C[:, 0], C[:, 2], color="#52514e", lw=2, label="camera centre")
        for k, t in enumerate([t for t in tracks if (t["group"], t["video"], t["segment"]) == key]):
            W = np.array([world(r, cams[Path(r["file_path"]).name]) for r in t["frames"] if r["valid3D"]])
            ax.plot(W[:, 0], W[:, 2], lw=1.5, color=[BLUE, ORANGE, AQUA, "#eda100", "#e87ba4"][k % 5], label=f"rhino t{t['track_id']}")
        ax.set_title(f"{key[1][4:12]} {key[2]}", fontsize=8); ax.set_aspect("equal", "datalim"); ax.legend(fontsize=6, frameon=False)
    fig.suptitle("World-frame (first-frame camera) X–Z trajectories, per-segment normalised units", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "wildbox_camera_vs_animal_trajectories.png", dpi=150); plt.close(fig)
    print("figures ok")


if __name__ == "__main__":
    main()
