"""Audit the WildBox rhino subset: file integrity, label-channel consistency,
real frame intervals, videos/segments/tracks/instances, camera vs animal
motion, split-leakage risks. Writes outputs/v2/wildbox/*.{json,csv}."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import re
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

from src.data.wildbox import ANNOTATED_HZ, TrackClipSampler, build_track_index, load_rhino

ROOT = Path(__file__).resolve().parents[2]
WB = ROOT / "datasets/wildbox"
OUT = ROOT / "outputs/v2/wildbox"


def proj(K, X):
    p = K @ X
    return p[:2] / p[2]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"annotated_rate_hz_from_paper": ANNOTATED_HZ, "problems": []}
    P = rep["problems"]
    seg_rows, trk_rows, step_rows = [], [], []
    all_tracks = {}
    for split in ["train", "val"]:
        imgs, anns, info = load_rhino(WB, split)
        tracks = build_track_index(WB, split)
        all_tracks[split] = tracks
        by_img = defaultdict(list)
        for a in anns:
            by_img[a["image_id"]].append(a)
        segs = defaultdict(list)
        for im in imgs.values():
            segs[(im["group"], im["video"], im["segment"])].append(im)
        for (g, v, s), ims in sorted(segs.items()):
            ims.sort(key=lambda i: i["frame"])
            sd = WB / g / v / s
            fr = np.array([i["frame"] for i in ims])
            diffs = np.diff(fr)
            missing_jpg = sum(not (WB / i["file_path"]).exists() for i in ims)
            on_disk = sorted(int(p.stem.split("_")[1]) for p in sd.glob("frame_*.jpg"))
            if missing_jpg:
                P.append(f"{v}/{s}: {missing_jpg} JPEGs referenced by JSON missing")
            if len(on_disk) != len(ims):
                P.append(f"{v}/{s}: {len(on_disk)} JPEGs on disk vs {len(ims)} JSON images")
            # KITTI channel consistency
            kit_mismatch = 0
            for i in ims:
                kf = sd / "kitti_labels" / f"frame_{i['frame']:06d}.txt"
                n = len([l for l in kf.read_text().splitlines() if l.strip()]) if kf.exists() else -1
                if n != len(by_img[i["id"]]):
                    kit_mismatch += 1
            if kit_mismatch:
                P.append(f"{v}/{s}: {kit_mismatch} frames where KITTI label count != JSON count")
            cams = {}
            cj = sd / "cameras.json"
            if cj.exists():
                cams = {c["image_name"]: c for c in json.load(open(cj))["cameras"]}
            else:
                P.append(f"{v}/{s}: cameras.json missing")
            n_calib = len(list((sd / "calib").glob("*.txt")))
            ts = (sd / "tracking_summary.json").exists()
            # camera motion per annotated step
            rot_deg, trans = [], []
            mode = int(np.bincount(diffs).argmax()) if len(diffs) else 1
            Ks = []
            for a_, b_ in zip(ims[:-1], ims[1:]):
                ca, cb = cams.get(Path(a_["file_path"]).name), cams.get(Path(b_["file_path"]).name)
                if not ca or not cb:
                    continue
                Ea, Eb = np.array(ca["extrinsic"]), np.array(cb["extrinsic"])
                Ra, Rb = Ea[:, :3], Eb[:, :3]
                Ca, Cb = -Ra.T @ Ea[:, 3], -Rb.T @ Eb[:, 3]
                dR = Rb @ Ra.T
                rot_deg.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))) / (b_["frame"] - a_["frame"]) * mode)
                trans.append(np.linalg.norm(Cb - Ca) / (b_["frame"] - a_["frame"]) * mode)
                Ks.append(ca["intrinsic"][0][0])
            dt = 1.0 / ANNOTATED_HZ
            seg_rows.append({"split": split, "group": g, "video": v, "segment": s, "n_frames": len(ims),
                             "first_frame": int(fr[0]), "last_frame": int(fr[-1]),
                             "step_mode": int(np.bincount(diffs).argmax()) if len(diffs) else 0,
                             "step_values": dict(Counter(diffs.tolist())), "n_gaps": int((diffs != np.bincount(diffs).argmax()).sum()) if len(diffs) else 0,
                             "duration_s_at_10Hz": len(ims) / ANNOTATED_HZ,
                             "n_annotations": sum(len(by_img[i["id"]]) for i in ims),
                             "n_tracks": len({a["track_id"] for i in ims for a in by_img[i["id"]]}),
                             "max_animals_per_frame": max(len(by_img[i["id"]]) for i in ims),
                             "frames_without_rhino": sum(len(by_img[i["id"]]) == 0 for i in ims),
                             "cam_rot_deg_per_s_median": float(np.median(rot_deg) / dt) if rot_deg else np.nan,
                             "cam_rot_deg_per_s_p90": float(np.percentile(rot_deg, 90) / dt) if rot_deg else np.nan,
                             "cam_trans_units_per_s_median": float(np.median(trans) / dt) if trans else np.nan,
                             "fx_median": float(np.median(Ks)) if Ks else np.nan, "fx_range": float(np.ptp(Ks)) if Ks else np.nan,
                             "n_calib_files": n_calib, "tracking_summary": ts,
                             "scene_scale": info.get("scene_scales", {}).get(f"rhino/{v}/{s}"),
                             "provenance": info.get("tracking_provenance", {}).get(f"rhino/{v}/{s}")})
            for k, c in Counter(diffs.tolist()).items():
                step_rows.append({"split": split, "video": v, "segment": s, "step": k, "count": c})
            # per-track motion decomposition (pixels/s): camera-induced vs animal-induced
            cam_by_frame = {i["frame"]: cams.get(Path(i["file_path"]).name) for i in ims}
            for t in [t for t in tracks if t["video"] == v and t["segment"] == s]:
                cam_px, ani_px, ani_bl, obs_px = [], [], [], []
                for a, b in t["runs"]:
                    recs = t["frames"][a:b]
                    for r0, r1 in zip(recs[:-1], recs[1:]):
                        c0, c1 = cam_by_frame.get(r0["frame"]), cam_by_frame.get(r1["frame"])
                        if not c0 or not c1 or r0["center_cam"] is None or not r0["valid3D"] or not r1["valid3D"]:
                            continue
                        K0, K1 = np.array(c0["intrinsic"]), np.array(c1["intrinsic"])
                        E0, E1 = np.array(c0["extrinsic"]), np.array(c1["extrinsic"])
                        X0, X1 = np.array(r0["center_cam"]), np.array(r1["center_cam"])
                        Xw0 = E0[:, :3].T @ (X0 - E0[:, 3]); Xw1 = E1[:, :3].T @ (X1 - E1[:, 3])
                        p0 = proj(K0, X0); p1 = proj(K1, X1)
                        pstat = proj(K1, E1[:, :3] @ Xw0 + E1[:, 3])     # where it would be if the animal stood still
                        cam_px.append(np.linalg.norm(pstat - p0)); ani_px.append(np.linalg.norm(p1 - pstat))
                        obs_px.append(np.linalg.norm(p1 - p0))
                        L = max(r0["dimensions"]) if r0["dimensions"] else np.nan
                        ani_bl.append(np.linalg.norm(Xw1 - Xw0) / L)
                b = np.array([r["bbox"] for r in t["frames"]])
                trk_rows.append({"split": split, "group": g, "video": v, "segment": s, "track_id": t["track_id"],
                                 "n_frames": t["n"], "duration_s": t["n"] / ANNOTATED_HZ, "n_runs": len(t["runs"]),
                                 "longest_run": max(e - s_ for s_, e in t["runs"]),
                                 "bbox_w_med": float(np.median(b[:, 2])), "bbox_h_med": float(np.median(b[:, 3])),
                                 "bbox_area_frac_med": float(np.median(b[:, 2] * b[:, 3]) / (1920 * 1080)),
                                 "trunc_mean": float(np.mean([r["truncation"] or 0 for r in t["frames"]])),
                                 "vis_mean": float(np.mean([r["visibility"] if r["visibility"] is not None else 1 for r in t["frames"]])),
                                 "valid3D_frac": float(np.mean([bool(r["valid3D"]) for r in t["frames"]])),
                                 "bbox_sources": dict(Counter(r["bbox_source"] for r in t["frames"])),
                                 "obs_px_per_s_med": float(np.median(obs_px) * ANNOTATED_HZ) if obs_px else np.nan,
                                 "cam_induced_px_per_s_med": float(np.median(cam_px) * ANNOTATED_HZ) if cam_px else np.nan,
                                 "animal_induced_px_per_s_med": float(np.median(ani_px) * ANNOTATED_HZ) if ani_px else np.nan,
                                 "animal_speed_bodylen_per_s_med": float(np.median(ani_bl) * ANNOTATED_HZ) if ani_bl else np.nan})
    S = pd.DataFrame(seg_rows); T = pd.DataFrame(trk_rows); ST = pd.DataFrame(step_rows)
    S.to_csv(OUT / "segments_audit.csv", index=False); T.to_csv(OUT / "tracks_audit.csv", index=False); ST.to_csv(OUT / "frame_steps.csv", index=False)
    # cross-check against official metadata CSVs
    meta_t = pd.read_csv(WB / "metadata/tracks.csv"); meta_t = meta_t[meta_t.species == "rhino"]
    meta_s = pd.read_csv(WB / "metadata/segments.csv"); meta_s = meta_s[meta_s.species == "rhino"]
    m = S.merge(meta_s, on=["split", "group", "video", "segment"], suffixes=("", "_meta"))
    rep["metadata_crosscheck"] = {"segments_audit": len(S), "segments_meta": len(meta_s), "merged": len(m),
                                  "n_frames_mismatch": int((m.n_frames != m.n_frames_meta).sum()),
                                  "n_annotations_mismatch": int((m.n_annotations != m.n_annotations_meta).sum()),
                                  "n_tracks_mismatch": int((m.n_tracks != m.n_tracks_meta).sum()),
                                  "tracks_audit": len(T), "tracks_meta": len(meta_t)}
    # leakage: recording sessions (same date, videos < 30 min apart) spanning both splits
    V = S.groupby(["split", "group", "video"]).agg(n_segments=("segment", "count"), n_frames=("n_frames", "sum"),
                                                     n_annotations=("n_annotations", "sum"), n_tracks=("n_tracks", "sum")).reset_index()
    V["start"] = V.video.map(lambda x: datetime.strptime(re.search(r"DJI_(\d{14})", x).group(1), "%Y%m%d%H%M%S"))
    V = V.sort_values("start").reset_index(drop=True)
    sess, cur, last = [], 0, None
    for t in V.start:
        if last is not None and (t - last).total_seconds() > 1800:
            cur += 1
        sess.append(cur); last = t
    V["session"] = sess
    V.to_csv(OUT / "videos_audit.csv", index=False)
    mixed = V.groupby("session").split.nunique()
    rep["sessions"] = {"n_sessions": int(V.session.nunique()),
                       "sessions_spanning_train_and_val": [V[V.session == s][["split", "video", "start"]].astype(str).to_dict("records")
                                                           for s in mixed[mixed > 1].index]}
    rep["dates"] = {"train": sorted({str(d.date()) for d in V[V.split == "train"].start}), "val": sorted({str(d.date()) for d in V[V.split == "val"].start})}
    # summary
    for split in ["train", "val"]:
        s_ = S[S.split == split]; t_ = T[T.split == split]
        rep[split] = {"videos": int(s_.video.nunique()), "segments": len(s_), "frames": int(s_.n_frames.sum()),
                      "rhino_instances(boxes)": int(s_.n_annotations.sum()), "tracks": len(t_),
                      "track_len_frames": t_.n_frames.describe().round(1).to_dict(),
                      "max_rhinos_per_frame": int(s_.max_animals_per_frame.max()),
                      "frames_without_rhino": int(s_.frames_without_rhino.sum()),
                      "duration_min_at_10Hz": round(s_.n_frames.sum() / ANNOTATED_HZ / 60, 2)}
    rep["frame_step_distribution_native_frames"] = {str(k): int(v) for k, v in ST.groupby("step")["count"].sum().items()}
    rep["segment_step_modes"] = {str(k): int(v) for k, v in Counter(S.step_mode).items()}
    rep["segments_with_gaps"] = int((S.n_gaps > 0).sum())
    rep["tracks_with_internal_gaps"] = int((T.n_runs > 1).sum())
    rep["bbox_source_counts"] = dict(sum((Counter(d) for d in T.bbox_sources), Counter()))
    rep["provenance_counts"] = {str(k): int(v) for k, v in S.provenance.value_counts().items()}
    rep["motion"] = {"camera_rot_deg_per_s_median_over_segments": float(S.cam_rot_deg_per_s_median.median()),
                     "tracks_cam_induced_gt_animal_induced": float((T.cam_induced_px_per_s_med > T.animal_induced_px_per_s_med).mean()),
                     "track_median_cam_px_s": float(T.cam_induced_px_per_s_med.median()),
                     "track_median_animal_px_s": float(T.animal_induced_px_per_s_med.median()),
                     "track_median_obs_px_s": float(T.obs_px_per_s_med.median()),
                     "animal_speed_BL_s_quantiles": T.animal_speed_bodylen_per_s_med.quantile([.1, .25, .5, .75, .9]).round(3).to_dict()}
    for L in (8, 16, 32):
        rep[f"clips_len{L}"] = {sp: {"step1_nonoverlap": len(TrackClipSampler(all_tracks[sp], L, 1)),
                                     "step2_nonoverlap": len(TrackClipSampler(all_tracks[sp], L, 2)),
                                     "step1_hop1_sliding": len(TrackClipSampler(all_tracks[sp], L, 1, hop=1)),
                                     "tracks_long_enough_step1": sum(any(e - s >= L for s, e in t["runs"]) for t in all_tracks[sp])}
                                for sp in ["train", "val"]}
    json.dump(rep, open(OUT / "audit_summary.json", "w"), indent=1, default=str)
    # export the sequence index (per-track ordered frames)
    idx = OUT.parent / "wildbox_rhino_track_index.json"
    json.dump({sp: [{k: v for k, v in t.items()} for t in all_tracks[sp]] for sp in all_tracks}, open(idx, "w"))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("sessions",)}, indent=1, default=str)[:6000])
    print(json.dumps(rep["sessions"], indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
