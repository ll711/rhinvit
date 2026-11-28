"""Extract and cache frozen V2 Spatial-Encoder features (V1 baseline weights), relative
depth tokens, camera ego-motion (oracle + deployable) and geometry targets.

WildBox: per annotated instance-frame (instance crop x1.25 + context crop x3.0).
Ground videos: per sampled frame (~10 Hz by real timestamps, inside shots): centre crop +
letterboxed full frame. Output: cache/v2/*.npz + *.json (never modifies raw data)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, json, time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.data import transforms as T
from src.data.wildbox_motion import LENGTH_COL, SegmentGeometry, axial_diff
from src.v2.camera import match_homography, orb_detect, plane_homography
from src.v2.spatial import SpatialEncoderV2, load_v1

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "cache/v2"; OUT.mkdir(parents=True, exist_ok=True)
S = 224


def crop(img, bbox, pad):
    c, size = T.bbox_center_size(bbox, 1.0, pad)
    M = T.get_affine_matrix(c, size, (S, S))
    return T.warp_rgb(img, M, (S, S)), M


class DepthDA2:
    """Depth Anything V2 Small (frozen, fp16). GPU preprocessing: bicubic resize to
    height 518 (width multiple of 14), ImageNet normalisation; output relative inverse depth."""
    def __init__(self):
        from transformers import AutoModelForDepthEstimation
        self.m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf", torch_dtype=torch.float16).cuda().eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1); self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, rgb):
        H, W = rgb.shape[:2]
        h = 518; w = int(round(W * h / H / 14)) * 14
        x = torch.from_numpy(rgb).cuda().permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, (h, w), mode="bicubic", align_corners=False)
        d = self.m(pixel_values=((x - self.mean) / self.std).half()).predicted_depth.float()
        d = F.interpolate(d[None], (H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        lo, hi = np.percentile(d, [2, 98])
        return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)   # per-FRAME robust normalisation


def pool_depth(dn, M, g):
    w, v = T.warp_depth(dn, M, (S, S)); w[~v] = np.nan
    t = torch.from_numpy(np.nan_to_num(w, nan=0.0))[None, None]; m = torch.from_numpy(v.astype(np.float32))[None, None]
    num = F.adaptive_avg_pool2d(t * m, g); den = F.adaptive_avg_pool2d(m, g)
    return (num / den.clamp_min(1e-6)).flatten().numpy(), den.flatten().numpy()


def run_encoder(enc, crops, bs=64):
    out = defaultdict(list)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(crops), bs):
            x = enc.normalize(torch.from_numpy(np.stack(crops[i:i + bs])).cuda())
            r = enc(x)
            for k, v in r.items():
                out[k].append(v.float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def wildbox(enc, depth, limit=None):
    idx = json.load(open(ROOT / "outputs/v2/wildbox_rhino_track_index.json"))
    tracks = idx["train"] + idx["val"]
    by_seg = defaultdict(list)
    for t in tracks:
        by_seg[(t["group"], t["video"], t["segment"])].append(t)
    rows, arrays = [], defaultdict(list)
    t0 = time.time(); nfr = 0
    for si, (key, ts) in enumerate(sorted(by_seg.items())):
        if limit and si >= limit:
            break
        g = SegmentGeometry(ROOT / "datasets/wildbox" / key[0] / key[1] / key[2])
        by_frame = defaultdict(list)
        for t in ts:
            for j, r in enumerate(t["frames"]):
                by_frame[r["frame"]].append((t, j, r))
        prev = None
        for f in sorted(by_frame):
            items = by_frame[f]
            fp = ROOT / "datasets/wildbox" / items[0][2]["file_path"]
            bgr = cv2.imread(str(fp)); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            kp, des = orb_detect(gray, [it[2]["bbox"] for it in items], 0.5)
            Hd, ninl = (match_homography(prev["kp"], prev["des"], kp, des) if prev is not None else (None, 0))
            dn = depth(rgb) if depth is not None else None
            cam = g.cam[Path(fp).name]
            crops_i, crops_c = [], []
            for t, j, r in items:
                ci, Mi = crop(rgb, r["bbox"], 1.25); cc, Mc = crop(rgb, r["bbox"], 3.0)
                crops_i.append(ci); crops_c.append(cc)
                b = r["bbox"]; p = np.array([b[0] + b[2] / 2, b[1] + b[3] / 2]); diag = float(np.hypot(b[2], b[3]))
                Xw = cam["R"].T @ (np.array(r["center_cam"]) - cam["t"])
                Rw = cam["R"].T @ np.array(r["R_cam"]); la = Rw[:, LENGTH_COL]
                yaw = np.arctan2(la @ g.basis[1], la @ g.basis[0])
                gpos = g.ground(Xw)[0]
                L = max(r["dimensions"])          # body length (= dims[2] = R_cam col 0)
                los = gpos[:2] - g.ground(cam["C"])[0][:2]
                dvec = cam["C"] - Xw
                row = {"key": t["key"], "video": t["video"], "segment": t["segment"], "track_id": t["track_id"], "idx_in_track": j,
                       "frame": f, "t_s": (f - t["frames"][0]["frame"]) / 60.0, "ann_id": r["ann_id"], "bbox": b,
                       "x_BL": float(gpos[0] / L), "y_BL": float(gpos[1] / L), "yaw": float(yaw),
                       "view_axis": float(axial_diff(yaw, np.arctan2(los[1], los[0]))),
                       "range_BL": float(np.linalg.norm(dvec) / L), "elev_deg": float(np.degrees(np.arcsin((dvec @ g.up) / np.linalg.norm(dvec)))),
                       "fx": float(cam["K"][0, 0]), "orb_inliers": ninl}
                # per-step homographies (prev annotated frame of THIS track -> this frame);
                # features for any clip step are computed later by composing these.
                Ho, Hd_, okp = np.full((3, 3), np.nan, np.float32), np.full((3, 3), np.nan, np.float32), 0.0
                if j > 0 and t["frames"][j - 1]["frame"] == f - 6:
                    r0 = t["frames"][j - 1]; c0 = g.cam[Path(r0["file_path"]).name]
                    X0w = c0["R"].T @ (np.array(r0["center_cam"]) - c0["t"])
                    Xg = X0w - 0.5 * r0["dimensions"][1] * g.up          # ground contact (height = dims[1])
                    Ho = plane_homography(c0["K"], c0["R"], c0["t"], cam["K"], cam["R"], cam["t"], g.up, Xg).astype(np.float32)
                    if Hd is not None and prev is not None and prev["frame"] == f - 6:
                        Hd_ = Hd.astype(np.float32)
                    okp = 1.0
                arrays["H_oracle"].append(Ho); arrays["H_deploy"].append(Hd_); arrays["has_prev"].append(okp)
                if dn is not None:
                    di, mi = pool_depth(dn, Mi, 4); dc, mc = pool_depth(dn, Mc, 2)
                    arrays["depth"].append(np.concatenate([di, dc]).astype(np.float16)); arrays["depth_valid"].append(np.concatenate([mi, mc]) > 0.5)
                rows.append(row)
            fi = run_encoder(enc, crops_i); fc = run_encoder(enc, crops_c)
            arrays["inst_cls"].append(fi["cls"].astype(np.float16)); arrays["inst_grid"].append(fi["grid"].astype(np.float16))
            arrays["ctx_cls"].append(fc["cls"].astype(np.float16)); arrays["ctx_grid"].append(fc["grid"].astype(np.float16))
            arrays["kpt"].append(fi["kpt"].astype(np.float16))
            prev = {"kp": kp, "des": des, "frame": f}
            nfr += 1
            if nfr % 500 == 0:
                print(f"wildbox {nfr} frames {len(rows)} inst {time.time() - t0:.0f}s", flush=True)
    stacked = {}
    for k, v in arrays.items():
        stacked[k] = np.concatenate(v) if v[0].ndim >= 2 and k in ("inst_cls", "ctx_cls", "inst_grid", "ctx_grid", "kpt") else np.stack(v)
    np.savez(OUT / "wildbox_features.npz", **stacked)
    json.dump(rows, open(OUT / "wildbox_rows.json", "w"))
    return len(rows), nfr, time.time() - t0


def ground(enc, target_hz=10.0):
    man = json.load(open(ROOT / "datasets/manifests/ground_video_timestamps.json"))
    recs = [r for sp in ("train", "val", "test") for r in json.load(open(ROOT / f"datasets/manifests/{sp}.json")) if r["dataset"] in ("nestler", "wikimedia_rhino")]
    rows, arrays = [], defaultdict(list); t0 = time.time()
    for vid in sorted({r["original_video_id"] for r in recs}):
        shots = [r for r in recs if r["original_video_id"] == vid]
        path = ROOT / shots[0]["original_file_path"]; ts_all = man[vid]["timestamps"]
        want = set()
        for r in shots:
            s, e = r["frame_range"]; nxt = ts_all[s]
            for i in range(s, e):
                if ts_all[i] >= nxt - 1e-6:
                    want.add(i); nxt = ts_all[i] + 1.0 / target_hz
        cap = cv2.VideoCapture(str(path)); i = 0; ci, cc = [], []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i in want:
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB); h, w = rgb.shape[:2]; s_ = min(h, w)
                sq = rgb[(h - s_) // 2:(h - s_) // 2 + s_, (w - s_) // 2:(w - s_) // 2 + s_]
                ci.append(cv2.resize(sq, (S, S), interpolation=cv2.INTER_AREA))
                k = S / max(h, w); lb = np.zeros((S, S, 3), np.uint8); r_ = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
                lb[(S - r_.shape[0]) // 2:(S - r_.shape[0]) // 2 + r_.shape[0], (S - r_.shape[1]) // 2:(S - r_.shape[1]) // 2 + r_.shape[1]] = r_
                cc.append(lb)
                shot = [r["shot_id"] for r in shots if r["frame_range"][0] <= i < r["frame_range"][1]][0]
                rows.append({"video": vid, "shot": shot, "frame": i, "t_s": ts_all[i], "split": shots[0]["split"], "dataset": shots[0]["dataset"],
                             "group": shots[0]["recording_group_id"]})
            i += 1
        cap.release()
        if ci:
            fi = run_encoder(enc, ci); fc = run_encoder(enc, cc)
            arrays["inst_cls"].append(fi["cls"].astype(np.float16)); arrays["inst_grid"].append(fi["grid"].astype(np.float16))
            arrays["ctx_cls"].append(fc["cls"].astype(np.float16)); arrays["ctx_grid"].append(fc["grid"].astype(np.float16)); arrays["kpt"].append(fi["kpt"].astype(np.float16))
        print("ground", vid, len(ci), f"{time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / "ground_features.npz", **{k: np.concatenate(v) for k, v in arrays.items()})
    json.dump(rows, open(OUT / "ground_rows.json", "w"))
    return len(rows), time.time() - t0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--what", default="all"); ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    from scripts_v2_helpers import best_ckpt  # noqa
    ckpt = best_ckpt()
    v1, cfg, rep = load_v1(ckpt)
    enc = SpatialEncoderV2(v1).cuda().eval()
    info = {"spatial_encoder": rep, "grid_inst": 4, "grid_ctx": 2, "crop_pad_inst": 1.25, "crop_pad_ctx": 3.0, "dtype": "fp16 cache, bf16 inference"}
    if a.what in ("all", "wildbox"):
        depth = DepthDA2()
        n, nfr, dt = wildbox(enc, depth, a.limit)
        info["wildbox"] = {"instances": n, "frames": nfr, "seconds": dt}
    if a.what in ("all", "ground"):
        n, dt = ground(enc); info["ground"] = {"frames": n, "seconds": dt}
    json.dump(info, open(OUT / f"extract_info_{a.what}{'_limit' if a.limit else ''}.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in info.items() if k != "spatial_encoder"}, indent=1))


if __name__ == "__main__":
    main()
