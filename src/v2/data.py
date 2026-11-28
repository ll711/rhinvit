"""RhinoViT V2 unified clip data built from cached Spatial-Encoder features + fixed manifests.

WildBox (supervised + SSL): one sample = one track, reference frame k (= LAST frame of the clip),
T frames taken every `step` annotated frames (10 Hz / step) BEFORE k -> causal, online-compatible.
Ground videos (SSL only): T sampled frames (~10 Hz by REAL timestamps) inside one shot.

Every reference frame used for evaluation is identical for all clip configurations
(min history MIN_HIST annotated frames) so 8/16/32-frame models are scored on the same targets.
Fitted statistics (noise floor, thresholds, target standardisation) use TRAIN units only.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .camera import h_features

MIN_HIST = 31            # 3.1 s of history: covers 32@10Hz and 16@5Hz clips
SPEED_WIN = 15           # 1.5 s window for the motion target (>= 1 s)
TAU_MOVING = 0.20        # BL/s, fixed a priori
STEP_S = 0.1             # annotated frame interval (10 Hz)


def axial(a):
    return (a + np.pi / 2) % np.pi - np.pi / 2


class WildBoxStore:
    def __init__(self, root, device="cuda", load_ground=True):
        root = Path(root)
        z = np.load(root / "cache/v2/wildbox_features.npz")
        self.rows = json.load(open(root / "cache/v2/wildbox_rows.json"))
        vis = np.concatenate([z["inst_cls"][:, None], z["inst_grid"], z["ctx_cls"][:, None], z["ctx_grid"]], 1)
        self.vis = torch.from_numpy(vis).to(device)                      # [N,22,384] fp16
        self.kpt = torch.from_numpy(z["kpt"]).to(device)
        self.depth = torch.from_numpy(z["depth"]).to(device) if "depth" in z else None
        self.depth_valid = torch.from_numpy(z["depth_valid"]).to(device) if "depth_valid" in z else None
        self.H = {"oracle": z["H_oracle"], "deploy": z["H_deploy"]}
        self.device = device
        r = self.rows
        self.xy = np.array([[q["x_BL"], q["y_BL"]] for q in r]); self.t = np.array([q["t_s"] for q in r])
        self.view = np.array([q["view_axis"] for q in r]); self.range = np.array([q["range_BL"] for q in r])
        self.elev = np.array([q["elev_deg"] for q in r]); self.bbox = np.array([q["bbox"] for q in r], float)
        self.frame = np.array([q["frame"] for q in r])
        self.tracks = defaultdict(list)
        for i, q in enumerate(r):
            self.tracks[q["key"]].append(i)
        self.runs = {}
        for k, ids in self.tracks.items():
            ids.sort(key=lambda i: self.frame[i])
            runs, cur = [], [ids[0]]
            for a, b in zip(ids[:-1], ids[1:]):
                if self.frame[b] - self.frame[a] == 6:
                    cur.append(b)
                else:
                    runs.append(cur); cur = [b]
            runs.append(cur); self.runs[k] = runs
        self.video_of = {k: self.rows[ids[0]]["video"] for k, ids in self.tracks.items()}
        self.ground = None
        if load_ground and (root / "cache/v2/ground_features.npz").exists():
            g = np.load(root / "cache/v2/ground_features.npz"); gr = json.load(open(root / "cache/v2/ground_rows.json"))
            gv = np.concatenate([g["inst_cls"][:, None], g["inst_grid"], g["ctx_cls"][:, None], g["ctx_grid"]], 1)
            shots = defaultdict(list)
            for i, q in enumerate(gr):
                shots[(q["video"], q["shot"])].append(i)
            self.ground = {"vis": torch.from_numpy(gv).to(device), "kpt": torch.from_numpy(g["kpt"]).to(device),
                           "rows": gr, "shots": {k: sorted(v, key=lambda i: gr[i]["t_s"]) for k, v in shots.items()},
                           "t": np.array([q["t_s"] for q in gr])}

    # ------------------------------------------------------------------ fitted on TRAIN only
    def fit_stats(self, train_keys):
        d2 = []
        for k in train_keys:
            for run in self.runs[k]:
                if len(run) > 4:
                    xy = self.xy[run]
                    d2.append(np.diff(xy, 2, axis=0))
        d2 = np.concatenate(d2)
        mad = np.median(np.abs(d2 - np.median(d2, 0)), 0) * 1.4826
        sigma_axis = float(np.mean(mad) / np.sqrt(6))
        sigma_v = 2 * sigma_axis / (SPEED_WIN * STEP_S)
        tau_s = max(0.05, 3 * sigma_v)
        refs = self.refs(train_keys, every=1)
        sp = self.speed(np.array([r[1] for r in refs]))
        lr = np.log(self.range[[r[1] for r in refs]]); el = self.elev[[r[1] for r in refs]]
        ls = np.log(sp + 0.02)
        self.stats = {"sigma_pos_axis_BL": sigma_axis, "sigma_speed_BL_s": sigma_v, "tau_static": tau_s, "tau_moving": TAU_MOVING,
                      "logspeed_mu": float(ls.mean()), "logspeed_sd": float(ls.std()), "logrange_mu": float(lr.mean()),
                      "logrange_sd": float(lr.std()), "elev_mu": float(el.mean()), "elev_sd": float(el.std()), "n_train_refs_every1": len(refs)}
        return self.stats

    # ------------------------------------------------------------------ references / targets
    def refs(self, keys, every=5, offset=0):
        out = []
        for k in keys:
            for run in self.runs[k]:
                for p in range(MIN_HIST + offset, len(run), every):
                    out.append((k, run[p], tuple(run[p - MIN_HIST:p + 1])))
        return out

    def speed(self, ref_rows):
        """Ground speed (BL/s) over the 1.5 s ending at each reference row (camera-compensated by geometry)."""
        out = []
        for i in ref_rows:
            k = self.rows[i]["key"]
            run = next(r for r in self.runs[k] if i in r)
            p = run.index(i)
            out.append(np.linalg.norm(self.xy[i] - self.xy[run[p - SPEED_WIN]]) / (SPEED_WIN * STEP_S))
        return np.array(out)

    def targets(self, refs):
        ri = np.array([r[1] for r in refs])
        sp = self.speed(ri)
        st = self.stats
        label = np.where(sp < st["tau_static"], 0, np.where(sp >= st["tau_moving"], 1, -1))   # -1 = uncertain (no loss)
        phi = self.view[ri]
        return {"speed": sp, "label": label, "logspeed_z": (np.log(sp + 0.02) - st["logspeed_mu"]) / st["logspeed_sd"],
                "orient": np.stack([np.cos(2 * phi), np.sin(2 * phi)], 1), "phi": phi,
                "geo_z": np.stack([(np.log(self.range[ri]) - st["logrange_mu"]) / st["logrange_sd"], (self.elev[ri] - st["elev_mu"]) / st["elev_sd"]], 1),
                "range": self.range[ri], "elev": self.elev[ri], "ref_rows": ri}

    # ------------------------------------------------------------------ clip inputs
    def clip_rows(self, refs, T, step):
        idx = []
        for _, _, hist in refs:
            h = list(hist)                                   # MIN_HIST+1 rows ending at ref
            idx.append([h[len(h) - 1 - (T - 1 - j) * step] for j in range(T)])
        return np.array(idx)

    def kin_features(self, idx, cam=None):
        """Per frame j>=1: box motion from frame j-1 -> j [du, dv, dlog size] (/diag of j-1);
        cam (oracle|deploy): composed per-step homographies -> [du, dv, log scale, rot, ok]."""
        n, T = idx.shape
        out = np.zeros((n, T, 3 + (5 if cam else 0)), np.float32)
        b = self.bbox
        for a in range(n):
            for j in range(1, T):
                i0, i1 = idx[a, j - 1], idx[a, j]
                c0 = b[i0, :2] + b[i0, 2:] / 2; c1 = b[i1, :2] + b[i1, 2:] / 2
                d0, d1 = np.hypot(*b[i0, 2:]), np.hypot(*b[i1, 2:])
                out[a, j, :3] = [(c1[0] - c0[0]) / d0, (c1[1] - c0[1]) / d0, np.log(d1 / d0)]
                if cam:
                    Hc = np.eye(3); ok = True
                    for r in range(i0 + 1, i1 + 1) if i1 > i0 else []:
                        Hs = self.H[cam][r]
                        if not np.all(np.isfinite(Hs)):
                            ok = False; break
                        Hc = Hs @ Hc
                    if ok:
                        f, okf = h_features(Hc, c0, d0)
                        out[a, j, 3:7] = f; out[a, j, 7] = okf
        return out

    def batch(self, idx, kin=None, use_depth=False, shuffle_ctx=False, rng=None, t_override=None):
        """idx [B,T] row indices (rows are consecutive within a track, ordered in time)."""
        it = torch.from_numpy(idx).to(self.device)
        t = self.t[idx] - self.t[idx[:, -1:]]
        b = {"vis": self.vis[it], "kpt": self.kpt[it], "t": torch.from_numpy(t).float().to(self.device),
             "frame_mask": torch.ones(idx.shape, dtype=torch.bool, device=self.device)}
        if use_depth:
            b["depth"] = self.depth[it]; b["depth_valid"] = self.depth_valid[it]
        if kin is not None:
            b["kin"] = torch.from_numpy(kin).to(self.device)
        if shuffle_ctx:
            # temporal-order control: permute the visual/pose/depth/kin content of the context frames
            # (all but the reference frame) while the timestamps stay in place
            B, T = idx.shape
            perm = np.stack([np.concatenate([rng.permutation(T - 1), [T - 1]]) for _ in range(B)])
            pt = torch.from_numpy(perm).to(self.device)
            for k in ("vis", "kpt", "depth", "depth_valid", "kin"):
                if k in b:
                    x = b[k]
                    b[k] = torch.gather(x, 1, pt.view(B, T, *([1] * (x.dim() - 2))).expand_as(x))
        return b

    # ------------------------------------------------------------------ ground videos (SSL)
    def ground_refs(self, splits_by_video, split, T, step=1, every=5):
        if self.ground is None:
            return []
        out = []
        for (v, s), ids in self.ground["shots"].items():
            if splits_by_video.get(v) != split:
                continue
            span = (T - 1) * step
            for p in range(span, len(ids), every):
                out.append([ids[p - (T - 1 - j) * step] for j in range(T)])
        return out

    def ground_batch(self, idx):
        idx = np.array(idx); it = torch.from_numpy(idx).to(self.device)
        t = self.ground["t"][idx] - self.ground["t"][idx[:, -1:]]
        return {"vis": self.ground["vis"][it], "kpt": self.ground["kpt"][it], "t": torch.from_numpy(t).float().to(self.device),
                "frame_mask": torch.ones(idx.shape, dtype=torch.bool, device=self.device)}


def protocol_keys(store, root, protocol):
    """Track keys per split for WildBox protocol 'A' (official-based) or 'B' (recording-group)."""
    root = Path(root)
    if protocol == "A":
        vs = json.load(open(root / "datasets/manifests/wildbox_official_splits.json"))["video_split"]
    else:
        vs = json.load(open(root / "datasets/manifests/wildbox_group_splits.json"))["video_split"]
    out = {"train": [], "val": [], "test": []}
    for k in store.tracks:
        out[vs[store.video_of[k]]].append(k)
    return {s: sorted(v) for s, v in out.items()}, vs


def ground_video_splits(root):
    root = Path(root); out = {}
    for sp in ("train", "val", "test"):
        for r in json.load(open(root / f"datasets/manifests/{sp}.json")):
            if r["dataset"] in ("nestler", "wikimedia_rhino"):
                out[r["original_video_id"]] = sp
    return out
