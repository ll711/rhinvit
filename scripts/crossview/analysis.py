"""Background-reliance occlusion tests and attention visualisation for LOCKED models.

Occlusion conditions (grey fill, evaluation only): none | animal box masked (context kept) |
context masked (animal box kept) | head masked (AP-10K eyes+nose keypoints) | same-size random body
patch masked (control for 'head'). Reports p(Rhinoceros) and coarse decisions per condition.
"""
import argparse, json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/crossview"))

import cv2
import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from evaluate import FROZEN, coarse, load_model, predict
from src.crossview.data import CropDataset, decode
from src.crossview.labels import FINE
from src.crossview.wb_meta import enrich, enrich_ap10k
from src.crossview.rounds import FIG, SHARED
from src.utils.attention import attention_rollout


@torch.no_grad()
def get_attention_maps(model, img, dep):
    """softmax(QK^T/sqrt(d)) recomputed from each model.py Block's learned qkv on the block input."""
    att, hooks = [], []
    def hook(mod, inp, out):
        x = inp[0]; B, N, C = x.shape; h = mod.num_heads
        q, k, _ = mod.qkv(x).reshape(B, N, 3, h, C // h).permute(2, 0, 3, 1, 4).unbind(0)
        att.append(((q @ k.transpose(-2, -1)) * (C // h) ** -0.5).float().softmax(-1).cpu())
    for blk in model.spatial.backbone.blocks:
        hooks.append(blk.attn.register_forward_hook(hook))
    try:
        model(img, *dep)
    finally:
        for hk in hooks:
            hk.remove()
    return att
from src.utils.vis import montage, overlay, save_rgb

S = 224


def box_rect(s, M):
    w, h = s["box_wh"]; m = max(w, h); c = (S - 1) / 2
    hw, hh = w / m / 1.5 * S / 2, h / m / 1.5 * S / 2
    pts = np.array([[c - hw, c - hh, 1], [c + hw, c + hh, 1]]) @ M.T
    x0, y0 = np.clip(pts[0, :2] / pts[0, 2], 0, S); x1, y1 = np.clip(pts[1, :2] / pts[1, 2], 0, S)
    return int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))


def head_rect(s, M):
    k = s.get("kpts")
    if k is None:
        return None
    v = k[[0, 1, 2], 2] > 0
    if v.sum() < 2:
        return None
    xy = np.concatenate([k[[0, 1, 2], :2], np.ones((3, 1))], 1) @ M.T; xy = xy[:, :2] / xy[:, 2:3]; xy = xy[v]
    x0, y0, x1, y1 = box_rect(s, M); pad = 0.15 * max(x1 - x0, y1 - y0)
    return int(max(0, xy[:, 0].min() - pad)), int(max(0, xy[:, 1].min() - pad)), int(min(S, xy[:, 0].max() + pad)), int(min(S, xy[:, 1].max() + pad))


def make_occluder(kind, seed=0):
    rng = np.random.default_rng(seed)
    def f(s, M):
        m = np.zeros((S, S), bool)
        if kind == "none":
            return m
        x0, y0, x1, y1 = box_rect(s, M)
        if kind == "animal_masked":
            m[y0:y1, x0:x1] = True
        elif kind == "context_masked":
            m[:] = True; m[y0:y1, x0:x1] = False
        elif kind in ("head_masked", "random_body_masked"):
            hr = head_rect(s, M)
            if hr is None:
                return m
            hx0, hy0, hx1, hy1 = hr
            if kind == "head_masked":
                m[hy0:hy1, hx0:hx1] = True
            else:
                w, h = hx1 - hx0, hy1 - hy0
                for _ in range(50):
                    rx = rng.integers(x0, max(x0 + 1, x1 - w)); ry = rng.integers(y0, max(y0 + 1, y1 - h))
                    ix = max(0, min(rx + w, hx1) - max(rx, hx0)); iy = max(0, min(ry + h, hy1) - max(ry, hy0))
                    if ix * iy < 0.2 * w * h:
                        break
                m[ry:ry + h, rx:rx + w] = True
        return m
    return f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exps", nargs="+", required=True); a = ap.parse_args()
    assert FROZEN.exists()
    out = SHARED / "analysis"; out.mkdir(parents=True, exist_ok=True); fig = FIG; fig.mkdir(parents=True, exist_ok=True)
    close = pickle.load(open(ROOT / "cache/crossview/close_test.pkl", "rb")); drone = pickle.load(open(ROOT / "cache/crossview/drone_test.pkl", "rb"))
    nm = enrich(drone); print("drone crops matched to WildBox annotations:", nm, flush=True)
    print("AP-10K close-test crops matched to official boxes (ok, unmatched):", enrich_ap10k(close), flush=True)
    # box-based occlusion needs the original box aspect: AP-10K and WildBox crops only (NESTLER pseudo-box crops are skipped)
    drone = [s for s in drone if "box_wh" in s]; close = [s for s in close if "box_wh" in s]
    rng = np.random.default_rng(0)
    sets = {"close_rhino_ap10k": [s for s in close if s["label_name"] == "Rhinoceros" and s["src"] == "ap10k"],
            "close_other_animal_ap10k": [s for s in close if s["label_name"] not in ("Rhinoceros", "Background")],
            "drone_rhino": [s for s in drone if s["label_name"] == "Rhinoceros"], "drone_other_animal": [s for s in drone if s["label_name"] not in ("Rhinoceros", "Background")]}
    for k in list(sets):
        if len(sets[k]) > 600:
            sets[k] = [sets[k][i] for i in sorted(rng.choice(len(sets[k]), 600, replace=False))]
    R = {}
    for e in a.exps:
        model, cfg = load_model(e); R[e] = {}
        for name, ss in sets.items():
            R[e][name] = {}
            conds = ["none", "animal_masked", "context_masked"] + (["head_masked", "random_body_masked"] if name == "close_rhino_ap10k" else [])
            for c in conds:
                pf = predict(model, cfg, ss, make_occluder(c))
                pc = coarse(pf)
                R[e][name][c] = {"n": len(ss), "mean_p_rhino": float(pc[:, 0].mean()), "pred_rhino_rate": float((pc.argmax(1) == 0).mean()),
                                 "pred_background_rate": float((pc.argmax(1) == 2).mean())}
            print(e, name, {c: round(v["pred_rhino_rate"], 3) for c, v in R[e][name].items()}, flush=True)
        # attention maps (first model only gets figures; all get head/body/context weight shares)
        dc = model.data_config
        ds = CropDataset(sets["close_rhino_ap10k"], False, "base", cfg["depth"], False, dc["mean"], dc["std"])
        shares = []
        tiles = []
        for i in range(len(ds)):
            b = ds[i]; s = ds.s[i]
            M = np.array([[1.2, 0, -0.2 * 111.5], [0, 1.2, -0.2 * 111.5], [0, 0, 1]])
            dep = (b["depth"][None].cuda(), b["depth_valid"][None].cuda()) if cfg["depth"] else ()
            with torch.no_grad():
                o = model(b["img"][None].cuda(), *dep)
            w = o["patch_weights"][0].float().view(14, 14).cpu().numpy()
            W = cv2.resize(w, (S, S), interpolation=cv2.INTER_NEAREST); W /= W.sum()
            x0, y0, x1, y1 = box_rect(s, M); hr = head_rect(s, M)
            box = np.zeros((S, S), bool); box[y0:y1, x0:x1] = True
            sh = {"box": float(W[box].sum()), "context": float(W[~box].sum()), "box_area_frac": float(box.mean())}
            if hr:
                hm = np.zeros((S, S), bool); hm[hr[1]:hr[3], hr[0]:hr[2]] = True
                sh.update({"head": float(W[hm].sum()), "head_area_frac": float(hm.mean())})
            shares.append(sh)
            if len(tiles) < 8 and e == a.exps[0]:
                img = (b["img"].numpy().transpose(1, 2, 0) * np.array(dc["std"]) + np.array(dc["mean"])).clip(0, 1)
                img = (img * 255).astype(np.uint8)
                att = get_attention_maps(model, b["img"][None].cuda(), dep)
                roll = attention_rollout(att)[0, 0, 1:].reshape(14, 14).numpy()
                tiles.append(np.concatenate([img, overlay(img, roll / roll.max()), overlay(img, w / w.max())], 1))
        if tiles:
            save_rgb(fig / f"attention_close_rhino_{e}.jpg", montage(tiles, 2))
        R[e]["patch_weight_shares_close_rhino"] = {k: float(np.mean([s[k] for s in shares if k in s])) for k in ("box", "context", "box_area_frac", "head", "head_area_frac")}
        # drone attention figure
        if e == a.exps[0]:
            ds2 = CropDataset(sets["drone_rhino"][:: max(1, len(sets["drone_rhino"]) // 8)][:8], False, "base", cfg["depth"], False, dc["mean"], dc["std"])
            tiles = []
            for i in range(len(ds2)):
                b = ds2[i]; dep = (b["depth"][None].cuda(), b["depth_valid"][None].cuda()) if cfg["depth"] else ()
                with torch.no_grad():
                    o = model(b["img"][None].cuda(), *dep)
                w = o["patch_weights"][0].float().view(14, 14).cpu().numpy(); p = torch.softmax(o["species"].float(), -1)[0].cpu().numpy()
                img = ((b["img"].numpy().transpose(1, 2, 0) * np.array(dc["std"]) + np.array(dc["mean"])).clip(0, 1) * 255).astype(np.uint8)
                att = get_attention_maps(model, b["img"][None].cuda(), dep)
                roll = attention_rollout(att)[0, 0, 1:].reshape(14, 14).numpy()
                t = np.concatenate([img, overlay(img, roll / roll.max()), overlay(img, w / w.max())], 1).copy()
                cv2.putText(t, f"{FINE[int(p.argmax())]} {p.max():.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                tiles.append(t)
            save_rgb(fig / f"attention_drone_rhino_{e}.jpg", montage(tiles, 2))
        del model; torch.cuda.empty_cache()
    json.dump(R, open(out / "occlusion_attention.json", "w"), indent=1)


if __name__ == "__main__":
    main()
