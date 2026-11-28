"""Train / evaluate RhinoViT V2 on cached Spatial-Encoder features.

  stage ssl : masked feature prediction (WildBox TRAIN + ground-video TRAIN only)
  stage sup : WildBox geometry & motion supervision (TRAIN only; VAL for selection)
  --eval-only --split test : final evaluation (refuses unless outputs/v2/V2_CONFIG_FROZEN.json exists)

Every run writes runs/v2/<exp_id>/ (config, logs, metrics), checkpoints/v2/<exp_id>/{best,last}.pth.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from src.utils.config import load_config, parse_overrides
from src.utils.seed import set_seed
from src.v2.data import WildBoxStore, axial, ground_video_splits, protocol_keys
from src.v2.model import S_VIS, RhinoViTV2

FROZEN = ROOT / "outputs/v2/V2_CONFIG_FROZEN.json"


def sha_files(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


def provenance(cmd):
    return {"command": cmd, "code_sha256_16": sha_files(list((ROOT / "src/v2").glob("*.py")) + [Path(__file__)]),
            "manifest_sha256_16": hashlib.sha256((ROOT / "datasets/manifests/MANIFEST_SHA256.json").read_bytes()).hexdigest()[:16],
            "feature_cache_info": json.load(open(ROOT / "cache/v2/extract_info_all.json")) if (ROOT / "cache/v2/extract_info_all.json").exists() else None,
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}


# ---------------------------------------------------------------------------------- SSL
def make_ssl_mask(B, T, rng, ratio=0.5, lo=3, hi=8):
    m = np.zeros((B, T), bool)
    for b in range(B):
        while m[b].mean() < ratio:
            L = rng.integers(lo, hi + 1); s = rng.integers(0, max(1, T - L + 1)); m[b, s:s + L] = True
        if m[b].all():
            m[b, rng.integers(0, T)] = False
    return m


def ssl_step(model, b, mask_np, dev):
    m = torch.from_numpy(mask_np).to(dev)
    out = model(b, ssl_mask=m)
    tgt = F.layer_norm(b["vis"].float(), (384,))                        # frozen teacher features (no grad)
    err = ((out["ssl_pred"].float() - tgt) ** 2).mean(-1).mean(-1)      # [B,T]
    return err[m].mean(), out, tgt, m


@torch.no_grad()
def ssl_baselines(tgt, m):
    """copy-nearest-visible and linear-interpolation baselines for the masked frames."""
    B, T = m.shape
    idx = torch.arange(T, device=m.device).expand(B, T)
    vis = ~m
    big = T + 10
    prev = torch.where(vis, idx, torch.full_like(idx, -big)).cummax(1).values
    nxt = torch.flip(torch.where(torch.flip(vis, [1]), torch.flip(idx, [1]), torch.full_like(idx, 2 * big)).cummin(1).values, [1])
    has_p, has_n = prev >= 0, nxt < T
    dp, dn = (idx - prev).float(), (nxt - idx).float()
    near = torch.where(has_p & (~has_n | (dp <= dn)), prev, nxt).clamp(0, T - 1)
    g = lambda ix: torch.gather(tgt, 1, ix.view(B, T, 1, 1).expand_as(tgt))
    copy = g(near)
    wp = torch.where(has_p & has_n, dn / (dp + dn), has_p.float()).view(B, T, 1, 1)
    interp = wp * g(prev.clamp(0, T - 1)) + (1 - wp) * g(nxt.clamp(0, T - 1))
    e = lambda x: ((x - tgt) ** 2).mean(-1).mean(-1)[m].mean().item()
    return {"copy_nearest": e(copy), "linear_interp": e(interp)}


# ---------------------------------------------------------------------------------- supervised
def sup_losses(out, tg, w):
    lab = tg["label"]; certain = lab >= 0
    L = {}
    L["motion_cls"] = F.binary_cross_entropy_with_logits(out["motion"][certain, 0].float(), lab[certain].float()) if certain.any() else out["motion"].sum() * 0
    L["speed"] = F.smooth_l1_loss(out["motion"][:, 1].float(), tg["logspeed_z"])
    L["orient"] = (1 - (out["orient"].float() * tg["orient"]).sum(-1)).mean()
    L["geo"] = F.smooth_l1_loss(out["geo"].float(), tg["geo_z"])
    tot = sum(w.get(k, 1.0) * v for k, v in L.items())
    return tot, {k: v.item() for k, v in L.items()}


def to_t(tg, sel, dev):
    return {"label": torch.from_numpy(tg["label"][sel]).to(dev), "logspeed_z": torch.from_numpy(tg["logspeed_z"][sel]).float().to(dev),
            "orient": torch.from_numpy(tg["orient"][sel]).float().to(dev), "geo_z": torch.from_numpy(tg["geo_z"][sel]).float().to(dev)}


@torch.no_grad()
def predict(model, store, idx, kin, cfg, shuffle=False, seed=0, bs=256):
    model.eval(); rng = np.random.default_rng(seed); P = {"motion": [], "orient": [], "geo": [], "clip_feat": []}
    for i in range(0, len(idx), bs):
        b = store.batch(idx[i:i + bs], kin[i:i + bs] if kin is not None else None, cfg["model"].get("use_depth", False), shuffle, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(b)
        for k in P:
            P[k].append(o[k].float().cpu())
    return {k: torch.cat(v).numpy() for k, v in P.items()}


def metrics(P, tg, st, thr=None, refs=None):
    lab = tg["label"]; c = lab >= 0
    p = 1 / (1 + np.exp(-P["motion"][:, 0]))
    if thr is None:                                          # choose on THIS split (only ever called on VAL)
        cand = np.linspace(0.05, 0.95, 91)
        thr = float(cand[np.argmax([f1_score(lab[c], p[c] >= t, average="macro", zero_division=0) for t in cand])])
    yhat = p[c] >= thr
    sp_hat = np.exp(P["motion"][:, 1] * st["logspeed_sd"] + st["logspeed_mu"]) - 0.02
    phi_hat = np.arctan2(P["orient"][:, 1], P["orient"][:, 0]) / 2
    oerr = np.degrees(np.abs(axial(phi_hat - tg["phi"])))
    r_hat = np.exp(P["geo"][:, 0] * st["logrange_sd"] + st["logrange_mu"]); e_hat = P["geo"][:, 1] * st["elev_sd"] + st["elev_mu"]
    m = {"motion_threshold": thr, "n_refs": int(len(lab)), "n_certain": int(c.sum()), "n_moving": int((lab == 1).sum()), "n_stationary": int((lab == 0).sum()),
         "motion_macroF1": float(f1_score(lab[c], yhat, average="macro", zero_division=0)), "motion_balanced_acc": float(balanced_accuracy_score(lab[c], yhat)),
         "motion_auroc": float(roc_auc_score(lab[c], p[c])) if len(set(lab[c])) > 1 else float("nan"),
         "speed_MAE_BL_s": float(np.mean(np.abs(sp_hat - tg["speed"]))), "speed_spearman": float(spearmanr(sp_hat, tg["speed"])[0]),
         "orient_axial_err_mean_deg": float(oerr.mean()), "orient_axial_err_median_deg": float(np.median(oerr)),
         "range_median_abs_rel_err_pct": float(np.median(np.abs(r_hat / tg["range"] - 1)) * 100), "elev_MAE_deg": float(np.mean(np.abs(e_hat - tg["elev"])))}
    if refs is not None:                                    # temporal consistency between consecutive refs (0.5 s apart)
        d_hat, d_gt = [], []
        for i in range(1, len(refs)):
            if refs[i][0] == refs[i - 1][0]:
                d_hat.append(abs(sp_hat[i] - sp_hat[i - 1])); d_gt.append(abs(tg["speed"][i] - tg["speed"][i - 1]))
        m["speed_delta_pred_over_gt"] = float(np.mean(d_hat) / max(np.mean(d_gt), 1e-9)) if d_hat else float("nan")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--protocol", default="B", choices=["A", "B"]); ap.add_argument("--exp-id", required=True)
    ap.add_argument("--init", default=None); ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true"); ap.add_argument("--split", default="val")
    a = ap.parse_args()
    cfg = load_config(ROOT / a.config, parse_overrides(a.opts))
    dev = "cuda"; set_seed(a.seed)
    run = ROOT / "runs/v2" / a.exp_id; ck = ROOT / "checkpoints/v2" / a.exp_id; res = ROOT / "results/v2" / a.exp_id
    for d in (run, ck, res):
        d.mkdir(parents=True, exist_ok=True)
    store = WildBoxStore(ROOT, dev, load_ground=cfg["stage"] == "ssl")
    keys, vsplit = protocol_keys(store, ROOT, a.protocol)
    gsplit = ground_video_splits(ROOT)
    # ---- leakage guards (abort on failure)
    vid = {s: {store.video_of[k] for k in keys[s]} for s in keys}
    assert not (vid["train"] & vid["val"]) and not (vid["train"] & vid["test"]) and not (vid["val"] & vid["test"]), "video leakage"
    if a.protocol == "B":
        gm = json.load(open(ROOT / "datasets/manifests/wildbox_group_splits.json"))["video_group"]
        grp = {s: {gm[v] for v in vid[s]} for s in vid}
        assert not (grp["train"] & grp["val"]) and not (grp["train"] & grp["test"]) and not (grp["val"] & grp["test"]), "group leakage"
    st = store.fit_stats(keys["train"])
    T, step = cfg["clip"]["T"], cfg["clip"]["step"]
    mcfg = dict(cfg["model"]); model = RhinoViTV2(**mcfg).to(dev)
    init_rep = None
    if a.init:
        sd = torch.load(a.init, map_location="cpu", weights_only=False)["model"]
        own = model.state_dict()
        ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        r = model.load_state_dict(ok, strict=False)
        init_rep = {"init": a.init, "loaded": len(ok), "missing(new)": list(r.missing_keys), "skipped_shape_or_absent": [k for k in sd if k not in ok]}
    meta = {"exp_id": a.exp_id, "seed": a.seed, "protocol": a.protocol, "config": cfg, "stats_fitted_on_train": st, "init": init_rep,
            "n_tracks": {s: len(v) for s, v in keys.items()}, "videos": {s: sorted(v) for s, v in vid.items()},
            "params": sum(p.numel() for p in model.parameters()), "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            **provenance(" ".join(sys.argv))}
    kin_mode = None
    if mcfg.get("kin"):
        kin_mode = cfg["clip"].get("cam") if "cam" in mcfg["kin"] else None
    use_depth = mcfg.get("use_depth", False)

    def idx_kin(split, every, offset=0):
        refs = store.refs(keys[split], every, offset)
        idx = store.clip_rows(refs, T, step)
        kin = store.kin_features(idx, kin_mode) if mcfg.get("kin") else None
        return refs, idx, kin

    if a.eval_only:
        if a.split == "test":
            assert FROZEN.exists(), "test evaluation requires outputs/v2/V2_CONFIG_FROZEN.json"
        model.load_state_dict(torch.load(ck / "best.pth", map_location="cpu", weights_only=False)["model"])
        thr = json.load(open(res / "metrics_val.json"))["motion_threshold"]
        refs, idx, kin = idx_kin(a.split, 5)
        tg = store.targets(refs)
        P = predict(model, store, idx, kin, cfg)
        m = metrics(P, tg, st, thr, refs)
        if mcfg.get("use_temporal", True) and T > 1:
            m["order_perturbed"] = metrics(predict(model, store, idx, kin, cfg, shuffle=True, seed=a.seed), tg, st, thr, refs)
        json.dump(m, open(res / f"metrics_{a.split}.json", "w"), indent=1)
        np.savez(res / f"pred_{a.split}.npz", **P, **{k: v for k, v in tg.items()})
        print(json.dumps(m, indent=1)); return

    log = open(run / "log.csv", "a", newline=""); W = None
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["train"]["lr"], weight_decay=cfg["train"]["wd"])
    rng = np.random.default_rng(a.seed)
    t0 = time.time(); start = 0; best = float("inf"); bad = 0
    if a.resume and (ck / "last.pth").exists():
        s = torch.load(ck / "last.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); start = s["epoch"] + 1; best = s["best"]; bad = s["bad"]
    accum = cfg["train"].get("accum", 1)

    if cfg["stage"] == "ssl":
        _, wb_idx, _ = idx_kin("train", 2)
        g_tr = store.ground_refs(gsplit, "train", T, 1, every=2) if cfg["ssl"].get("use_ground", True) else []
        _, wb_val, _ = idx_kin("val", 5)
        g_val = store.ground_refs(gsplit, "val", T, 1, every=5)
        meta.update({"ssl_train_clips": {"wildbox": int(len(wb_idx)), "ground": len(g_tr)}, "ssl_val_clips": {"wildbox": int(len(wb_val)), "ground": len(g_val)}})
        json.dump(meta, open(run / "config.json", "w"), indent=1, default=str)
        steps, bs, ev = cfg["train"]["steps"], cfg["train"]["batch"], cfg["train"]["eval_every"]
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["train"]["lr"], total_steps=steps, pct_start=0.05)
        kdim = (3 + (5 if "cam" in (mcfg.get("kin") or "") else 0)) if mcfg.get("kin") else 0

        def add_zero_kin(b):
            if kdim:
                b["kin"] = torch.zeros(*b["vis"].shape[:2], kdim, device=dev)
            if use_depth and "depth" not in b:
                b["depth"] = torch.zeros(*b["vis"].shape[:2], 20, device=dev); b["depth_valid"] = torch.zeros(*b["vis"].shape[:2], 20, dtype=torch.bool, device=dev)
            return b

        def ssl_eval():
            model.eval(); out = {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for name, src in (("wildbox_val", wb_val), ("ground_val", g_val)):
                    if len(src) == 0:
                        continue
                    r2 = np.random.default_rng(0); L, Bc, Bi, sd_p, sd_t = [], [], [], [], []
                    for i in range(0, len(src), 128):
                        chunk = np.array(src[i:i + 128])
                        b = add_zero_kin(store.batch(chunk, None, use_depth) if name.startswith("wildbox") else store.ground_batch(chunk))
                        mk = make_ssl_mask(len(chunk), T, r2)
                        loss, o, tgt, m = ssl_step(model, b, mk, dev)
                        bl = ssl_baselines(tgt, m)
                        L.append(loss.item()); Bc.append(bl["copy_nearest"]); Bi.append(bl["linear_interp"])
                        pr = o["ssl_pred"].float()[m].mean(1)                   # [n_masked, 384]
                        sd_p.append(pr.std(0).mean().item()); sd_t.append(tgt[m].mean(1).std(0).mean().item())
                    out[name] = {"loss": float(np.mean(L)), "copy_nearest": float(np.mean(Bc)), "linear_interp": float(np.mean(Bi)),
                                 "pred_feature_std": float(np.mean(sd_p)), "target_feature_std": float(np.mean(sd_t))}
            model.train(); return out

        model.train(); stepi = 0
        while stepi < steps:
            use_g = len(g_tr) > 0 and rng.random() < cfg["ssl"].get("p_ground", 0.25)
            if use_g:
                chunk = np.array([g_tr[i] for i in rng.integers(0, len(g_tr), bs)]); b = store.ground_batch(chunk)
            else:
                chunk = wb_idx[rng.integers(0, len(wb_idx), bs)]; b = store.batch(chunk, None, use_depth)
            b = add_zero_kin(b)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _, _, _ = ssl_step(model, b, make_ssl_mask(bs, T, rng, cfg["ssl"].get("mask_ratio", 0.5)), dev)
            (loss / accum).backward()
            if (stepi + 1) % accum == 0:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(gn):
                    raise RuntimeError("non-finite gradient")
                opt.step(); opt.zero_grad(set_to_none=True)
            sched.step(); stepi += 1
            if stepi % ev == 0 or stepi == steps or (a.max_steps and stepi >= a.max_steps):
                e = ssl_eval()
                row = {"step": stepi, "train_loss": loss.item(), "lr": sched.get_last_lr()[0], "elapsed_s": time.time() - t0,
                       "peak_mem_MB": torch.cuda.max_memory_allocated() / 2 ** 20, **{f"{n}_{k}": v for n, d in e.items() for k, v in d.items()}}
                if W is None:
                    W = csv.DictWriter(log, fieldnames=list(row)); W.writeheader()
                W.writerow(row); log.flush(); print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
                vl = e["wildbox_val"]["loss"]
                if vl < best:
                    best = vl; torch.save({"model": model.state_dict(), "step": stepi, "val": e, "config": cfg, "seed": a.seed}, ck / "best.pth")
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": stepi, "best": best, "bad": 0}, ck / "last.pth")
            if a.max_steps and stepi >= a.max_steps:
                break
        json.dump({"best_wildbox_val_ssl_loss": best, "train_time_s": time.time() - t0, "final": e}, open(res / "summary.json", "w"), indent=1)
        return

    # ------------------------------------------------------------------ supervised
    vrefs, vidx, vkin = idx_kin("val", 5)
    vtg = store.targets(vrefs)
    tr_all = {}
    for off in range(5):
        refs, idx, kin = idx_kin("train", 5, off)
        tr_all[off] = (idx, kin, store.targets(refs))
    meta["n_refs"] = {"train_total": int(sum(len(v[0]) for v in tr_all.values())), "val": int(len(vidx))}
    meta["train_label_counts"] = {str(k): int(v) for k, v in zip(*np.unique(np.concatenate([v[2]["label"] for v in tr_all.values()]), return_counts=True))}
    json.dump(meta, open(run / "config.json", "w"), indent=1, default=str)
    E, bs, w = cfg["train"]["epochs"], cfg["train"]["batch"], cfg["train"].get("loss_w", {})
    shuffle_train = cfg["clip"].get("shuffle_order", False)
    n_per_epoch = len(tr_all[0][0])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["train"]["lr"], total_steps=E * ((n_per_epoch + bs - 1) // bs), pct_start=0.1)
    for _ in range(start * ((n_per_epoch + bs - 1) // bs)):
        sched.step()
    for ep in range(start, E):
        model.train(); idx, kin, tg = tr_all[ep % 5]; perm = rng.permutation(len(idx)); tl = []; nb = 0
        torch.cuda.reset_peak_memory_stats()
        for i in range(0, len(perm), bs):
            sel = perm[i:i + bs]
            b = store.batch(idx[sel], kin[sel] if kin is not None else None, use_depth, shuffle_train, rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(b)
            loss, parts = sup_losses(out, to_t(tg, sel, dev), w)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            (loss / accum).backward(); nb += 1
            if nb % accum == 0:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(gn):
                    raise RuntimeError("non-finite gradient")
                opt.step(); opt.zero_grad(set_to_none=True)
            sched.step(); tl.append(loss.item())
            if a.max_steps and nb >= a.max_steps:
                break
        # validation (no gradient)
        model.eval(); vl = []
        with torch.no_grad():
            for i in range(0, len(vidx), 256):
                sel = np.arange(i, min(i + 256, len(vidx)))
                b = store.batch(vidx[sel], vkin[sel] if vkin is not None else None, use_depth, shuffle_train, np.random.default_rng(0))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(b)
                vl.append(sup_losses(o, to_t(vtg, sel, dev), w)[0].item() * len(sel))
        vloss = float(np.sum(vl) / len(vidx))
        alpha = float(model.alpha.item()) if use_depth else None
        row = {"epoch": ep, "train_loss": float(np.mean(tl)), "val_loss": vloss, "lr": sched.get_last_lr()[0], "alpha": alpha,
               "elapsed_s": time.time() - t0, "peak_mem_MB": torch.cuda.max_memory_allocated() / 2 ** 20, **{f"last_batch_{k}": v for k, v in parts.items()}}
        if W is None:
            W = csv.DictWriter(log, fieldnames=list(row)); W.writeheader()
        W.writerow(row); log.flush(); print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        if vloss < best:
            best, bad = vloss, 0
            torch.save({"model": model.state_dict(), "epoch": ep, "val_loss": vloss, "config": cfg, "seed": a.seed}, ck / "best.pth")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best, "bad": bad}, ck / "last.pth")
        if a.max_steps or bad >= cfg["train"]["patience"]:
            break
    model.load_state_dict(torch.load(ck / "best.pth", map_location="cpu", weights_only=False)["model"])
    P = predict(model, store, vidx, vkin, cfg)
    m = metrics(P, vtg, st, None, vrefs)                       # threshold selected on VALIDATION
    if mcfg.get("use_temporal", True) and T > 1:
        m["order_perturbed"] = metrics(predict(model, store, vidx, vkin, cfg, shuffle=True, seed=a.seed), vtg, st, m["motion_threshold"], vrefs)
    m.update({"train_time_s": time.time() - t0, "best_val_loss": best})
    json.dump(m, open(res / "metrics_val.json", "w"), indent=1)
    np.savez(res / "pred_val.npz", **P, **{k: v for k, v in vtg.items()})
    print("VAL", json.dumps(m))


if __name__ == "__main__":
    main()
