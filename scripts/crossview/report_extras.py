"""Post-hoc analysis of the LOCKED models' saved test predictions (no model is changed or selected here):
  * drone slices by box size, WildBox visibility, truncation and camera elevation angle
  * per-video drone results
  * close-test sensitivity: excluding test crops that have a pHash near-duplicate in train/val
  * cluster bootstrap 95 % CIs (close: image/video group; drone: video) for the main run, and
    paired seed-averaged differences of every model vs A
  * confusion-matrix figures and failure montages for the main run

  python scripts/crossview/report_extras.py
"""
import json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/crossview"))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.crossview.labels import COARSE, FINE, FINE_TO_COARSE
from src.crossview.wb_meta import enrich
from src.crossview.rounds import FIG, FROZEN as FROZEN_PATH, PREFIX, SHARED

FROZEN = json.load(open(FROZEN_PATH))
RES = ROOT / "results/crossview"; FIG.mkdir(parents=True, exist_ok=True)
F2C = np.array(FINE_TO_COARSE); LET = ["A", "B", "C", "D", "E"]; SEEDS = [42, 123, 2026]
RNG = np.random.default_rng(2026); NB = 2000


def load(split):
    S = pickle.load(open(ROOT / "cache/crossview" / ("close_test.pkl" if split == "close_test" else "drone_test.pkl"), "rb"))
    P = {e: np.load(SHARED / f"eval_{split}/pred_{e}.npz")["probs"] for e in FROZEN["experiments"]}
    return S, P


def coarse_pred(pf):
    pc = np.zeros((len(pf), 3)); np.add.at(pc.T, F2C, pf.T); return pc.argmax(1)


def rates(yc, ych, m=None):
    m = np.ones(len(yc), bool) if m is None else m
    r = {"n_rhino": int((m & (yc == 0)).sum()), "n_other": int((m & (yc == 1)).sum())}
    r["rhino_recall"] = float((ych[m & (yc == 0)] == 0).mean()) if r["n_rhino"] else None
    r["other_as_rhino"] = float((ych[m & (yc == 1)] == 0).mean()) if r["n_other"] else None
    r["other_correct"] = float((ych[m & (yc == 1)] == 1).mean()) if r["n_other"] else None
    return r


def agg(vals):
    v = [x for x in vals if x is not None]
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "runs": len(v)} if v else None


def slices_drone(S, P):
    nm = enrich(S)
    wb = np.array([s["src"] == "wildbox" for s in S])
    if nm != wb.sum():
        print(f"WARNING: matched {nm} of {wb.sum()} WildBox animal crops; unmatched crops are excluded from metadata slices", flush=True)
    px_err = max(abs(np.sqrt(s["box_wh"][0] * s["box_wh"][1]) - s["box_px"]) for s in S if "box_wh" in s)
    y = np.array([s["label"] for s in S]); yc = F2C[y]
    px = np.array([s["box_px"] for s in S]); vis = np.array([s.get("visibility", np.nan) for s in S])
    tr = np.array([s.get("truncation", np.nan) for s in S]); el = np.array([s["elevation_deg"] if s.get("elevation_deg") is not None else np.nan for s in S])
    defs = {"box_px (sqrt w*h)": [(f"{lo}-{hi if hi < 1e8 else 'inf'}", (px >= lo) & (px < hi)) for lo, hi in ((0, 32), (32, 64), (64, 128), (128, 256), (256, 1e9))],
            "visibility": [("1.0", vis >= 0.999), ("0.75-<1", (vis >= 0.75) & (vis < 0.999)), ("0.5-<0.75", (vis >= 0.5) & (vis < 0.75)), ("<0.5", vis < 0.5)],
            "truncation": [("0", tr <= 0.0), (">0", tr > 0.0)],
            "camera elevation (deg)": [(f"{lo}-{hi}", (el >= lo) & (el < hi + (hi == 90))) for lo, hi in ((0, 30), (30, 50), (50, 70), (70, 90))]}
    out = {"matched_crops": int(nm), "wildbox_animal_crops": int(wb.sum()), "box_px_consistency_max_abs_err": float(px_err), "slices": {}}
    for dim, bins in defs.items():
        out["slices"][dim] = {}
        for name, m in bins:
            m = m & wb
            cell = {"n_rhino": int((m & (yc == 0)).sum()), "n_other": int((m & (yc == 1)).sum())}
            for L in LET:
                rr = [rates(yc, coarse_pred(P[f"{PREFIX}{L}_s{s}"]), m) for s in SEEDS]
                cell[L] = {"rhino_recall": agg([r["rhino_recall"] for r in rr]), "other_as_rhino": agg([r["other_as_rhino"] for r in rr])}
            out["slices"][dim][name] = cell
    vids = sorted({s["video"] for s in S}); vv = np.array([s["video"] for s in S]); spr = np.array([s["species_raw"] for s in S])
    main = FROZEN["main_model_run"]; ych = coarse_pred(P[main]); yh = P[main].argmax(1)
    out["per_video_main_run"] = {v: {"species": sorted(set(spr[(vv == v) & wb])), "n_animal": int(((vv == v) & wb).sum()),
                                     "pred_rhino_rate_animals": float((ych[(vv == v) & wb] == 0).mean()) if ((vv == v) & wb).any() else None,
                                     "fine_correct_animals": float((yh[(vv == v) & wb] == y[(vv == v) & wb]).mean()) if ((vv == v) & wb).any() else None,
                                     "n_background": int(((vv == v) & ~wb).sum()),
                                     "background_as_rhino": float((ych[(vv == v) & ~wb] == 0).mean()) if ((vv == v) & ~wb).any() else None} for v in vids}
    return out


def cluster_counts(clusters, yc, ych):
    u, inv = np.unique(clusters, return_inverse=True)
    C = np.zeros((len(u), 3, 3))
    np.add.at(C, (inv, yc, ych), 1)
    return C                                                   # [cluster, true, pred]


def metrics_from(C):                                           # C [..., 3, 3]
    tot = C.sum(-1); corr = np.diagonal(C, axis1=-2, axis2=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = corr / tot
        present = tot > 0
        bal = np.nansum(np.where(present, rec, 0), -1) / present.sum(-1)
        rr = rec[..., 0]; prec = C[..., 0, 0] / C[..., :, 0].sum(-1)
        oar = C[..., 1, 0] / tot[..., 1]; bar = C[..., 2, 0] / tot[..., 2]
    return {"coarse_balanced_accuracy": bal, "rhino_recall": rr, "rhino_precision": prec, "other_animal_as_rhino": oar, "background_as_rhino": bar}


def bootstrap(S, P, key):
    y = np.array([s["label"] for s in S]); yc = F2C[y]; cl = np.array([s[key] for s in S])
    nclu = len(np.unique(cl))
    W = np.stack([np.bincount(RNG.integers(0, nclu, nclu), minlength=nclu) for _ in range(NB)]).astype(float)   # [NB, nclu]
    CC = {e: cluster_counts(cl, yc, coarse_pred(P[e])) for e in P}
    res = {"clusters": int(nclu), "cluster_key": key, "n_boot": NB}
    main = FROZEN["main_model_run"]
    pt = metrics_from(CC[main].sum(0)); bs = metrics_from(np.einsum("bk,kij->bij", W, CC[main]))
    res["main_run"] = {k: {"point": float(pt[k]), "ci95": [float(np.nanpercentile(bs[k], 2.5)), float(np.nanpercentile(bs[k], 97.5))]} for k in pt}
    seedavg = lambda L, Wt: {k: np.mean([metrics_from(np.einsum("bk,kij->bij", Wt, CC[f"{PREFIX}{L}_s{s}"]) if Wt.ndim == 2 else CC[f"{PREFIX}{L}_s{s}"].sum(0))[k] for s in SEEDS], 0) for k in pt}
    base_pt = seedavg("A", np.ones(0)); base_bs = seedavg("A", W)
    res["diff_vs_A_seed_mean"] = {}
    for L in LET[1:]:
        lp = seedavg(L, np.ones(0)); lb = seedavg(L, W)
        res["diff_vs_A_seed_mean"][L] = {k: {"point": float(lp[k] - base_pt[k]), "ci95": [float(np.nanpercentile(lb[k] - base_bs[k], 2.5)), float(np.nanpercentile(lb[k] - base_bs[k], 97.5))]} for k in pt}
    return res


def near_dup_sensitivity(S, P):
    d = json.load(open(ROOT / "datasets/manifests_crossview/duplicate_audit.json"))
    bad = set()
    for p in d["cross_pairs"]:
        for a, b in ((p["a"], p["b"]), (p["b"], p["a"])):
            if a[0] == "test" and b[0] in ("train", "val"):
                bad.add(a[2])
    keep = np.array([s["group"] not in bad for s in S])
    y = np.array([s["label"] for s in S]); yc = F2C[y]
    out = {"test_groups_excluded": len(bad), "test_crops_excluded": int((~keep).sum()), "per_letter": {}}
    for L in LET:
        full = [metrics_from(cluster_counts(np.zeros(len(S)), yc, coarse_pred(P[f"{PREFIX}{L}_s{s}"])).sum(0)) for s in SEEDS]
        red = [metrics_from(cluster_counts(np.zeros(keep.sum()), yc[keep], coarse_pred(P[f"{PREFIX}{L}_s{s}"][keep])).sum(0)) for s in SEEDS]
        out["per_letter"][L] = {k: {"all": float(np.mean([f[k] for f in full])), "excluding_near_dups": float(np.mean([r[k] for r in red]))}
                                for k in ("coarse_balanced_accuracy", "rhino_recall", "rhino_precision", "other_animal_as_rhino")}
    return out


def plot_cm(cm, labels_true, labels_pred, title, path):
    cm = np.asarray(cm, float); rs = cm.sum(1, keepdims=True); nrm = np.divide(cm, rs, out=np.zeros_like(cm), where=rs > 0)
    fig, ax = plt.subplots(figsize=(0.55 * len(labels_pred) + 3, 0.45 * len(labels_true) + 2), dpi=150)
    ax.imshow(nrm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, f"{nrm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=6, color="white" if nrm[i, j] > 0.5 else "#222")
    ax.set_xticks(range(len(labels_pred))); ax.set_xticklabels(labels_pred, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels_true))); ax.set_yticklabels(labels_true, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth"); ax.set_title(title, fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def montage(S, idx, P, title_fn, path, n=16):
    tiles = []
    for i in idx[:n]:
        im = cv2.imdecode(np.frombuffer(S[i]["rgb"], np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im, (180, 180)); bar = np.full((34, 180, 3), 255, np.uint8)
        for k, t in enumerate(title_fn(i)):
            cv2.putText(bar, t, (3, 13 + 15 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, im]))
    if not tiles:
        return 0
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)]
    cv2.imwrite(str(path), np.vstack(rows)); return len(idx[:n])


def failures(S, P, split):
    main = FROZEN["main_model_run"]; pf = P[main]; y = np.array([s["label"] for s in S]); yc = F2C[y]; ych = coarse_pred(pf); yh = pf.argmax(1)
    tau = json.load(open(RES / main / "metrics_val.json"))["unknown_threshold"]
    tf = lambda i: [f"GT {FINE[y[i]]} ({S[i].get('species_raw', '')})", f"Pred {FINE[yh[i]]} {pf[i].max():.2f}" + (" Unknown" if pf[i].max() < tau else "")]
    out = {}
    for name, m in (("rhino_missed", (yc == 0) & (ych != 0)), ("false_rhino_other_animal", (yc == 1) & (ych == 0)), ("false_rhino_background", (yc == 2) & (ych == 0))):
        idx = np.where(m)[0]; RNG.shuffle(idx)
        k = montage(S, idx, P, tf, FIG / f"failures_{split}_{name}_{main}.jpg")
        out[name] = {"n": int(m.sum()), "shown": k, "examples": [{"group": S[i]["group"], "file_path": S[i].get("file_path"), "gt": FINE[y[i]], "pred": FINE[yh[i]],
                                                                    "p_max": round(float(pf[i].max()), 3), "box_px": round(float(S[i]["box_px"]), 1)} for i in idx[:16]]}
    return out


def main():
    R = {"main_model_run": FROZEN["main_model_run"]}
    Sc, Pc = load("close_test"); Sd, Pd = load("drone_test")
    R["drone_slices"] = slices_drone(Sd, Pd)
    R["bootstrap_close_test"] = bootstrap(Sc, Pc, "group")
    R["bootstrap_drone_test"] = bootstrap(Sd, Pd, "video")
    R["close_test_near_duplicate_sensitivity"] = near_dup_sensitivity(Sc, Pc)
    R["failures_close_test"] = failures(Sc, Pc, "close_test"); R["failures_drone_test"] = failures(Sd, Pd, "drone_test")
    main = FROZEN["main_model_run"]
    for split in ("close_test", "drone_test"):
        M = json.load(open(SHARED / f"eval_{split}/metrics.json"))[main]
        cf = np.array(M["confusion_fine"]); rows = [i for i in range(len(FINE)) if cf[i].sum() > 0]
        plot_cm(cf[rows], [FINE[i] for i in rows], FINE, f"{split} - fine species - {main} (row-normalised)", FIG / f"confusion_fine_{split}_{main}.png")
        plot_cm(M["confusion_coarse"], COARSE, COARSE, f"{split} - coarse - {main} (row-normalised)", FIG / f"confusion_coarse_{split}_{main}.png")
    json.dump(R, open(SHARED / "report_extras.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k.startswith("bootstrap") or k == "close_test_near_duplicate_sensitivity"}, indent=1))
    print(json.dumps(R["drone_slices"]["slices"], indent=0)[:6000])


if __name__ == "__main__":
    main()
