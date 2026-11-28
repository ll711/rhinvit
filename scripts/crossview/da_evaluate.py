"""OPTIONAL domain-adaptation experiment - evaluation on DA-test (flight days / videos never used for DA training,
checkpoint selection or thresholds). Reported SEPARATELY from the zero-shot main study.

Conditions on the SAME DA-test crops:
  ZS      : locked round-2 runs, zero-shot, Unknown tau from close-range VALIDATION (as in the main study)
  ZS+cal  : same weights, tau re-estimated on DA-val (threshold-only adaptation)
  DA      : domain-adapted runs (domain_adapt.py), tau from DA-val
Also: DA runs on the close-range TEST split (forgetting check), and a cluster bootstrap over DA-test videos for
DA - ZS (seed-paired means) per starting model.

  python scripts/crossview/da_evaluate.py --models D E
"""
import argparse, json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/crossview"))

import numpy as np
import torch

from evaluate import coarse, load_model, predict, summarise
from src.crossview.labels import FINE, FINE_TO_COARSE

F2C = np.array(FINE_TO_COARSE); CACHE = ROOT / "cache/crossview"; RES = ROOT / "results/crossview"; OUT = RES / "da"
SEEDS = [42, 123, 2026]; RNG = np.random.default_rng(2026); NB = 2000
KEYS = ["coarse_balanced_accuracy", "rhino_recall", "rhino_precision", "other_animal_as_rhino_rate", "background_as_rhino_rate",
        "unknown_rejection_rate", "rhino_recall_with_unknown_as_miss", "fine_accuracy", "fine_macroF1_present_classes"]


def tau_from(pf, y):
    c = pf.argmax(1) == y
    return float(np.percentile(pf.max(1)[c], 5)) if c.any() else 0.0


def per_species(pf, y, tau):
    yh = pf.argmax(1); unk = pf.max(1) < tau; out = {}
    for c in sorted(set(y)):
        m = y == c
        out[FINE[c]] = {"n": int(m.sum()), "fine_recall": float((yh[m] == c).mean()), "accepted_fine_recall": float(((yh == c) & ~unk)[m].mean())}
    return out


def clu_stats(pf, y, vids, uv):
    yc = F2C[y]; ych = coarse(pf).argmax(1); n = len(uv)
    R = np.zeros((n, 3, 3))
    idx = np.searchsorted(uv, vids)
    np.add.at(R, (idx, yc, ych), 1)
    return R


def mets(C):
    tot = C.sum(-1); corr = np.diagonal(C, axis1=-2, axis2=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = corr / tot; present = tot > 0
        bal = np.nansum(np.where(present, rec, 0), -1) / present.sum(-1)
        return {"coarse_balanced_accuracy": bal, "rhino_recall": rec[..., 0]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", default=["D", "E"]); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    te = pickle.load(open(CACHE / "da_test.pkl", "rb")); va = pickle.load(open(CACHE / "da_val.pkl", "rb"))
    close = pickle.load(open(CACHE / "close_test.pkl", "rb"))
    y = np.array([s["label"] for s in te]); yv = np.array([s["label"] for s in va]); yclose = np.array([s["label"] for s in close])
    meta = [{k: v for k, v in s.items() if k not in ("rgb", "depth", "kpts")} for s in te]
    vids = np.array([s["video"] for s in te]); uv = np.unique(vids)
    W = np.stack([np.bincount(RNG.integers(0, len(uv), len(uv)), minlength=len(uv)) for _ in range(NB)]).astype(float)
    R = {"n_test": len(te), "test_videos": int(len(uv)), "counts": {FINE[c]: int((y == c).sum()) for c in sorted(set(y))}, "runs": {}, "bootstrap": {}}
    CC = {}
    for M in a.models:
        for s in SEEDS:
            zs, da = f"r2_{M}_s{s}", f"da_r2_{M}_s{s}"
            for cond, run in (("ZS", zs), ("DA", da)):
                model, cfg = load_model(run)
                pf = predict(model, cfg, te); np.savez_compressed(OUT / f"pred_{cond}_{run}.npz", probs=pf.astype(np.float32), labels=y)
                if cond == "ZS":
                    tau_close = json.load(open(RES / run / "metrics_val.json"))["unknown_threshold"]
                    tau_cal = tau_from(predict(model, cfg, va), yv)
                    for c2, t in (("ZS", tau_close), ("ZS+cal", tau_cal)):
                        m = summarise(pf, y, t, meta); m["per_species"] = per_species(pf, y, t)
                        R["runs"][f"{c2}|{zs}"] = m
                    CC[("ZS", M, s)] = clu_stats(pf, y, vids, uv)
                else:
                    tau_da = json.load(open(RES / run / "metrics_val.json"))["unknown_threshold"]
                    m = summarise(pf, y, tau_da, meta); m["per_species"] = per_species(pf, y, tau_da)
                    R["runs"][f"DA|{da}"] = m
                    CC[("DA", M, s)] = clu_stats(pf, y, vids, uv)
                    pc = predict(model, cfg, close)
                    R["runs"][f"DA_close_test|{da}"] = summarise(pc, yclose, tau_da, None)
                print(cond, run, {k: round(R["runs"][f"{cond}|{run}"][k], 4) for k in ("coarse_balanced_accuracy", "rhino_recall", "rhino_precision", "other_animal_as_rhino_rate")}, flush=True)
                del model; torch.cuda.empty_cache()
        for key in ("coarse_balanced_accuracy", "rhino_recall"):
            pt = np.mean([mets(CC[("DA", M, s)].sum(0))[key] - mets(CC[("ZS", M, s)].sum(0))[key] for s in SEEDS])
            bs = np.mean([mets(np.einsum("bk,kij->bij", W, CC[("DA", M, s)]))[key] - mets(np.einsum("bk,kij->bij", W, CC[("ZS", M, s)]))[key] for s in SEEDS], 0)
            R["bootstrap"][f"{M}:{key}"] = {"DA_minus_ZS": float(pt), "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}
    agg = {}
    for cond in ("ZS", "ZS+cal", "DA", "DA_close_test"):
        for M in a.models:
            runs = [R["runs"][k] for k in R["runs"] if k.split("|")[0] == cond and k.split("|")[1].split("_")[-2] == M]
            if runs:
                agg[f"{cond}|{M}"] = {k: [float(np.mean([r[k] for r in runs if r[k] is not None])), float(np.std([r[k] for r in runs if r[k] is not None], ddof=1))]
                                      for k in KEYS if any(r[k] is not None for r in runs)}
                if cond != "DA_close_test":
                    agg[f"{cond}|{M}"]["per_species_fine_recall"] = {c: float(np.mean([r["per_species"][c]["fine_recall"] for r in runs])) for c in runs[0]["per_species"]}
    R["mean_sd"] = agg
    json.dump(R, open(OUT / "da_metrics.json", "w"), indent=1)
    for k, v in agg.items():
        print(k, {kk: (f"{vv[0]:.3f}±{vv[1]:.3f}" if isinstance(vv, list) else {c: round(x, 3) for c, x in vv.items()}) for kk, vv in v.items()})
    print(json.dumps(R["bootstrap"], indent=1))


if __name__ == "__main__":
    main()
