"""Evaluate locked cross-view models on the close-range TEST split and the drone (WildBox) zero-shot
TEST set (GT boxes). Refuses to run unless outputs/crossview/CONFIG_FROZEN.json exists. The Unknown
threshold of every model comes from its own VALIDATION run (results/crossview/<exp>/metrics_val.json).

  python scripts/crossview/evaluate.py --split close_test|drone_test [--exp-ids ...]
"""
import argparse, json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from scripts_v2_helpers import best_ckpt
from src.crossview.data import CropDataset
from src.crossview.labels import COARSE, FINE, FINE_TO_COARSE
from src.crossview.model import build_species_model
from src.crossview.rounds import FROZEN, SHARED

F2C = np.array(FINE_TO_COARSE)


def load_model(exp):
    ck = torch.load(ROOT / "checkpoints/crossview" / exp / "best.pth", map_location="cpu", weights_only=False)
    m, _ = build_species_model(best_ckpt(), ck["cfg"]["depth"])        # model.py-based recognizer
    m.load_state_dict(ck["model"]); return m.cuda().eval(), ck["cfg"]


@torch.no_grad()
def predict(model, cfg, samples, occlude=None, bs=128):
    dc = model.data_config
    ds = CropDataset(samples, False, "base", cfg["depth"], False, dc["mean"], dc["std"], occlude=occlude)
    L = torch.utils.data.DataLoader(ds, bs, shuffle=False, num_workers=6, pin_memory=True)
    P = []
    for b in L:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(b["img"].cuda(non_blocking=True), *((b["depth"].cuda(non_blocking=True), b["depth_valid"].cuda(non_blocking=True)) if cfg["depth"] else ()))
        P.append(torch.softmax(o["species"].float(), -1).cpu())
    return torch.cat(P).numpy()


def coarse(pf):
    pc = np.zeros((len(pf), 3)); np.add.at(pc.T, F2C, pf.T); return pc


def summarise(pf, y, tau, meta=None):
    yc = F2C[y]; pc = coarse(pf); ych = pc.argmax(1); yh = pf.argmax(1)
    unk = pf.max(1) < tau
    nr = yc != 0; oa = yc == 1
    present_c = sorted(set(yc)); present_f = sorted(set(y))
    P, R, F, N = precision_recall_fscore_support(yc, ych, labels=[0, 1, 2], zero_division=0)
    m = {"n": int(len(y)), "counts_coarse": {COARSE[i]: int((yc == i).sum()) for i in range(3)},
         "coarse_accuracy": float((ych == yc).mean()), "coarse_balanced_accuracy": float(balanced_accuracy_score(yc, ych)),
         "coarse_macroF1": float(f1_score(yc, ych, labels=present_c, average="macro", zero_division=0)),
         "coarse_per_class": {COARSE[i]: {"precision": float(P[i]), "recall": float(R[i]), "f1": float(F[i]), "support": int(N[i])} for i in range(3)},
         "rhino_recall": float((ych[yc == 0] == 0).mean()) if (yc == 0).any() else None,
         "rhino_precision": float((yc[ych == 0] == 0).mean()) if (ych == 0).any() else None,
         "false_positive_rate_rhino": float((ych[nr] == 0).mean()) if nr.any() else None,
         "other_animal_as_rhino_rate": float((ych[oa] == 0).mean()) if oa.any() else None,
         "other_animal_as_background_rate": float((ych[oa] == 2).mean()) if oa.any() else None,
         "background_as_rhino_rate": float((ych[yc == 2] == 0).mean()) if (yc == 2).any() else None,
         "unknown_threshold": tau, "unknown_rejection_rate": float(unk.mean()),
         "unknown_rate_by_coarse_class": {COARSE[i]: float(unk[yc == i].mean()) for i in range(3) if (yc == i).any()},
         "rhino_recall_with_unknown_as_miss": float(((ych == 0) & ~unk)[yc == 0].mean()) if (yc == 0).any() else None,
         "accepted_coarse_accuracy": float((ych[~unk] == yc[~unk]).mean()) if (~unk).any() else None,
         "fine_accuracy": float((yh == y).mean()), "fine_macroF1_present_classes": float(f1_score(y, yh, labels=present_f, average="macro", zero_division=0)),
         "fine_balanced_accuracy": float(balanced_accuracy_score(y, yh)),
         "confusion_coarse": confusion_matrix(yc, ych, labels=[0, 1, 2]).tolist(),
         "confusion_fine": confusion_matrix(y, yh, labels=list(range(len(FINE)))).tolist()}
    if meta is not None:
        px = np.array([s["box_px"] for s in meta]); bins = [0, 64, 128, 256, 1e9]
        m["by_box_px"] = {}
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (px >= lo) & (px < hi)
            for cname, ci in (("rhino", 0), ("other_animal", 1)):
                ss = s & (yc == ci)
                if ss.any():
                    m["by_box_px"][f"{cname}_{int(lo)}-{int(hi) if hi < 1e8 else 'inf'}"] = {"n": int(ss.sum()), "pred_rhino_rate": float((ych[ss] == 0).mean()),
                                                                                         "correct_coarse": float((ych[ss] == ci).mean())}
        spr = np.array([s.get("species_raw", "") for s in meta]); src = np.array([s["src"] for s in meta])
        m["by_species_raw"] = {k: {"n": int((spr == k).sum()), "pred_coarse": {COARSE[i]: float((ych[spr == k] == i).mean()) for i in range(3)},
                                   "fine_correct": float((yh[spr == k] == y[spr == k]).mean())} for k in sorted(set(spr)) if (spr == k).sum() >= 5}
        m["by_source"] = {k: {"n": int((src == k).sum()), "coarse_acc": float((ych[src == k] == yc[src == k]).mean())} for k in sorted(set(src))}
        nv = np.array([s.get("n_vis_kpts", -1) for s in meta])
        if (nv >= 0).any():
            m["ap10k_by_visible_keypoints"] = {f"{lo}-{hi}": {"n": int(((nv >= lo) & (nv <= hi)).sum()), "coarse_acc": float((ych[(nv >= lo) & (nv <= hi)] == yc[(nv >= lo) & (nv <= hi)]).mean())}
                                               for lo, hi in ((1, 10), (11, 14), (15, 17)) if ((nv >= lo) & (nv <= hi)).any()}
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True, choices=["close_test", "drone_test"])
    ap.add_argument("--exp-ids", nargs="*", default=None); a = ap.parse_args()
    assert FROZEN.exists(), f"freeze the experiment configuration first ({FROZEN})"
    frozen = json.load(open(FROZEN))
    exps = a.exp_ids or frozen["experiments"]
    samples = pickle.load(open(ROOT / "cache/crossview" / ("close_test.pkl" if a.split == "close_test" else "drone_test.pkl"), "rb"))
    y = np.array([s["label"] for s in samples]); meta = [{k: v for k, v in s.items() if k not in ("rgb", "depth", "kpts")} for s in samples]
    out = SHARED / f"eval_{a.split}"; out.mkdir(parents=True, exist_ok=True)
    allm = {}
    for e in exps:
        model, cfg = load_model(e)
        tau = json.load(open(ROOT / "results/crossview" / e / "metrics_val.json"))["unknown_threshold"]
        pf = predict(model, cfg, samples)
        m = summarise(pf, y, tau, meta); allm[e] = m
        np.savez_compressed(out / f"pred_{e}.npz", probs=pf.astype(np.float32), labels=y)
        print(e, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if not isinstance(v, (dict, list))}, flush=True)
        del model; torch.cuda.empty_cache()
    json.dump(allm, open(out / "metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
