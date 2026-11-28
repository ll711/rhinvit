"""Decision-level metrics of the END-TO-END drone pipeline (OWLv2 detections -> locked classifier),
for every locked run (zero-shot; nothing is tuned on WildBox). Complements the ranking metrics
(mAP) of drone_pipeline.py with what the rendered videos actually show:

  * detections at the a-priori operating threshold 0.2 are matched class-agnostically to WildBox GT
    boxes (greedy by detector score, IoU >= 0.5)
  * each detection gets the classifier's label: fine argmax, or 'Unknown' when max-prob < the run's
    VALIDATION threshold (abstention)
  * per species S: precision = TP / #detections labelled S, recall = TP / #GT boxes of S, where
    TP = detection labelled S matched to a GT box of species S
  * coarse 'rhino' decision (sum of fine probabilities) reported the same way
Same frame subset as drone_pipeline --part detect (every 20th annotated frame per segment).
OWLv2 and Depth Anything V2 run once per frame; all locked runs classify the same crops.

  python scripts/crossview/drone_decision.py [--every 20]
"""
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/crossview"))

import cv2
import numpy as np
import torch

from drone_pipeline import OP_THR, WB, wb_frames
from evaluate import FROZEN, load_model
from prepare import Depth, Owl, base_crop, encode
from src.crossview.data import CropDataset
from src.crossview.labels import FINE, FINE_TO_COARSE, WILDBOX_MAP
from src.crossview.rounds import SHARED, letter

F2C = np.array(FINE_TO_COARSE)
SPECIES = ["Rhinoceros", "Elephant", "Zebra", "Antelope", "Giraffe"]


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0); u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--every", type=int, default=20); a = ap.parse_args()
    fr = json.load(open(FROZEN)); exps = fr["experiments"]
    models = {e: load_model(e) for e in exps}
    tau = {e: json.load(open(ROOT / "results/crossview" / e / "metrics_val.json"))["unknown_threshold"] for e in exps}
    dc = models[exps[0]][0].data_config
    ds = {False: CropDataset([], False, "base", False, False, dc["mean"], dc["std"]), True: CropDataset([], False, "base", True, False, dc["mean"], dc["std"])}
    frames = wb_frames(); by_seg = defaultdict(list)
    for fp in frames:
        by_seg[fp.rsplit("/", 1)[0]].append(fp)
    sel = [fp for s, fps in sorted(by_seg.items()) for fp in sorted(fps)[::a.every]]
    owl = Owl(); depth = Depth()
    n_gt = defaultdict(int); det_gt = []          # per detection: GT species (or None)
    probs = {e: [] for e in exps}
    t0 = time.time()
    for k, fp in enumerate(sel):
        rgb = cv2.cvtColor(cv2.imread(str(WB / fp)), cv2.COLOR_BGR2RGB)
        dets = owl(rgb, thr=OP_THR); gts = frames[fp]
        for g in gts:
            n_gt[WILDBOX_MAP[g["species"]]] += 1
        used, match = set(), [None] * len(dets)
        for i in sorted(range(len(dets)), key=lambda i: -dets[i][4]):
            best, bj = 0.0, -1
            for j, g in enumerate(gts):
                if j not in used:
                    v = iou(dets[i][:4], g["bbox"])
                    if v > best:
                        best, bj = v, j
            if best >= 0.5:
                used.add(bj); match[i] = WILDBOX_MAP[gts[bj]["species"]]
        det_gt += match
        if not dets:
            continue
        dep = depth(rgb); items = {False: [], True: []}
        for d in dets:
            r, dd, vv, _ = base_crop(rgb, dep, d[:4]); jr, jd = encode(r, dd, vv)
            for flag in (False, True):
                ds[flag].s = [{"rgb": jr, "depth": jd, "label": 0}]; items[flag].append(ds[flag][0])
        batch = {flag: (torch.stack([i["img"] for i in items[flag]]).cuda(), torch.stack([i["depth"] for i in items[flag]]).cuda(),
                        torch.stack([i["depth_valid"] for i in items[flag]]).cuda()) for flag in (False, True)}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for e, (m, cfg) in models.items():
                x, d_, v_ = batch[cfg["depth"]]
                o = m(x, d_, v_) if cfg["depth"] else m(x)
                probs[e].append(torch.softmax(o["species"].float(), -1).cpu().numpy())
        if k % 100 == 0:
            print(f"{k}/{len(sel)} frames, {len(det_gt)} detections, {time.time() - t0:.0f}s", flush=True)
    gt_sp = np.array([g if g is not None else "" for g in det_gt]); matched = gt_sp != ""
    out = {"n_frames": len(sel), "operating_threshold": OP_THR, "n_detections": int(len(det_gt)), "n_matched_detections": int(matched.sum()),
           "n_gt_by_species": dict(n_gt), "detector_recall_ceiling_by_species": {s: float((gt_sp == s).sum() / n_gt[s]) for s in n_gt}, "runs": {}}
    for e in exps:
        P = np.concatenate(probs[e]); yh = P.argmax(1); unk = P.max(1) < tau[e]
        lab = np.array([FINE[i] for i in yh]); lab_u = np.where(unk, "Unknown", lab)
        pc = np.zeros((len(P), 3)); np.add.at(pc.T, F2C, P.T); coarse_rhino = pc.argmax(1) == 0
        r = {"unknown_threshold": tau[e], "unknown_rate_all_detections": float(unk.mean())}
        for mode, L in (("with_unknown", lab_u), ("argmax_only", lab)):
            r[mode] = {}
            for s in SPECIES:
                tp = int(((L == s) & (gt_sp == s)).sum()); npred = int((L == s).sum())
                r[mode][s] = {"precision": tp / npred if npred else None, "recall": tp / n_gt[s] if n_gt[s] else None, "tp": tp, "n_pred": npred, "n_gt": int(n_gt[s])}
        rh = gt_sp == "Rhinoceros"; nr = matched & ~rh
        r["matched_rhino_label_distribution"] = {k_: float((lab_u[rh] == k_).mean()) for k_ in sorted(set(lab_u[rh]))} if rh.any() else {}
        r["coarse_rhino"] = {"precision": float((rh & coarse_rhino).sum() / max(1, coarse_rhino.sum())), "recall": float((rh & coarse_rhino).sum() / n_gt["Rhinoceros"]),
                             "matched_nonrhino_animals_called_rhino": float(coarse_rhino[nr].mean()) if nr.any() else None,
                             "unmatched_detections_called_rhino": float(coarse_rhino[~matched].mean()) if (~matched).any() else None}
        out["runs"][e] = r
        print(e, {s: (round(r["with_unknown"][s]["precision"] or 0, 3), round(r["with_unknown"][s]["recall"] or 0, 3)) for s in SPECIES}, "coarse rhino", {k_: round(v, 3) for k_, v in r["coarse_rhino"].items() if v is not None}, flush=True)
    agg = {}
    for Lt in "ABCDE":
        es = [x for x in exps if letter(x) == Lt]
        agg[Lt] = {f"{s}_{q}": [float(np.mean([out["runs"][x]["with_unknown"][s][q] for x in es if out["runs"][x]["with_unknown"][s][q] is not None])),
                                float(np.std([out["runs"][x]["with_unknown"][s][q] for x in es if out["runs"][x]["with_unknown"][s][q] is not None], ddof=1))]
                   for s in SPECIES for q in ("precision", "recall")}
        agg[Lt].update({f"coarse_rhino_{q}": [float(np.mean([out["runs"][x]["coarse_rhino"][q] for x in es])), float(np.std([out["runs"][x]["coarse_rhino"][q] for x in es], ddof=1))]
                        for q in ("precision", "recall", "matched_nonrhino_animals_called_rhino")})
    out["mean_sd_by_model"] = agg
    p = SHARED / "drone_pipeline/decision_metrics_all_runs.json"; p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w"), indent=1); print("saved", p, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
