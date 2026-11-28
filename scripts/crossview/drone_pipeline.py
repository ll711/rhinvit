"""Drone-video inference with a LOCKED close-range model (zero-shot; nothing here is tuned on WildBox).

1) class-agnostic animal detection (OWLv2, text query 'a photo of an animal', pre-fixed operating
   threshold 0.2) on WildBox frames (1 frame / 2 s) -> COCO mAP50 / mAP50-95 vs GT boxes
2) species-aware detection: every detection crop is classified by the locked model; per-class AP
   (score = detector score x class probability) and Unknown handling (validation threshold)
3) rendering: original frame sequences -> MP4 (frames are the released 10 Hz JPEGs), predicted MP4 with
   English labels 'Rhinoceros | Confidence: 96.2%' / 'Unknown', per-frame JSON + CSV. Also a GT-box mode.
"""
import argparse, contextlib, copy, csv, io, json, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/crossview"))

import cv2
import numpy as np
import torch

from evaluate import FROZEN, load_model
from prepare import Owl, base_crop, encode, Depth
from src.crossview.data import EVAL_ZOOM, S, CropDataset, center_affine
from src.crossview.labels import FINE, WILDBOX_MAP
from src.data.ap10k_meta import SKELETON
from src.metrics.decode import decode_heatmaps, heatmap_to_input

WB = ROOT / "datasets/wildbox"
OP_THR = 0.2
KP_THR = 0.3          # a-priori heatmap-peak threshold for DRAWING keypoints (not tuned; WildBox has no keypoint labels)


def wb_frames():
    """All annotated frames (rhino + downloaded non-rhino videos) with every GT box."""
    out = defaultdict(list)
    have = {p.parent.name for p in WB.glob("*/*/.extracted_ok")}
    for sp in ("train", "val"):
        d = json.load(open(WB / f"WildBox_{sp}.json"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        ims = {im["id"]: im for im in d["images"] if im["file_path"].split("/")[1] in have}
        for a in d["annotations"]:
            if a["image_id"] in ims:
                out[ims[a["image_id"]]["file_path"]].append({"bbox": a["bbox"], "species": cats[a["category_id"]], "track_id": a["track_id"]})
    return out


class Classifier:
    def __init__(self, exp):
        self.model, self.cfg = load_model(exp)
        self.tau = json.load(open(ROOT / "results/crossview" / exp / "metrics_val.json"))["unknown_threshold"]
        self.depth = Depth() if self.cfg["depth"] else None
        dc = self.model.data_config
        self.ds = CropDataset([], False, "base", self.cfg["depth"], False, dc["mean"], dc["std"])

    @torch.no_grad()
    def __call__(self, rgb, boxes, dep=None, pose=False):
        """Returns class probabilities [N, n_fine]; with pose=True (pose-supervised models only) also
        keypoints in FRAME coordinates [N,17,2] and heatmap peak values [N,17]."""
        if not boxes:
            return (np.zeros((0, len(FINE))), np.zeros((0, 17, 2)), np.zeros((0, 17))) if pose else np.zeros((0, len(FINE)))
        if self.depth is not None and dep is None:
            dep = self.depth(rgb)
        items, Ms = [], []
        for b in boxes:
            r, d, v, Mb = base_crop(rgb, dep, b[:4]); jr, jd = encode(r, d, v)
            self.ds.s = [{"rgb": jr, "depth": jd, "label": 0}]
            items.append(self.ds[0]); Ms.append(Mb)
        img = torch.stack([i["img"] for i in items]).cuda()
        dd = (torch.stack([i["depth"] for i in items]).cuda(), torch.stack([i["depth_valid"] for i in items]).cuda()) if self.cfg["depth"] else ()
        want_pose = pose and self.cfg["pose"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = self.model(img, *dd, with_pose=want_pose)
        P = torch.softmax(o["species"].float(), -1).cpu().numpy()
        if not pose:
            return P
        if not want_pose:
            return P, np.full((len(boxes), 17, 2), np.nan), np.zeros((len(boxes), 17))
        hm = o["heatmap"].float().cpu().numpy(); c, mv = decode_heatmaps(hm); xy = heatmap_to_input(c, S, hm.shape[-1])
        Me_inv = np.linalg.inv(center_affine(EVAL_ZOOM, 0, 0, 0, False))
        K = []
        for n in range(len(boxes)):
            p = np.concatenate([xy[n], np.ones((17, 1))], 1) @ Me_inv.T; p = p[:, :2] / p[:, 2:3]          # -> base crop
            Mb = np.vstack([Ms[n], [0, 0, 1]]); q = np.concatenate([p, np.ones((17, 1))], 1) @ np.linalg.inv(Mb).T   # -> frame
            K.append(q[:, :2])
        return P, np.stack(K), mv


def label_text(p, tau):
    k = int(p.argmax())
    return "Unknown" if p[k] < tau else f"{FINE[k]} | Confidence: {100 * p[k]:.1f}%"


def coco_eval(gt_boxes, dets, cat_names):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    images, anns, res = [], [], []
    cid = {c: i + 1 for i, c in enumerate(cat_names)}
    for i, (fp, gts) in enumerate(gt_boxes.items()):
        images.append({"id": i + 1, "file_name": fp, "width": 1920, "height": 1080})
        for g in gts:
            if g["cat"] in cid:
                anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": cid[g["cat"]], "bbox": g["bbox"], "area": g["bbox"][2] * g["bbox"][3], "iscrowd": 0})
        for d in dets.get(fp, []):
            if d["cat"] in cid:
                res.append({"image_id": i + 1, "category_id": cid[d["cat"]], "bbox": d["bbox"], "score": d["score"]})
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO(); G.dataset = {"images": images, "annotations": anns, "categories": [{"id": v, "name": k} for k, v in cid.items()]}; G.createIndex()
        if not res:
            return {c: {"mAP50": 0.0, "mAP50_95": 0.0} for c in cat_names}
        D = G.loadRes(res)
        for c in cat_names:
            E = COCOeval(G, D, "bbox"); E.params.catIds = [cid[c]]; E.params.maxDets = [1, 10, 100]
            E.evaluate(); E.accumulate(); E.summarize()
            out[c] = {"mAP50_95": float(E.stats[0]), "mAP50": float(E.stats[1]), "n_gt": int(sum(1 for a in anns if a["category_id"] == cid[c]))}
    return out


def pr_at(gt_boxes, dets, thr=OP_THR, iou=0.5):
    tp = fp = fn = 0
    for fp_, gts in gt_boxes.items():
        D = [d for d in dets.get(fp_, []) if d["score"] >= thr]; used = set()
        for d in sorted(D, key=lambda d: -d["score"]):
            best, bj = 0, -1
            for j, g in enumerate(gts):
                if j in used:
                    continue
                x0, y0 = max(d["bbox"][0], g["bbox"][0]), max(d["bbox"][1], g["bbox"][1])
                x1 = min(d["bbox"][0] + d["bbox"][2], g["bbox"][0] + g["bbox"][2]); y1 = min(d["bbox"][1] + d["bbox"][3], g["bbox"][1] + g["bbox"][3])
                inter = max(0, x1 - x0) * max(0, y1 - y0); u = d["bbox"][2] * d["bbox"][3] + g["bbox"][2] * g["bbox"][3] - inter
                if inter / u > best:
                    best, bj = inter / u, j
            if best >= iou:
                tp += 1; used.add(bj)
            else:
                fp += 1
        fn += len(gts) - len(used)
    return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn), "tp": tp, "fp": fp, "fn": fn, "score_threshold": thr}


def draw(rgb, boxes, texts, colors, kps=None, kpv=None):
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if kps is not None:
        for kp, v in zip(kps, kpv):
            if not np.isfinite(kp).all():
                continue
            for a_, b_ in SKELETON:
                if v[a_] >= KP_THR and v[b_] >= KP_THR:
                    cv2.line(img, tuple(int(t) for t in kp[a_]), tuple(int(t) for t in kp[b_]), (0, 215, 255), 2, cv2.LINE_AA)
            for k in range(17):
                if v[k] >= KP_THR:
                    cv2.circle(img, (int(kp[k, 0]), int(kp[k, 1])), 4, (0, 255, 255), -1, cv2.LINE_AA)
    for b, t, c in zip(boxes, texts, colors):
        x, y, w, h = [int(v) for v in b[:4]]
        cv2.rectangle(img, (x, y), (x + w, y + h), c, 3)
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(img, (x, max(0, y - th - 10)), (x + tw + 6, y), c, -1)
        cv2.putText(img, t, (x + 3, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--part", nargs="*", default=["detect", "video"])
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--segments", nargs="*", default=None, help="video segments to render (default: 3 rhino + first 3 non-rhino)"); a = ap.parse_args()
    assert FROZEN.exists(), "lock the model first"
    out = ROOT / "results/crossview/drone_pipeline" / a.exp; out.mkdir(parents=True, exist_ok=True)
    frames = wb_frames(); owl = Owl(); clf = Classifier(a.exp)
    rep = {"model": a.exp, "unknown_threshold": clf.tau, "detector": "OWLv2 base patch16 ensemble, query 'a photo of an animal'", "operating_threshold": OP_THR,
           "pose_drawn": bool(clf.cfg["pose"]), "keypoint_draw_threshold": KP_THR if clf.cfg["pose"] else None,
           "behaviour": "not predicted - no human-reviewed behaviour labels exist, behaviour head untrained"}
    if "detect" in a.part:
        by_seg = defaultdict(list)
        for fp in frames:
            by_seg[fp.rsplit("/", 1)[0]].append(fp)
        sel = [fp for s, fps in sorted(by_seg.items()) for fp in sorted(fps)[::a.every]]
        gt_any, gt_sp, det_any, det_sp = {}, {}, {}, {}
        t_det, t_cls = [], []
        for fp in sel:
            rgb = cv2.cvtColor(cv2.imread(str(WB / fp)), cv2.COLOR_BGR2RGB)
            torch.cuda.synchronize(); t0 = time.perf_counter(); dets = owl(rgb, thr=0.05)[:100]; torch.cuda.synchronize(); t_det.append(time.perf_counter() - t0)
            gt_any[fp] = [{"bbox": g["bbox"], "cat": "animal"} for g in frames[fp]]
            gt_sp[fp] = [{"bbox": g["bbox"], "cat": WILDBOX_MAP[g["species"]]} for g in frames[fp]]
            det_any[fp] = [{"bbox": d[:4], "score": d[4], "cat": "animal"} for d in dets]
            t0 = time.perf_counter(); P = clf(rgb, [d[:4] for d in dets]); torch.cuda.synchronize(); t_cls.append(time.perf_counter() - t0)
            det_sp[fp] = [{"bbox": d[:4], "score": float(d[4] * P[i, FINE.index(c)]), "cat": c} for i, d in enumerate(dets) for c in ("Rhinoceros", "Elephant", "Giraffe", "Zebra", "Antelope")]
        rep["n_frames"] = len(sel); rep["n_gt_boxes"] = sum(len(v) for v in gt_any.values())
        rep["class_agnostic"] = coco_eval(gt_any, det_any, ["animal"])["animal"]
        rep["class_agnostic_at_operating_threshold"] = pr_at(gt_any, det_any)
        rep["species_aware_AP"] = coco_eval(gt_sp, det_sp, ["Rhinoceros", "Elephant", "Giraffe", "Zebra", "Antelope"])
        rep["latency_s"] = {"owlv2_per_frame_mean": float(np.mean(t_det)), "classifier_per_frame_mean(all dets>=0.05, incl. crop prep" + (" + depth)" if clf.cfg["depth"] else ")"): float(np.mean(t_cls))}
        rep["note"] = "WildBox annotates one species group per video; unannotated animals of other species (if any) count as false positives."
        print(json.dumps(rep, indent=1), flush=True)
    if "video" in a.part:
        if a.segments:
            segs = a.segments
        else:
            segs = ["rhin2/DJI_20250218175311_0031_D/seg1", "rhin2/DJI_20250225165243_0018_D/seg2", "rhin1/DJI_20250225100239_0005_D/seg1"]
            segs += sorted({fp.rsplit("/", 1)[0] for fp in frames if not fp.startswith("rhin")})[:3]
        vids = []
        for seg in segs:
            fps = sorted(fp for fp in frames if fp.startswith(seg + "/"))
            if not fps:
                continue
            name = seg.replace("/", "__")
            w_orig = cv2.VideoWriter(str(out / f"{name}__original.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080))
            w_pred = cv2.VideoWriter(str(out / f"{name}__pred_detector.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080))
            w_gt = cv2.VideoWriter(str(out / f"{name}__pred_gtboxes.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080))
            recs = []
            for fi, fp in enumerate(fps):
                bgr = cv2.imread(str(WB / fp)); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); w_orig.write(bgr)
                dep = clf.depth(rgb) if clf.depth is not None else None
                dets = [d for d in owl(rgb, thr=OP_THR)]
                P, KP, KV = clf(rgb, [d[:4] for d in dets], dep, pose=True)
                texts = [label_text(p, clf.tau) for p in P]
                cols = [(40, 120, 235) if t.startswith("Rhinoceros") else ((150, 150, 150) if t == "Unknown" else (40, 180, 90)) for t in texts]
                w_pred.write(draw(rgb, dets, texts, cols, KP if clf.cfg["pose"] else None, KV))
                gtb = [g["bbox"] for g in frames[fp]]; Pg, KPg, KVg = clf(rgb, gtb, dep, pose=True)
                tg = [label_text(p, clf.tau) for p in Pg]
                w_gt.write(draw(rgb, gtb, tg, [(40, 120, 235) if t.startswith("Rhinoceros") else ((150, 150, 150) if t == "Unknown" else (40, 180, 90)) for t in tg],
                                KPg if clf.cfg["pose"] else None, KVg))
                for mode, B, PP, sc, KK, VV in (("detector", dets, P, [d[4] for d in dets], KP, KV), ("gt_boxes", gtb, Pg, [None] * len(gtb), KPg, KVg)):
                    for b, p, s, kk, vv in zip(B, PP, sc, KK, VV):
                        k = int(p.argmax())
                        recs.append({"segment": seg, "frame_index": fi, "file": fp, "time_s": fi / 10.0, "mode": mode, "bbox_xywh": [round(float(v), 1) for v in b[:4]],
                                     "detector_score": None if s is None else round(float(s), 4), "species": "Unknown" if p[k] < clf.tau else FINE[k],
                                     "top1_species": FINE[k], "confidence": round(float(p[k]), 4), "unknown_threshold": round(clf.tau, 4),
                                     "keypoints_xy_conf": [[round(float(kk[j, 0]), 1), round(float(kk[j, 1]), 1), round(float(vv[j]), 3)] for j in range(17)] if clf.cfg["pose"] else None,
                                     "behaviour": None,
                                     "gt_species_in_frame": sorted({WILDBOX_MAP[g["species"]] for g in frames[fp]})})
            for w in (w_orig, w_pred, w_gt):
                w.release()
            json.dump(recs, open(out / f"{name}__predictions.json", "w"), indent=0)
            with open(out / f"{name}__predictions.csv", "w", newline="") as f:
                W = csv.DictWriter(f, fieldnames=list(recs[0])); W.writeheader(); [W.writerow(r) for r in recs]
            vids.append({"segment": seg, "frames": len(fps)}); print("video", seg, len(fps), flush=True)
        rep["videos"] = vids
    json.dump(rep, open(out / ("pipeline_report.json" if "detect" in a.part else "pipeline_report_video_only.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
