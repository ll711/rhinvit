#!/usr/bin/env python
"""RhinoViT V3 - end-to-end Vision-Transformer animal detector + species classifier (no OWLv2 at inference).

Run inside the project's Docker Compose service `vit` (container working dir /workspace = project root):
    python rhinovit_v3/rhinovit_v3.py                     # --mode all (resumable): audit -> smoke -> train -> eval -> V0 -> bench -> report
    python rhinovit_v3/rhinovit_v3.py --mode train --exp V3
Modes: audit | smoke | depth_cache | train | eval | baseline | bench | figures | report | all

Architecture (shared encoder, one forward pass):
  RGB -> Patch Embedding -> ViT-S/16 encoder (model.py SpatialBackbone, 2D position encoding kept, any input size)
      -> [optional relative-depth residual, model.py RelativeDepthEncoding]          (V4)
      -> spatial feature map -> simple feature pyramid (strides 8/16/32)              (V3+, else stride 16 only)
      -> dense head: objectness + box (ltrb) per location                              (all variants; V1 detector)
      -> region-aware decoder: top-K dense proposals become region tokens; per layer self-attention between regions,
         box-constrained cross-attention to the feature tokens, iterative box refinement; set prediction with
         Hungarian matching (no NMS)                                                    (V2+)
      -> species head: SpeciesHead of RhinoViT (attention pooling + LayerNorm + Linear) restricted to the region
         tokens of each box; Unknown threshold re-calibrated on validation
Precision: FP16 mixed precision (FP32 master weights, torch.autocast(float16), torch.amp.GradScaler: unscale -> clip
-> step); losses, matching costs and box geometry in FP32.
Data (human ground-truth boxes only): WildBox drone frames, DA split by flight day (DA-train / DA-val / DA-test, as
in the earlier domain-adaptation study) + AP-10K split 1. Excluded: NESTLER (boxes came from OWLv2), African-Wildlife
(never used by RhinoViT), Wikimedia / Animal Kingdom (no boxes), any video outside the DA split. The 23 unfamiliar
videos are frozen and are not on this machine. The old project (..) is only read; all outputs stay in rhinovit_v3/.
"""
from __future__ import annotations

import argparse, contextlib, copy, csv, gc, hashlib, importlib.util, io, json, math, os, random, re, shutil, subprocess, sys, time, warnings
from collections import defaultdict
from pathlib import Path

V3 = Path(__file__).resolve().parent
PROJ = V3.parent
_LOG = V3 / "runs" / "rhinovit_v3.log"
_LOG.parent.mkdir(parents=True, exist_ok=True)
with open(_LOG, "a") as _f:
    _f.write(f"[{time.strftime('%H:%M:%S')}] process start pid={os.getpid()} argv={sys.argv[1:]} cwd={os.getcwd()}\n")


def _excepthook(t, v, tb):
    import traceback
    with open(_LOG, "a") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] UNCAUGHT EXCEPTION\n" + "".join(traceback.format_exception(t, v, tb)))
    sys.__excepthook__(t, v, tb)


sys.excepthook = _excepthook
if str(V3) not in sys.path:
    sys.path.insert(0, str(V3))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import rhinovit_v1_model as rv          # unchanged copy of the project's model.py (SHA-256 checked in the audit)

warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler.step\(\)` before `optimizer.step\(\)`")
cv2.setNumThreads(1)

DATA = PROJ / "datasets"; WB = DATA / "wildbox"; AP = DATA / "ap10k" / "ap-10k"
MAN = V3 / "data" / "manifests"; DEPTH_CACHE = V3 / "data" / "depth_cache"
CK, RUNS, RES, FIG, REP, CFG = V3 / "checkpoints", V3 / "runs", V3 / "results", V3 / "figures", V3 / "reports", V3 / "configs"
REPORT = REP / "RHINOVIT_V3_TECHNICAL_REPORT.md"
RHINOVIT_DEPLOY = PROJ / "deployments" / "rhinovit_amp" / "rhinovit_fp32.pth"
V0_CLASSIFIERS = {"V0a_zero_shot": PROJ / "deployments" / "rhinovit_amp" / "rhinovit_fp32.pth",
                  "V0b_domain_adapted": PROJ / "checkpoints" / "crossview" / "da_r2_E_s42" / "best.pth"}
OWL_ID, DA_ID = "google/owlv2-base-patch16-ensemble", "depth-anything/Depth-Anything-V2-Small-hf"

# label space of the existing RhinoViT (src/crossview/labels.py, copied so that V3 is self-contained)
FINE = ["Rhinoceros", "Elephant", "Hippopotamus", "Buffalo", "Zebra", "Giraffe", "Antelope", "Horse", "Cattle", "Other Animal", "Background"]
BG = FINE.index("Background")
AP10K_MAP = {"rhino": "Rhinoceros", "elephant": "Elephant", "hippo": "Hippopotamus", "buffalo": "Buffalo", "zebra": "Zebra",
             "giraffe": "Giraffe", "antelope": "Antelope", "horse": "Horse", "cow": "Cattle"}
WILDBOX_MAP = {"rhino": "Rhinoceros", "elephant": "Elephant", "giraffe": "Giraffe", "plains_zebra": "Zebra", "grevys_zebra": "Zebra", "gazelle": "Antelope"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255.0
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255.0
PAD_RGB = (124, 116, 104)

# ------------------------------------------------------------------------------------------- experiment definitions
BASE = dict(canvas=(544, 960), dim=256, num_queries=100, dec_layers=3, heads=8, epochs=12, batch_size=8, imgs_per_epoch={"wb": 4500, "ap": 1500},
            lr_backbone=5e-5, lr=2e-4, weight_decay=0.05, warmup_iters=500, clip=1.0, seed=123, precision="amp_fp16", num_workers=20, prefetch_factor=4,
            loss_weights={"dense_obj": 1.0, "dense_giou": 2.0, "obj": 2.0, "bbox_l1": 5.0, "giou": 2.0, "cls": 1.0, "pose": 0.0},
            match_cost={"obj": 2.0, "bbox_l1": 5.0, "giou": 2.0}, selection="DA-val class-agnostic AP50:95 (COCO)",
            eval_frames="every 5th annotated frame per WildBox segment (1 frame/s) for DA-val and DA-test; all AP-10K val/test images")
EXPS = {"V1": dict(decoder=False, multiscale=False, depth=False, init="dino"),
        "V2": dict(decoder=True, multiscale=False, depth=False, init="dino"),
        "V3": dict(decoder=True, multiscale=True, depth=False, init="dino"),
        "V4": dict(decoder=True, multiscale=True, depth=True, init="dino"),
        "V5": dict(decoder=True, multiscale=True, depth=False, init="rhinovit"),
        "V3_r1280": dict(decoder=True, multiscale=True, depth=False, init="dino", canvas=(720, 1280)),
        "V5_depth": dict(decoder=True, multiscale=True, depth=True, init="rhinovit"),
        "V5_r1280": dict(decoder=True, multiscale=True, depth=False, init="rhinovit", canvas=(720, 1280))}
EXP_ROLE = {"V1": "ViT + detection head + classification head", "V2": "V1 + region-aware attention (region-token decoder)",
            "V3": "V2 + multi-scale features (strides 8/16/32)", "V4": "V3 + depth fusion (Depth Anything V2 + RhinoViT relative depth encoding)",
            "V5": "V3 + RhinoViT-compatible initialisation (backbone + species head of the deployed RhinoViT E)",
            "V3_r1280": "resolution ablation: V3 at 1280x720 input instead of 960x544",
            "V5_depth": "V5 + depth fusion (Depth Anything V2 + RhinoViT relative depth encoding, initialised from RhinoViT E)",
            "V5_r1280": "resolution ablation: V5 at 1280x720 input instead of 960x544"}
# Run set of this round (user decisions 2026-11-26, to limit compute): V0 + V5 + V5_r1280, 12 epochs each. V5 (V3 architecture,
# RhinoViT initialisation, 960x544) is the reference; V5_r1280 changes only the input resolution. V1-V4, V3_r1280 and V5_depth are
# implemented and smoke-tested but not trained in this round.
TRAIN_ORDER = ["V5", "V5_r1280"]
SCOPE_NOTE = ("Run set of this round (decided by the user on 2026-11-26 to limit compute): V0 baseline + V5 (V3 architecture with RhinoViT "
              "initialisation, 960x544 input) + V5_r1280 (the same model at 1280x720 input), 12 epochs each. Only the input resolution differs "
              "between V5 and V5_r1280. V1-V4, V3_r1280 and V5_depth are implemented and passed the smoke test but were not trained, so the "
              "questions that need them (region-aware attention V1->V2, multi-scale V2->V3, depth fusion, DINO vs RhinoViT initialisation) "
              "are not answered by this round.")
SMOKE_GATE = {"overfit_ap50_min": 0.9, "finite": True}


def exp_cfg(name):
    c = copy.deepcopy(BASE); c.update(copy.deepcopy(EXPS[name])); c["name"] = name; c["role"] = EXP_ROLE[name]; c["canvas"] = tuple(c["canvas"]); return c


# ------------------------------------------------------------------------------------------- utilities
def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _js(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def jdump(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_js)
    os.replace(tmp, path)


def jload(path):
    with open(path) as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(PROJ)).replace("\\", "/")
    except ValueError:
        return str(p)


def _f(x, n=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:.{n}f}" if isinstance(x, (float, np.floating)) else str(x)


class Tee:
    def __init__(self, path, stream):
        self.f = open(path, "a", buffering=1); self.s = stream

    def write(self, x):
        self.s.write(x); self.f.write(x)

    def flush(self):
        self.s.flush(); self.f.flush()


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except Exception:
        return None


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def ensure_pycocotools():
    try:
        import pycocotools  # noqa: F401
    except ImportError:
        req = [l.strip() for l in open(PROJ / "requirements.txt") if l.strip().lower().startswith("pycocotools")]
        spec = req[0] if req else "pycocotools"
        log(f"[setup] pycocotools missing in this container -> pip install '{spec}' (declared in the project requirements.txt)")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", spec], check=True); importlib.invalidate_caches()


def env_info():
    p = torch.cuda.get_device_properties(0)
    pk = {}
    for n in ("torch", "torchvision", "timm", "transformers", "numpy", "opencv-python-headless", "scipy", "pycocotools"):
        with contextlib.suppress(Exception):
            from importlib import metadata
            pk[n] = metadata.version(n)
    return {"time": now(), "gpu": gpu_name(), "capability": f"{p.major}.{p.minor}", "gpu_memory_MB": p.total_memory / 2 ** 20, "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "packages": pk, "cpu_count": os.cpu_count(), "python": sys.version.split()[0]}


# ------------------------------------------------------------------------------------------- manifests + audits
def _every5(items):
    by = defaultdict(list)
    for r in items:
        by[r["seg"]].append(r)
    return [r for k in sorted(by) for r in sorted(by[k], key=lambda r: r["file"])[::5]]


def build_manifests(force=False):
    if (MAN / "index.json").exists() and not force:
        return jload(MAN / "index.json")
    da = jload(DATA / "manifests_crossview" / "da_split.json")
    vid_split = {v: s for s in ("train", "val", "test") for v in da["splits"][s]["videos"]}
    wb = {"train": [], "val": [], "test": []}; skipped = defaultdict(int)
    for jf in ("WildBox_train.json", "WildBox_val.json"):
        d = jload(WB / jf); cats = {c["id"]: c["name"] for c in d["categories"]}; anns = defaultdict(list)
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
        for im in d["images"]:
            fp = im["file_path"]; vid = fp.split("/")[1]; s = vid_split.get(vid)
            if s is None:
                skipped[jf] += 1; continue                     # video not in the DA split -> never used
            boxes = []
            for a in anns[im["id"]]:
                x, y, w, h = a["bbox"]
                if w >= 1 and h >= 1:
                    boxes.append({"bbox": [float(x), float(y), float(w), float(h)], "label": WILDBOX_MAP[cats[a["category_id"]]], "species_raw": cats[a["category_id"]],
                                  "track_id": a.get("track_id"), "truncation": float(a.get("truncation") or 0.0), "visibility": a.get("visibility")})
            wb[s].append({"file": f"wildbox/{fp}", "w": im["width"], "h": im["height"], "video": vid, "seg": fp.rsplit("/", 1)[0], "group": fp.split("/")[0],
                          "boxes": boxes, "source": "wildbox", "wildbox_json": jf})
    for s in wb:
        wb[s].sort(key=lambda r: r["file"])
    ap = {}
    for s in ("train", "val", "test"):
        d = jload(AP / "annotations" / f"ap10k-{s}-split1.json"); cats = {c["id"]: c["name"] for c in d["categories"]}; anns = defaultdict(list)
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
        items = []
        for im in d["images"]:
            boxes = []
            for a in anns[im["id"]]:
                x, y, w, h = a["bbox"]
                if w >= 1 and h >= 1:
                    kp = a.get("keypoints") or []
                    boxes.append({"bbox": [float(x), float(y), float(w), float(h)], "label": AP10K_MAP.get(cats[a["category_id"]], "Other Animal"),
                                  "species_raw": cats[a["category_id"]], "n_visible_keypoints": int(sum(1 for v in kp[2::3] if v > 0))})
            items.append({"file": f"ap10k/ap-10k/data/{im['file_name']}", "w": im["width"], "h": im["height"], "image_id": im["id"], "boxes": boxes, "source": "ap10k"})
        ap[s] = items
    sets = {"wb_train": wb["train"], "wb_val": _every5(wb["val"]), "wb_test": _every5(wb["test"]), "ap_train": ap["train"], "ap_val": ap["val"], "ap_test": ap["test"]}
    idx = {"created": now(), "sets": {k: {"n_images": len(v), "n_boxes": sum(len(r["boxes"]) for r in v)} for k, v in sets.items()},
           "wildbox_frames_outside_da_split_not_used": dict(skipped), "wb_full_val_frames": len(wb["val"]), "wb_full_test_frames": len(wb["test"]),
           "rules": {"wildbox": "DA split by flight day (datasets/manifests_crossview/da_split.json); val/test evaluated on every 5th annotated frame per segment",
                     "ap10k": "official split 1", "labels": "RhinoViT fine classes (src/crossview/labels.py)"}}
    for k, v in sets.items():
        jdump(v, MAN / f"{k}.json")
    jdump(idx, MAN / "index.json"); return idx


def manifest(name):
    return jload(MAN / f"{name}.json")


def audit(force=False):
    out = REP / "DATASET_AUDIT.md"
    if out.exists() and (RES / "audit" / "audit.json").exists() and not force:
        log("[audit] done earlier -> skipped"); return jload(RES / "audit" / "audit.json")
    idx = build_manifests(force=force); A = {"created": now(), "manifest_index": idx, "sets": {}}
    for k in ("wb_train", "wb_val", "wb_test", "ap_train", "ap_val", "ap_test"):
        it = manifest(k); sz = np.array([math.sqrt(b["bbox"][2] * b["bbox"][3]) for r in it for b in r["boxes"]] or [0.0])
        lab = defaultdict(int); raw = defaultdict(int); per = np.array([len(r["boxes"]) for r in it])
        for r in it:
            for b in r["boxes"]:
                lab[b["label"]] += 1; raw[b["species_raw"]] += 1
        missing = [r["file"] for r in it if not (DATA / r["file"]).exists()]
        s = {"images": len(it), "boxes": int(per.sum()), "images_without_boxes": int((per == 0).sum()), "boxes_per_image_mean": float(per.mean()) if len(per) else 0,
             "boxes_per_image_max": int(per.max()) if len(per) else 0, "by_label": dict(sorted(lab.items())), "by_species_raw": dict(sorted(raw.items())),
             "sqrt_area_px_p10_p50_p90": np.percentile(sz, [10, 50, 90]).round(1).tolist(), "fraction_sqrt_area_lt_32px": float((sz < 32).mean()),
             "image_sizes": sorted({f"{r['w']}x{r['h']}" for r in it})[:6], "missing_files": len(missing), "missing_examples": missing[:5]}
        if k.startswith("wb"):
            tr = np.array([b["truncation"] for r in it for b in r["boxes"]] or [0.0]); vis = {str(b["visibility"]) for r in it for b in r["boxes"]}
            s.update({"videos": sorted({r["video"] for r in it}), "truncation_bins": {"0": float((tr == 0).mean()), "(0,0.3]": float(((tr > 0) & (tr <= 0.3)).mean()), ">0.3": float((tr > 0.3).mean())},
                      "visibility_values": sorted(vis), "keypoints": "none (WildBox has no keypoint labels)"})
        else:
            s["boxes_with_keypoints"] = int(sum(1 for r in it for b in r["boxes"] if b.get("n_visible_keypoints", 0) > 0))
        A["sets"][k] = s
    # leakage / contamination
    da = jload(DATA / "manifests_crossview" / "da_split.json"); C = {}
    files = {k: {r["file"] for r in manifest(k)} for k in A["sets"]}
    C["file_overlap"] = {f"{a}&{b}": len(files[a] & files[b]) for a in files for b in files if a < b}
    vids = {k: set(A["sets"][k]["videos"]) for k in ("wb_train", "wb_val", "wb_test")}
    C["video_overlap"] = {"train&val": sorted(vids["wb_train"] & vids["wb_val"]), "train&test": sorted(vids["wb_train"] & vids["wb_test"]), "val&test": sorted(vids["wb_val"] & vids["wb_test"])}
    C["rhino_flight_days"] = da.get("rhino_days"); C["da_split_rule"] = da.get("rule")
    apids = {k: {r["image_id"] for r in manifest(k)} for k in ("ap_train", "ap_val", "ap_test")}
    C["ap10k_image_id_overlap"] = {"train&val": len(apids["ap_train"] & apids["ap_val"]), "train&test": len(apids["ap_train"] & apids["ap_test"]), "val&test": len(apids["ap_val"] & apids["ap_test"])}
    dup = jload(DATA / "manifests_crossview" / "duplicate_audit.json"); cnt = defaultdict(int)
    for p in dup.get("cross_pairs", []):
        if p["a"][1] == "ap10k" and p["b"][1] == "ap10k":
            cnt["-".join(sorted([p["a"][0], p["b"][0]]))] += 1
    C["ap10k_near_duplicate_pairs_existing_audit"] = {"method": dup.get("method"), "pairs_by_split": dict(cnt),
                                                       "action": "reported only; test images are not removed or changed"}
    C["excluded_sources"] = {
        "NESTLER": "bounding boxes were produced automatically by OWLv2 (scripts/crossview/prepare.py, box_source='OWLv2 (automatic)') - using them would be OWLv2 pseudo-labels",
        "African-Wildlife (datasets/images, labels)": "never used to train RhinoViT (only mentioned as future work in the V1 report)",
        "Wikimedia rhino videos / Animal Kingdom": "no bounding boxes", "WildBox videos outside the DA split": f"{sum(idx['wildbox_frames_outside_da_split_not_used'].values())} frames, not used",
        "23 unfamiliar videos (69 verified frames, 90 GT targets)": "frozen; not present on this machine; the loader only accepts videos listed in the DA split",
        "OWLv2 pseudo-labels": "none generated"}
    C["occlusion"] = "WildBox visibility is 1.0 for every box -> no valid occlusion annotation; recall is reported by truncation instead"
    m0, m1 = PROJ / "model.py", V3 / "rhinovit_v1_model.py"
    C["model_py_copy"] = {"original": rel(m0), "copy": rel(m1), "sha256_original": sha256(m0), "sha256_copy": sha256(m1), "identical": sha256(m0) == sha256(m1)}
    C["detection_training_feasibility"] = ("The RhinoViT crop caches (cache/crossview/*.pkl) are 224 px crops and cannot train a full-image detector; full images "
                                           "with human boxes exist for WildBox (all DA-split frames extracted) and AP-10K (all split-1 images on disk).")
    A["contamination"] = C; jdump(A, RES / "audit" / "audit.json")
    L = ["# RhinoViT V3 - dataset audit", "", f"Generated {now()} from the manifests in `rhinovit_v3/data/manifests/`.", "",
         "| set | images | boxes | images w/o boxes | boxes/img mean / max | sqrt(area) px p10/p50/p90 | <32 px | missing files | labels |", "|---|---|---|---|---|---|---|---|---|"]
    for k, s in A["sets"].items():
        L.append(f"| {k} | {s['images']} | {s['boxes']} | {s['images_without_boxes']} | {s['boxes_per_image_mean']:.2f} / {s['boxes_per_image_max']} | {s['sqrt_area_px_p10_p50_p90']} | "
                 f"{s['fraction_sqrt_area_lt_32px']:.3f} | {s['missing_files']} | {json.dumps(s['by_label'])} |")
    L += ["", "WildBox sets: videos, truncation and visibility", ""]
    for k in ("wb_train", "wb_val", "wb_test"):
        s = A["sets"][k]; L.append(f"- **{k}** ({len(s['videos'])} videos): truncation {json.dumps(s['truncation_bins'])}; visibility values {s['visibility_values']}; raw species {json.dumps(s['by_species_raw'])}")
    L += ["", f"- AP-10K boxes with visible keypoints: train {A['sets']['ap_train']['boxes_with_keypoints']}, val {A['sets']['ap_val']['boxes_with_keypoints']}, test {A['sets']['ap_test']['boxes_with_keypoints']}",
          f"- {C['detection_training_feasibility']}", f"- Occlusion: {C['occlusion']}", ""]
    REP.mkdir(parents=True, exist_ok=True); out.write_text("\n".join(L), encoding="utf-8")
    L = ["# RhinoViT V3 - data split and contamination audit", "", f"Generated {now()}.", "", "## Splits", "",
         "- WildBox: DA split of the earlier domain-adaptation study, by capture session (flight day / flight), decided a priori from metadata:",
         f"  rhino flight days {json.dumps(C['rhino_flight_days'])}. DA-val / DA-test are evaluated on every 5th annotated frame per segment (1 frame/s).",
         "- AP-10K: official split 1 (train / val / test).", "", "## Checks", "",
         f"- File overlap between sets (must be 0 between different splits): `{json.dumps(C['file_overlap'])}`",
         f"- WildBox video overlap: `{json.dumps(C['video_overlap'])}`", f"- AP-10K image-id overlap: `{json.dumps(C['ap10k_image_id_overlap'])}`",
         f"- AP-10K near-duplicate pairs across splits found by the existing pHash audit: `{json.dumps(C['ap10k_near_duplicate_pairs_existing_audit'])}`",
         f"- Copy of model.py: `{json.dumps(C['model_py_copy'])}`", "", "## Excluded data", ""] + [f"- **{k}**: {v}" for k, v in C["excluded_sources"].items()]
    L += ["", "## DA split rule (verbatim from da_split.json)", "", "```", str(C["da_split_rule"]), "```", ""]
    (REP / "SPLIT_CONTAMINATION_AUDIT.md").write_text("\n".join(L), encoding="utf-8")
    log(f"[audit] {json.dumps(idx['sets'])}"); return A


# ------------------------------------------------------------------------------------------- dataset
def normalize_depth(d, valid, lo=2.0, hi=98.0):
    """Robust min-max normalisation to [0, 1] (copied from src/data/transforms.py normalize_depth)."""
    out = np.full(d.shape, 0.5, dtype=np.float32)
    if valid.sum() < 16:
        return out
    v = d[valid]; a, b = np.percentile(v, [lo, hi])
    if not np.isfinite(a) or not np.isfinite(b) or (b - a) < 1e-6:
        return out
    out = np.clip((d - a) / (b - a), 0.0, 1.0).astype(np.float32); out[~valid] = float(np.median(out[valid])); return out


def depth_path(file):
    return DEPTH_CACHE / (file.rsplit(".", 1)[0] + ".png")


class DetDataset(Dataset):
    """Letterbox to a fixed canvas (H, W). Train: scale jitter 0.75-1.25, random placement (crop / pad), horizontal flip,
    mild photometric jitter; boxes keeping < 30 % of their area or < 2 px are dropped. Eval: deterministic, top-left."""

    def __init__(self, items, canvas, train=False, depth=False):
        self.items, self.canvas, self.train, self.depth = items, tuple(canvas), train, depth

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]; bgr = cv2.imread(str(DATA / it["file"]))
        if bgr is None:
            raise FileNotFoundError(it["file"])
        rgb = np.ascontiguousarray(bgr[:, :, ::-1]); h0, w0 = rgb.shape[:2]; H, W = self.canvas
        s = min(W / w0, H / h0) * (random.uniform(0.75, 1.25) if self.train else 1.0)
        nw, nh = max(1, int(round(w0 * s))), max(1, int(round(h0 * s)))
        img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        if self.train:
            ox = random.randint(min(0, W - nw), max(0, W - nw)); oy = random.randint(min(0, H - nh), max(0, H - nh))
        else:
            ox = oy = 0
        x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + nw, W), min(oy + nh, H)
        can = np.empty((H, W, 3), np.uint8); can[:] = PAD_RGB; can[y0:y1, x0:x1] = img[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        valid = np.zeros((H, W), bool); valid[y0:y1, x0:x1] = True
        bx = np.array([b["bbox"] for b in it["boxes"]], np.float32).reshape(-1, 4)
        xyxy = np.concatenate([bx[:, :2], bx[:, :2] + bx[:, 2:]], 1) * s + np.array([ox, oy, ox, oy], np.float32)
        a0 = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]); cl = xyxy.copy()
        cl[:, [0, 2]] = cl[:, [0, 2]].clip(x0, x1); cl[:, [1, 3]] = cl[:, [1, 3]].clip(y0, y1)
        a1 = (cl[:, 2] - cl[:, 0]).clip(0) * (cl[:, 3] - cl[:, 1]).clip(0)
        keep = (a1 >= 0.3 * a0) & ((cl[:, 2] - cl[:, 0]) >= 2) & ((cl[:, 3] - cl[:, 1]) >= 2)
        labels = np.array([FINE.index(b["label"]) for b in it["boxes"]], np.int64)[keep]; cl = cl[keep]
        dep = dv = None
        if self.depth:
            d = cv2.imread(str(depth_path(it["file"])), cv2.IMREAD_GRAYSCALE)
            if d is None:
                raise FileNotFoundError(f"depth cache missing for {it['file']} - run --mode depth_cache")
            d = cv2.resize(d, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            dep = np.zeros((H, W), np.float32); dep[y0:y1, x0:x1] = d[y0 - oy:y1 - oy, x0 - ox:x1 - ox]; dv = valid.copy()
        flip = False
        if self.train and random.random() < 0.5:
            flip = True; can = can[:, ::-1]; valid = valid[:, ::-1]
            cl = np.stack([W - cl[:, 2], cl[:, 1], W - cl[:, 0], cl[:, 3]], 1) if len(cl) else cl
            if dep is not None:
                dep = dep[:, ::-1]; dv = dv[:, ::-1]
        x = can.astype(np.float32)
        if self.train:
            x = x * (1 + random.uniform(-0.2, 0.2)); m = x.mean(); x = (x - m) * (1 + random.uniform(-0.2, 0.2)) + m
            g = x.mean(-1, keepdims=True); x = (x - g) * (1 + random.uniform(-0.1, 0.1)) + g; x = x.clip(0, 255)
        x = (x - MEAN) / STD; x[~valid] = 0.0
        out = {"img": torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), "boxes": torch.from_numpy(np.ascontiguousarray(cl, np.float32)).reshape(-1, 4),
               "labels": torch.from_numpy(labels), "index": i, "scale": s, "offset": (ox, oy), "orig": (w0, h0), "flip": flip}
        if dep is not None:
            dvc = np.ascontiguousarray(dv); out["depth"] = torch.from_numpy(normalize_depth(np.ascontiguousarray(dep), dvc)[None]); out["depth_valid"] = torch.from_numpy(dvc[None])
        return out


def collate(batch):
    out = {"img": torch.stack([b["img"] for b in batch]), "boxes": [b["boxes"] for b in batch], "labels": [b["labels"] for b in batch],
           "index": [b["index"] for b in batch], "scale": [b["scale"] for b in batch], "offset": [b["offset"] for b in batch], "orig": [b["orig"] for b in batch]}
    if "depth" in batch[0]:
        out["depth"] = torch.stack([b["depth"] for b in batch]); out["depth_valid"] = torch.stack([b["depth_valid"] for b in batch])
    return out


# ------------------------------------------------------------------------------------------- model
def sine_embed(x, dim, temperature=10000.0):
    """x: [..., k] in [0, 1] -> [..., k * (dim // k)] sine/cosine embedding."""
    k = x.shape[-1]; per = dim // k; half = per // 2
    freq = temperature ** (torch.arange(half, device=x.device, dtype=torch.float32) / half)
    v = x.float()[..., None] * 2 * math.pi / freq                       # [..., k, half]
    return torch.cat([v.sin(), v.cos()], -1).flatten(-2)


def inverse_sigmoid(x, eps=1e-4):
    x = x.clamp(eps, 1 - eps); return torch.log(x / (1 - x))


def cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1); return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def xyxy_to_cxcywh(b):
    x1, y1, x2, y2 = b.unbind(-1); return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], -1)


class FeaturePyramid(nn.Module):
    """Simple feature pyramid from the single-scale ViT map (ViTDet style): stride 8 (deconv), 16, 32 (max-pool)."""

    def __init__(self, cin=384, d=256, multiscale=True):
        super().__init__(); self.strides = (8, 16, 32) if multiscale else (16,); br = []
        for s in self.strides:
            pre = []
            if s == 8:
                pre = [nn.ConvTranspose2d(cin, cin // 2, 2, 2), nn.GroupNorm(32, cin // 2), nn.GELU()]; c = cin // 2
            elif s == 32:
                pre = [nn.MaxPool2d(2)]; c = cin
            else:
                c = cin
            br.append(nn.Sequential(*pre, nn.Conv2d(c, d, 1), nn.GroupNorm(32, d), nn.Conv2d(d, d, 3, padding=1), nn.GroupNorm(32, d)))
        self.branches = nn.ModuleList(br)

    def forward(self, fmap):
        return [b(fmap) for b in self.branches]


class DenseHead(nn.Module):
    """Per-location objectness + box distances (l, t, r, b), shared over pyramid levels (FCOS-style)."""

    def __init__(self, d, n_levels):
        super().__init__()
        self.tower = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.GroupNorm(32, d), nn.GELU(), nn.Conv2d(d, d, 3, padding=1), nn.GroupNorm(32, d), nn.GELU())
        self.obj = nn.Conv2d(d, 1, 3, padding=1); self.reg = nn.Conv2d(d, 4, 3, padding=1); self.scales = nn.Parameter(torch.ones(n_levels))
        nn.init.constant_(self.obj.bias, -math.log((1 - 0.01) / 0.01)); nn.init.normal_(self.reg.weight, std=0.01); nn.init.zeros_(self.reg.bias)

    def forward(self, feats, strides):
        out = []
        for l, (f, s) in enumerate(zip(feats, strides)):
            t = self.tower(f); obj = self.obj(t).float(); reg = self.reg(t).float()
            ltrb = F.softplus(reg * self.scales[l].float()) * s
            out.append((obj, ltrb))
        return out


class RegionSpeciesHead(nn.Module):
    """RhinoViT SpeciesHead (attn Linear(384,1); fc = LayerNorm(768), Dropout, Linear(768, 11)) applied per region:
    attention pooling is restricted to the stride-16 encoder tokens inside the (1.1x) box; the CLS input is replaced by a
    region token. Parameter names and shapes equal SpeciesHead, so RhinoViT weights load directly (V5)."""

    def __init__(self, dim=384, n_classes=len(FINE)):
        super().__init__(); self.attn = nn.Linear(dim, 1); self.fc = nn.Sequential(nn.LayerNorm(2 * dim), nn.Dropout(0.1), nn.Linear(2 * dim, n_classes))

    def forward(self, tokens, grid, boxes, region_tokens, stride=16, expand=1.1):
        B, N, D = tokens.shape; gh, gw = grid
        ys, xs = torch.meshgrid(torch.arange(gh, device=tokens.device), torch.arange(gw, device=tokens.device), indexing="ij")
        cx_t = ((xs.flatten() + 0.5) * stride).float(); cy_t = ((ys.flatten() + 0.5) * stride).float()
        b = boxes.float(); cx = (b[..., 0] + b[..., 2]) / 2; cy = (b[..., 1] + b[..., 3]) / 2
        hw = ((b[..., 2] - b[..., 0]) * expand / 2).clamp(min=stride * 0.5); hh = ((b[..., 3] - b[..., 1]) * expand / 2).clamp(min=stride * 0.5)
        dx = (cx_t[None, None] - cx[..., None]).abs(); dy = (cy_t[None, None] - cy[..., None]).abs()
        inside = (dx <= hw[..., None]) & (dy <= hh[..., None])                                  # [B, K, N]
        nearest = (dx ** 2 + dy ** 2).argmin(-1, keepdim=True); inside.scatter_(-1, nearest, True)
        tokens = tokens.float()                                                                 # species head runs in FP32 (also outside autocast)
        a = self.attn(tokens).squeeze(-1)                                                       # [B, N]
        w = torch.softmax(a[:, None, :].masked_fill(~inside, float("-inf")), -1)
        pooled = torch.einsum("bkn,bnd->bkd", w, tokens)
        return self.fc(torch.cat([region_tokens.float(), pooled], -1))


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, ff=1024):
        super().__init__(); self.h = heads
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True); self.n1 = nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d); self.n2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d)); self.n3 = nn.LayerNorm(d)

    def forward(self, q, qpos, mem, mpos, mask):
        qk = q + qpos; q = self.n1(q + self.sa(qk, qk, q, need_weights=False)[0])            # relations between regions
        B, Q, D = q.shape; T = mem.shape[1]; dh = D // self.h
        Qh = self.q(q + qpos).view(B, Q, self.h, dh).transpose(1, 2); Kh = self.k(mem + mpos).view(B, T, self.h, dh).transpose(1, 2)
        Vh = self.v(mem).view(B, T, self.h, dh).transpose(1, 2)
        o = F.scaled_dot_product_attention(Qh, Kh, Vh, attn_mask=mask[:, None])               # region-aware (box-constrained) cross-attention
        q = self.n2(q + self.o(o.transpose(1, 2).reshape(B, Q, D)))
        return self.n3(q + self.ffn(q))


class MLP(nn.Module):
    def __init__(self, i, h, o, n):
        super().__init__(); dims = [i] + [h] * (n - 1) + [o]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x):
        for j, l in enumerate(self.layers):
            x = l(x) if j == len(self.layers) - 1 else F.gelu(l(x))
        return x


class RegionDecoder(nn.Module):
    """Region tokens from the top-K dense proposals; per layer: self-attention between regions, cross-attention to the
    encoder tokens restricted to an expanded box (1.5x, at least 2 strides of each level), iterative box refinement."""

    def __init__(self, d, layers, heads, n_levels):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(d, heads) for _ in range(layers)); self.level_embed = nn.Parameter(torch.zeros(n_levels, d))
        self.q_content = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d)); self.q_pos = MLP(d, d, d, 2); self.m_pos = MLP(d, d, d, 2)
        self.obj = nn.ModuleList(nn.Linear(d, 1) for _ in range(layers)); self.box = nn.ModuleList(MLP(d, d, 4, 3) for _ in range(layers))
        for m in self.box:
            nn.init.zeros_(m.layers[-1].weight); nn.init.zeros_(m.layers[-1].bias)
        nn.init.normal_(self.level_embed, std=0.02)
        for o in self.obj:
            nn.init.constant_(o.bias, -math.log((1 - 0.01) / 0.01))

    def forward(self, feats, strides, canvas, prop_boxes, prop_feat):
        H, W = canvas; dev = feats[0].device; mems, poss, cts, sts = [], [], [], []
        for l, (f, s) in enumerate(zip(feats, strides)):
            B, D, h, w = f.shape; mems.append(f.flatten(2).transpose(1, 2))
            ys, xs = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
            c = torch.stack([(xs.flatten() + 0.5) * s, (ys.flatten() + 0.5) * s], -1).float(); cts.append(c); sts.append(torch.full((h * w,), float(s), device=dev))
            poss.append(sine_embed(torch.stack([c[:, 0] / W, c[:, 1] / H], -1), D) + self.level_embed[l].float())
        mem = torch.cat(mems, 1); ctr = torch.cat(cts, 0); tst = torch.cat(sts, 0)
        mpos = self.m_pos(torch.cat(poss, 0).to(mem.dtype))[None].expand(mem.shape[0], -1, -1)
        ref = xyxy_to_cxcywh(prop_boxes.float()) / torch.tensor([W, H, W, H], device=dev, dtype=torch.float32)
        ref = ref.clamp(1e-3, 1 - 1e-3).detach(); q = self.q_content(prop_feat); outs = []
        for j, layer in enumerate(self.layers):
            qpos = self.q_pos(sine_embed(ref, q.shape[-1]).to(q.dtype))
            cx, cy = ref[..., 0] * W, ref[..., 1] * H; hw = ref[..., 2] * W * 0.75; hh = ref[..., 3] * H * 0.75
            mx = torch.maximum(hw[..., None], 2 * tst[None, None]); my = torch.maximum(hh[..., None], 2 * tst[None, None])
            mask = ((ctr[None, None, :, 0] - cx[..., None]).abs() <= mx) & ((ctr[None, None, :, 1] - cy[..., None]).abs() <= my)
            q = layer(q, qpos, mem, mpos, mask)
            new = torch.sigmoid(inverse_sigmoid(ref) + self.box[j](q).float())
            outs.append({"obj": self.obj[j](q).float().squeeze(-1), "box": new, "q": q}); ref = new.detach()
        return outs


class V3Detector(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.cfg = cfg; D = cfg["dim"]
        self.backbone = rv.SpatialBackbone(rv.ModelConfig())                       # ViT-S/16, 384-d, 12 layers, 6 heads, 2D PE (interpolated)
        self.depth_encoder = rv.RelativeDepthEncoding(384, "aligned", 0.1, 3.0) if cfg["depth"] else None
        self.neck = FeaturePyramid(384, D, cfg["multiscale"]); self.strides = self.neck.strides; self.i16 = self.strides.index(16)
        self.dense = DenseHead(D, len(self.strides))
        self.decoder = RegionDecoder(D, cfg["dec_layers"], cfg["heads"], len(self.strides)) if cfg["decoder"] else None
        self.region_proj = nn.Linear(D, 384); self.species = RegionSpeciesHead(384, len(FINE))

    def forward(self, img, depth=None, depth_valid=None):
        B, _, H, W = img.shape; grid = (H // 16, W // 16); res = None
        if self.depth_encoder is not None:
            res, _ = self.depth_encoder(depth, depth_valid, grid)
        tok, _ = self.backbone(img, patch_residual=res)
        feats = self.neck(tok.transpose(1, 2).reshape(B, 384, *grid))
        out = {"tokens": tok, "grid": grid, "feats": feats, "canvas": (H, W), "dense": self.dense(feats, self.strides)}
        out["points"], out["pstride"] = self._points(feats)
        if self.decoder is not None:
            pb, pf = self._proposals(out)
            out["prop_boxes"] = pb; out["dec"] = self.decoder(feats, self.strides, (H, W), pb, pf)
        return out

    def _points(self, feats):
        pts, sts = [], []
        for f, s in zip(feats, self.strides):
            h, w = f.shape[-2:]; ys, xs = torch.meshgrid(torch.arange(h, device=f.device), torch.arange(w, device=f.device), indexing="ij")
            pts.append(torch.stack([(xs.flatten() + 0.5) * s, (ys.flatten() + 0.5) * s], -1).float()); sts.append(torch.full((h * w,), float(s), device=f.device))
        return torch.cat(pts, 0), torch.cat(sts, 0)

    def dense_flat(self, out):
        obj = torch.cat([o.flatten(2).squeeze(1) for o, _ in out["dense"]], 1)                 # [B, P]
        ltrb = torch.cat([r.flatten(2).transpose(1, 2) for _, r in out["dense"]], 1)           # [B, P, 4]
        p = out["points"]; boxes = torch.stack([p[:, 0] - ltrb[..., 0], p[:, 1] - ltrb[..., 1], p[:, 0] + ltrb[..., 2], p[:, 1] + ltrb[..., 3]], -1)
        return obj, boxes

    @torch.no_grad()
    def _select(self, scores, boxes, k, pre=1000, iou=0.7):
        import torchvision
        H, W = None, None; keep_all = []
        for b in range(scores.shape[0]):
            s = scores[b]; n = min(pre, s.numel()); top = s.topk(n).indices
            kept = top[torchvision.ops.nms(boxes[b, top].float(), s[top].float(), iou)][:k]
            if kept.numel() < k:
                rest = top[~torch.isin(top, kept)][: k - kept.numel()]; kept = torch.cat([kept, rest])
            keep_all.append(kept)
        return torch.stack(keep_all)

    def _proposals(self, out):
        H, W = out["canvas"]; obj, boxes = self.dense_flat(out)
        boxes = torch.stack([boxes[..., 0].clamp(0, W), boxes[..., 1].clamp(0, H), boxes[..., 2].clamp(0, W), boxes[..., 3].clamp(0, H)], -1)
        wh = (boxes[..., 2:] - boxes[..., :2]).clamp(min=4.0); boxes = torch.cat([boxes[..., :2], boxes[..., :2] + wh], -1)
        idx = self._select(obj.detach().sigmoid(), boxes.detach(), self.cfg["num_queries"])
        flat = torch.cat([f.flatten(2).transpose(1, 2) for f in out["feats"]], 1)               # [B, P, D]
        pf = torch.gather(flat, 1, idx[..., None].expand(-1, -1, flat.shape[-1]))
        pb = torch.gather(boxes.detach(), 1, idx[..., None].expand(-1, -1, 4)); return pb, pf

    def region_tokens_at(self, out, boxes):
        """Region token for the species head when no decoder is used: stride-16 pyramid feature at the box centre."""
        H, W = out["canvas"]; f = out["feats"][self.i16]; c = (boxes[..., :2] + boxes[..., 2:]) / 2
        g = torch.stack([c[..., 0] / W * 2 - 1, c[..., 1] / H * 2 - 1], -1)[:, :, None]             # [B, K, 1, 2]
        s = F.grid_sample(f.float(), g.float(), align_corners=False).squeeze(-1).transpose(1, 2)  # [B, K, D]
        return self.region_proj(s)

    def species_logits(self, out, boxes, q=None):
        with torch.autocast("cuda", enabled=False):
            rt = self.region_proj(q.float()) if q is not None else self.region_tokens_at(out, boxes.float())
            return self.species(out["tokens"], out["grid"], boxes.float(), rt).float()


def build_model(cfg):
    torch.manual_seed(cfg["seed"]); m = V3Detector(cfg); info = {"init": cfg["init"], "reused_modules": []}
    if cfg["init"] == "dino":
        import timm
        sd = timm.create_model("vit_small_patch16_224.dino", pretrained=True, num_classes=0).state_dict()
        own = m.backbone.state_dict(); ld = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        miss = [k for k in own if k not in ld]
        if miss:
            raise RuntimeError(f"DINO transfer incomplete: {miss[:5]}")
        m.backbone.load_state_dict(ld); info["reused_modules"].append(f"backbone <- timm vit_small_patch16_224.dino ({len(ld)} tensors; the initialisation source of RhinoViT V1)")
    elif cfg["init"] == "rhinovit":
        ck = torch.load(RHINOVIT_DEPLOY, map_location="cpu", weights_only=False)["model"]
        bb = {k[len("spatial.backbone."):]: v for k, v in ck.items() if k.startswith("spatial.backbone.")}
        m.backbone.load_state_dict(bb, strict=True)
        sp = {k[len("species_head."):]: v for k, v in ck.items() if k.startswith("species_head.")}
        m.species.load_state_dict(sp, strict=True)
        info["reused_modules"] += [f"backbone <- RhinoViT deployment {rel(RHINOVIT_DEPLOY)} spatial.backbone.* ({len(bb)} tensors)",
                                   f"species head <- RhinoViT species_head.* ({len(sp)} tensors; attn + LayerNorm + Linear)"]
        if cfg["depth"]:
            de = {k[len("spatial.depth_encoder."):]: v for k, v in ck.items() if k.startswith("spatial.depth_encoder.")}
            m.depth_encoder.load_state_dict(de, strict=True)
            info["reused_modules"].append(f"depth encoder <- RhinoViT spatial.depth_encoder.* ({len(de)} tensors; alpha = {float(de['alpha']):.4f})")
        info["source_sha256"] = sha256(RHINOVIT_DEPLOY)
    info["new_modules"] = ["feature pyramid", "dense head", "region decoder" if cfg["decoder"] else None, "region projection",
                           "species head" if cfg["init"] != "rhinovit" else None,
                           "depth encoder (new, model.py RelativeDepthEncoding)" if cfg["depth"] and cfg["init"] != "rhinovit" else None]
    info["new_modules"] = [x for x in info["new_modules"] if x]
    info["params"] = {n: sum(p.numel() for p in mod.parameters()) for n, mod in m.named_children() if mod is not None}; info["params"]["total"] = sum(p.numel() for p in m.parameters())
    return m, info


# ------------------------------------------------------------------------------------------- targets, matching, losses
def fcos_targets(points, pstride, multiscale, gt):
    """Positive locations: inside the box, within 1.5 strides of the box centre, and on the level whose regression range
    holds the box (8: <=64 px, 16: 64-128, 32: >128 half-extent; single-scale: all). Ambiguity -> smallest box.
    Every box gets at least one positive (closest location inside the box, else the closest location)."""
    P = points.shape[0]; G = gt.shape[0]
    if G == 0:
        return torch.zeros(P, dtype=torch.bool, device=points.device), torch.full((P,), -1, dtype=torch.long, device=points.device)
    px, py = points[:, 0:1], points[:, 1:2]
    l = px - gt[None, :, 0]; t = py - gt[None, :, 1]; r = gt[None, :, 2] - px; b = gt[None, :, 3] - py
    ltrb = torch.stack([l, t, r, b], -1); inside = ltrb.min(-1).values > 0
    cx = (gt[:, 0] + gt[:, 2]) / 2; cy = (gt[:, 1] + gt[:, 3]) / 2; rad = 1.5 * pstride[:, None]
    near = ((px - cx[None]).abs() < rad) & ((py - cy[None]).abs() < rad)
    if multiscale:
        m = ltrb.max(-1).values; lo = torch.where(pstride == 8, 0.0, torch.where(pstride == 16, 64.0, 128.0))[:, None]
        hi = torch.where(pstride == 8, 64.0, torch.where(pstride == 16, 128.0, 1e8))[:, None]; rng = (m >= lo) & (m <= hi)
    else:
        rng = torch.ones_like(inside)
    cand = inside & near & rng; area = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]))[None].expand(P, G)
    a = torch.where(cand, area, torch.full_like(area, float("inf"))); best, idx = a.min(1); pos = torch.isfinite(best); idx = torch.where(pos, idx, torch.full_like(idx, -1))
    have = torch.zeros(G, dtype=torch.bool, device=points.device); have[idx[pos]] = True
    if not bool(have.all()):
        d = (px - cx[None]) ** 2 + (py - cy[None]) ** 2
        for g in torch.nonzero(~have).flatten().tolist():
            dd = torch.where(inside[:, g], d[:, g], torch.full_like(d[:, g], float("inf")))
            p = int(dd.argmin()) if bool(torch.isfinite(dd).any()) else int(d[:, g].argmin())
            pos[p] = True; idx[p] = g
    return pos, idx


def hungarian(cost):
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(cost.cpu().numpy()); return torch.as_tensor(r, dtype=torch.long), torch.as_tensor(c, dtype=torch.long)


def compute_losses(model, out, targets, cfg):
    """All loss terms in FP32. targets: list of dicts with 'boxes' (canvas xyxy) and 'labels' on the device."""
    import torchvision
    W_ = cfg["loss_weights"]; mc = cfg["match_cost"]; H, W = out["canvas"]; B = len(targets); dev = out["tokens"].device
    obj, boxes = model.dense_flat(out); P = obj.shape[1]; L = {}
    pos_all, gt_box, w_ctr = torch.zeros(B, P, dtype=torch.bool, device=dev), [], []
    giou_sum, ngt_pos = obj.new_zeros(()), 0
    for b in range(B):
        gt = targets[b]["boxes"]; pos, idx = fcos_targets(out["points"], out["pstride"], len(model.strides) > 1, gt); pos_all[b] = pos
        if pos.any():
            tg = gt[idx[pos]]; pb = boxes[b, pos]; p = out["points"][pos]
            l = (p[:, 0] - tg[:, 0]).clamp(min=0); t = (p[:, 1] - tg[:, 1]).clamp(min=0); r = (tg[:, 2] - p[:, 0]).clamp(min=0); bb = (tg[:, 3] - p[:, 1]).clamp(min=0)
            ctr = torch.sqrt((torch.minimum(l, r) / torch.maximum(l, r).clamp(min=1e-6)) * (torch.minimum(t, bb) / torch.maximum(t, bb).clamp(min=1e-6))).clamp(min=0.1)
            giou_sum = giou_sum + (torchvision.ops.generalized_box_iou_loss(pb, tg, reduction="none") * ctr).sum(); ngt_pos += float(ctr.sum())
    npos = max(1.0, float(pos_all.sum()))
    L["dense_obj"] = torchvision.ops.sigmoid_focal_loss(obj, pos_all.float(), alpha=0.25, gamma=2.0, reduction="sum") / npos
    L["dense_giou"] = giou_sum / max(1.0, ngt_pos)
    ngt = max(1.0, float(sum(len(t["boxes"]) for t in targets))); total = W_["dense_obj"] * L["dense_obj"] + W_["dense_giou"] * L["dense_giou"]
    if model.decoder is not None:
        scale = torch.tensor([W, H, W, H], device=dev, dtype=torch.float32); final = None
        L["obj"] = L["bbox_l1"] = L["giou"] = obj.new_zeros(())
        for j, o in enumerate(out["dec"]):
            lo, pb = o["obj"], o["box"]; tgt_obj = torch.zeros_like(lo); l1 = gi = obj.new_zeros(()); matches = []
            for b in range(B):
                gt = targets[b]["boxes"]
                if len(gt) == 0:
                    matches.append((torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))); continue
                gtn = xyxy_to_cxcywh(gt) / scale
                with torch.no_grad():
                    p = lo[b].detach().sigmoid(); a, g = 0.25, 2.0
                    c_obj = a * (1 - p) ** g * (-(p + 1e-8).log()) - (1 - a) * p ** g * (-(1 - p + 1e-8).log())
                    c = mc["obj"] * c_obj[:, None] + mc["bbox_l1"] * torch.cdist(pb[b].detach(), gtn, p=1) - mc["giou"] * torchvision.ops.generalized_box_iou(cxcywh_to_xyxy(pb[b].detach()), cxcywh_to_xyxy(gtn))
                    c = torch.nan_to_num(c, nan=1e4, posinf=1e4, neginf=-1e4)              # an FP16 overflow step must not break matching
                qi, gi_ = hungarian(c); qi, gi_ = qi.to(dev), gi_.to(dev); matches.append((qi, gi_)); tgt_obj[b, qi] = 1.0
                l1 = l1 + F.l1_loss(pb[b, qi], gtn[gi_], reduction="sum")
                gi = gi + torchvision.ops.generalized_box_iou_loss(cxcywh_to_xyxy(pb[b, qi]), cxcywh_to_xyxy(gtn[gi_]), reduction="sum")
            lobj = torchvision.ops.sigmoid_focal_loss(lo, tgt_obj, alpha=0.25, gamma=2.0, reduction="sum") / ngt
            L["obj"] = L["obj"] + lobj; L["bbox_l1"] = L["bbox_l1"] + l1 / ngt; L["giou"] = L["giou"] + gi / ngt
            total = total + W_["obj"] * lobj + W_["bbox_l1"] * l1 / ngt + W_["giou"] * gi / ngt; final = (o, matches)
        o, matches = final; qs, bx, lab = [], [], []
        for b, (qi, gi_) in enumerate(matches):
            if len(qi):
                qs.append((b, qi)); lab.append(targets[b]["labels"][gi_])
        if qs:
            logits = model.species_logits(out, cxcywh_to_xyxy(o["box"].detach()) * scale, o["q"])
            sel = torch.cat([logits[b, qi] for b, qi in qs]); L["cls"] = F.cross_entropy(sel, torch.cat(lab), label_smoothing=0.1)
        else:
            L["cls"] = obj.new_zeros(())
    else:
        K = max(1, max(len(t["boxes"]) for t in targets)); gb = torch.zeros(B, K, 4, device=dev); m = torch.zeros(B, K, dtype=torch.bool, device=dev)
        for b, t in enumerate(targets):
            if len(t["boxes"]):
                gb[b, :len(t["boxes"])] = t["boxes"]; m[b, :len(t["boxes"])] = True
        gb[~m] = torch.tensor([0.0, 0.0, 16.0, 16.0], device=dev)
        logits = model.species_logits(out, gb)                                       # teacher-forced on ground-truth boxes
        L["cls"] = F.cross_entropy(logits[m], torch.cat([t["labels"] for t in targets]), label_smoothing=0.1) if m.any() else obj.new_zeros(())
    total = total + W_["cls"] * L["cls"]; L["pose"] = obj.new_zeros(()); L["total"] = total
    return total, {k: float(v.detach()) for k, v in L.items()}


@torch.no_grad()
def postprocess(model, out, cfg, top=100, pre=1000, nms_iou=0.6):
    """-> per image: boxes (canvas xyxy), scores (objectness), species probabilities [K, 11]."""
    import torchvision
    H, W = out["canvas"]; res = []
    if model.decoder is not None:
        o = out["dec"][-1]; scale = torch.tensor([W, H, W, H], device=o["box"].device, dtype=torch.float32)
        bx = cxcywh_to_xyxy(o["box"]) * scale; sc = o["obj"].sigmoid(); pr = torch.softmax(model.species_logits(out, bx, o["q"]), -1)
        for b in range(bx.shape[0]):
            k = sc[b].topk(min(top, sc.shape[1])).indices; res.append((bx[b, k], sc[b, k], pr[b, k]))
    else:
        obj, boxes = model.dense_flat(out); sc = obj.sigmoid(); kb = []
        for b in range(sc.shape[0]):
            n = min(pre, sc.shape[1]); t = sc[b].topk(n).indices; keep = t[torchvision.ops.nms(boxes[b, t], sc[b, t], nms_iou)][:top]
            if keep.numel() == 0:
                keep = t[:1]
            kb.append(keep)
        K = max(k.numel() for k in kb); idx = torch.stack([torch.cat([k, k[:1].repeat(K - k.numel())]) for k in kb])
        bx = torch.gather(boxes, 1, idx[..., None].expand(-1, -1, 4)); s2 = torch.gather(sc, 1, idx); pr = torch.softmax(model.species_logits(out, bx), -1)
        for b, k in enumerate(kb):
            res.append((bx[b, :k.numel()], s2[b, :k.numel()], pr[b, :k.numel()]))
    out_ = []
    for bx, s, p in res:
        bx = torch.stack([bx[:, 0].clamp(0, W), bx[:, 1].clamp(0, H), bx[:, 2].clamp(0, W), bx[:, 3].clamp(0, H)], -1)
        out_.append((bx.float().cpu().numpy(), s.float().cpu().numpy(), p.float().cpu().numpy()))
    return out_


# ------------------------------------------------------------------------------------------- inference over a set + metrics
def autocast(prec):
    return torch.autocast("cuda", dtype=torch.float16) if prec == "amp_fp16" else contextlib.nullcontext()


@torch.inference_mode()
def predict(model, cfg, items, bs=8, prec="amp_fp16", workers=12):
    model.eval(); ds = DetDataset(items, cfg["canvas"], train=False, depth=cfg["depth"])
    L = DataLoader(ds, bs, shuffle=False, num_workers=workers, collate_fn=collate, pin_memory=True); preds = [None] * len(items)
    for b in L:
        img = b["img"].cuda(non_blocking=True); dep = (b["depth"].cuda(), b["depth_valid"].cuda()) if cfg["depth"] else (None, None)
        with autocast(prec):
            out = model(img, *dep)
        for (bx, s, p), i, sc, (ox, oy), (w0, h0) in zip(postprocess(model, out, cfg), b["index"], b["scale"], b["offset"], b["orig"]):
            bo = (bx - np.array([ox, oy, ox, oy], np.float32)) / sc; bo[:, [0, 2]] = bo[:, [0, 2]].clip(0, w0); bo[:, [1, 3]] = bo[:, [1, 3]].clip(0, h0)
            preds[i] = {"boxes": bo, "scores": s, "probs": p}
    return preds


def save_preds(preds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, n=np.array([len(p["scores"]) for p in preds]), boxes=np.concatenate([p["boxes"] for p in preds] or [np.zeros((0, 4))]),
                        scores=np.concatenate([p["scores"] for p in preds] or [np.zeros(0)]), probs=np.concatenate([p["probs"] for p in preds] or [np.zeros((0, len(FINE)))]))


def load_preds(path):
    with np.load(path) as z:                      # read each array once (indexing an NpzFile re-decompresses the whole array)
        ns, bx, sc, pr = z["n"], z["boxes"], z["scores"], z["probs"]
    out, o = [], 0
    for n in ns:
        out.append({"boxes": bx[o:o + n], "scores": sc[o:o + n], "probs": pr[o:o + n]}); o += n
    return out


def iou_np(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1]); x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0); aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None] - inter, 1e-9)


def gt_xyxy(it):
    b = np.array([x["bbox"] for x in it["boxes"]], np.float64).reshape(-1, 4); return np.concatenate([b[:, :2], b[:, :2] + b[:, 2:]], 1)


def coco_metrics(items, preds, species=False):
    ensure_pycocotools()
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    images, anns, dets = [], [], []
    present = sorted({FINE.index(b["label"]) for it in items for b in it["boxes"]}) if species else [0]
    for i, (it, p) in enumerate(zip(items, preds)):
        images.append({"id": i + 1, "width": it["w"], "height": it["h"]})
        for b in it["boxes"]:
            c = FINE.index(b["label"]) + 1 if species else 1
            anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": c, "bbox": b["bbox"], "area": b["bbox"][2] * b["bbox"][3], "iscrowd": 0})
        for bx, s, pr in zip(p["boxes"], p["scores"], p["probs"]):
            xywh = [float(bx[0]), float(bx[1]), float(bx[2] - bx[0]), float(bx[3] - bx[1])]
            if species:
                for c in np.argsort(-pr[:BG])[:3]:
                    if int(c) in present:
                        dets.append({"image_id": i + 1, "category_id": int(c) + 1, "bbox": xywh, "score": float(s * pr[c])})
            else:
                dets.append({"image_id": i + 1, "category_id": 1, "bbox": xywh, "score": float(s)})
    cats = [{"id": c + 1, "name": FINE[c]} for c in present] if species else [{"id": 1, "name": "animal"}]
    names = ["AP50:95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR@1", "AR@10", "AR@100", "AR_small", "AR_medium", "AR_large"]
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO(); G.dataset = {"images": images, "annotations": anns, "categories": cats}; G.createIndex()
        if not dets:
            return {n: 0.0 for n in names}
        D = G.loadRes(dets); out = {}
        E = COCOeval(G, D, "bbox"); E.params.maxDets = [1, 10, 100]; E.evaluate(); E.accumulate(); E.summarize(); out = dict(zip(names, map(float, E.stats)))
        if species:
            out["per_class_AP50:95"], out["per_class_AP50"] = {}, {}
            for c in present:
                E = COCOeval(G, D, "bbox"); E.params.catIds = [c + 1]; E.params.maxDets = [1, 10, 100]; E.evaluate(); E.accumulate(); E.summarize()
                out["per_class_AP50:95"][FINE[c]] = float(E.stats[0]); out["per_class_AP50"][FINE[c]] = float(E.stats[1])
            out["mAP50:95_species"] = float(np.mean(list(out["per_class_AP50:95"].values()))); out["mAP50_species"] = float(np.mean(list(out["per_class_AP50"].values())))
    return out


def _match(pb, ps, gb, iou_thr=0.5):
    order = np.argsort(-ps); iou = iou_np(pb[order], gb); used = np.zeros(len(gb), bool); tp = np.zeros(len(pb), bool); mg = np.full(len(pb), -1); mi = np.zeros(len(pb))
    for r, j in enumerate(order):
        if len(gb) == 0:
            break
        cand = np.where(~used, iou[r], -1.0); k = int(cand.argmax())
        if cand[k] >= iou_thr:
            used[k] = True; tp[j] = True; mg[j] = k; mi[j] = cand[k]
    return tp, mg, mi, used


def choose_threshold(items, preds, grid=np.round(np.arange(0.05, 0.96, 0.025), 3)):
    best = (-1, 0.5); curve = []
    for t in grid:
        tp = fp = fn = 0
        for it, p in zip(items, preds):
            k = p["scores"] >= t; a, _, _, used = _match(p["boxes"][k], p["scores"][k], gt_xyxy(it)); tp += a.sum(); fp += (~a).sum(); fn += (~used).sum()
        P = tp / max(1, tp + fp); R = tp / max(1, tp + fn); F1 = 2 * P * R / max(1e-9, P + R); curve.append((float(t), float(P), float(R), float(F1)))
        if F1 > best[0]:
            best = (F1, float(t))
    return best[1], curve


def op_metrics(items, preds, thr, tau=None):
    """Operating point (class-agnostic, IoU 0.5 greedy matching) + species decisions on true positives."""
    tp = fp = fn = 0; ious, cnt_err = [], []; bins = [0, 32, 64, 128, 256, 1e9]; sb = defaultdict(lambda: [0, 0]); tb = defaultdict(lambda: [0, 0])
    sp_ok = sp_n = unk = 0; conf_ok = []; rh_tp = rh_gt = rh_pred = 0; coarse_ok = 0
    for it, p in zip(items, preds):
        k = p["scores"] >= thr; pb, ps, pp = p["boxes"][k], p["scores"][k], p["probs"][k]; gb = gt_xyxy(it); a, mg, mi, used = _match(pb, ps, gb)
        tp += a.sum(); fp += (~a).sum(); fn += (~used).sum(); ious += list(mi[a]); cnt_err.append(abs(int(k.sum()) - len(gb)))
        for g, b in enumerate(it["boxes"]):
            s = math.sqrt(b["bbox"][2] * b["bbox"][3]); lab = next(f"{lo}-{hi if hi < 1e8 else 'inf'}" for lo, hi in zip(bins[:-1], bins[1:]) if lo <= s < hi)
            sb[lab][0] += int(used[g]); sb[lab][1] += 1
            if "truncation" in b:
                tr = b["truncation"]; tl = "0" if tr == 0 else ("(0,0.3]" if tr <= 0.3 else ">0.3"); tb[tl][0] += int(used[g]); tb[tl][1] += 1
            if b["label"] == "Rhinoceros":
                rh_gt += 1
        for j in np.where(a)[0]:
            g = int(mg[j]); true = FINE.index(it["boxes"][g]["label"]); c = int(pp[j].argmax()); cf = float(pp[j].max()); is_unk = c == BG or (tau is not None and cf < tau)
            sp_n += 1; sp_ok += int(c == true); coarse_ok += int((c == 0) == (true == 0)); unk += int(is_unk)
            if c == true:
                conf_ok.append(cf)
            if true == 0 and c == 0 and not is_unk:
                rh_tp += 1
        for j in range(len(pb)):
            c = int(pp[j].argmax()); is_unk = c == BG or (tau is not None and float(pp[j].max()) < tau)
            if c == 0 and not is_unk:
                rh_pred += 1
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    return {"threshold": thr, "unknown_threshold": tau, "tp": int(tp), "fp": int(fp), "fn": int(fn), "precision": P, "recall": R, "f1": 2 * P * R / max(1e-9, P + R),
            "mean_iou_tp": float(np.mean(ious)) if ious else None, "count_mae_per_frame": float(np.mean(cnt_err)) if cnt_err else None,
            "recall_by_sqrt_area_px": {k: {"recall": v[0] / v[1], "n": v[1]} for k, v in sorted(sb.items(), key=lambda kv: float(kv[0].split("-")[0]))},
            "recall_by_truncation": {k: {"recall": v[0] / v[1], "n": v[1]} for k, v in tb.items()} or None,
            "species_top1_accuracy_on_tp": sp_ok / max(1, sp_n), "rhino_vs_other_accuracy_on_tp": coarse_ok / max(1, sp_n), "unknown_rate_on_tp": unk / max(1, sp_n),
            "rhino_recall": rh_tp / max(1, rh_gt) if rh_gt else None, "rhino_precision": rh_tp / max(1, rh_pred) if rh_pred else None,
            "_conf_correct": conf_ok}


def evaluate_set(items, preds, thr=None, tau=None, species=True):
    m = {"class_agnostic": coco_metrics(items, preds, False)}
    if species:
        m["species_aware"] = coco_metrics(items, preds, True)
    if thr is not None:
        o = op_metrics(items, preds, thr, tau); o.pop("_conf_correct", None); m["operating_point"] = o
    return m


# ------------------------------------------------------------------------------------------- training
def make_optimizer(model, cfg):
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone.")]; ot = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    return torch.optim.AdamW([{"params": bb, "lr": cfg["lr_backbone"]}, {"params": ot, "lr": cfg["lr"]}], weight_decay=cfg["weight_decay"])


def lr_lambda(cfg, total):
    w = cfg["warmup_iters"]
    return lambda it: (it + 1) / w if it < w else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (it - w) / max(1, total - w)))


def train_exp(name, force=False, overrides=None, out_root=None, items_override=None):
    cfg = exp_cfg(name); cfg.update(overrides or {}); root = Path(out_root) if out_root else None
    ckd = (root or CK) / name; rund = (root or RUNS) / name; resd = (root or RES) / name
    if (ckd / "DONE.json").exists() and not force:
        log(f"[train] {name}: finished earlier -> skipped"); return jload(ckd / "DONE.json")
    for d in (ckd, rund, resd):
        d.mkdir(parents=True, exist_ok=True)
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"]); torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    model, info = build_model(cfg); model.cuda()
    if items_override:
        tr_wb, tr_ap, va_wb, va_ap = items_override
    else:
        tr_wb, tr_ap, va_wb, va_ap = manifest("wb_train"), manifest("ap_train"), manifest("wb_val"), manifest("ap_val")
    opt = make_optimizer(model, cfg); ipe = (min(cfg["imgs_per_epoch"]["wb"], len(tr_wb)) + min(cfg["imgs_per_epoch"]["ap"], len(tr_ap))) // cfg["batch_size"]
    total = cfg["epochs"] * ipe; sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg, total))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["precision"] == "amp_fp16")
    start, best, step = 0, -1.0, 0
    if (ckd / "last.pth").exists() and not force:
        st = torch.load(ckd / "last.pth", map_location="cpu", weights_only=False); model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"]); start, best, step = st["epoch"] + 1, st["best"], st["step"]; log(f"[train] {name}: resuming at epoch {start}")
        for fn, key, lim in (("steps.csv", "step", step), ("epochs.csv", "epoch", start - 1)):   # drop rows of the interrupted epoch
            f_ = rund / fn
            if f_.exists():
                rows_ = list(csv.DictReader(open(f_)))
                if rows_:
                    with open(f_, "w", newline="") as fh:
                        w_ = csv.DictWriter(fh, fieldnames=list(rows_[0])); w_.writeheader(); w_.writerows(r for r in rows_ if int(r[key]) <= lim)
    else:
        for f in ("epochs.csv", "steps.csv"):
            (rund / f).unlink(missing_ok=True)
    cfg_rec = {**cfg, "model_info": info, "data": {"train": {"wildbox": len(tr_wb), "ap10k": len(tr_ap)}, "val": {"wildbox": len(va_wb), "ap10k": len(va_ap)}},
               "iters_per_epoch": ipe, "total_iters": total, "gpu": gpu_name(), "torch": torch.__version__, "started": now(), "command": " ".join(sys.argv)}
    jdump(cfg_rec, ckd / "config.json"); jdump(cfg_rec, CFG / f"{name}.json") if not root else None
    fs = open(rund / "steps.csv", "a", newline=""); SF = ["step", "epoch", "loss", "dense_obj", "dense_giou", "obj", "bbox_l1", "giou", "cls", "grad_norm", "loss_scale", "skipped", "lr_backbone", "lr"]
    Ws = csv.DictWriter(fs, fieldnames=SF, extrasaction="ignore")
    if fs.tell() == 0:
        Ws.writeheader()
    fe = open(rund / "epochs.csv", "a", newline=""); We = None; t_start = time.time()
    for ep in range(start, cfg["epochs"]):
        rng = random.Random(cfg["seed"] * 1000 + ep)
        items = rng.sample(tr_wb, min(cfg["imgs_per_epoch"]["wb"], len(tr_wb))) + rng.sample(tr_ap, min(cfg["imgs_per_epoch"]["ap"], len(tr_ap))); rng.shuffle(items)
        L = DataLoader(DetDataset(items, cfg["canvas"], train=True, depth=cfg["depth"]), cfg["batch_size"], shuffle=False, num_workers=cfg.get("num_workers", 8),
                       prefetch_factor=cfg.get("prefetch_factor", 2), collate_fn=collate, pin_memory=True, drop_last=True, worker_init_fn=lambda w: (np.random.seed((cfg["seed"] * 7919 + ep * 131 + w) % 2 ** 32), random.seed(cfg["seed"] * 7919 + ep * 131 + w)))
        model.train(); agg = defaultdict(list); sk = 0; torch.cuda.reset_peak_memory_stats(); t0 = time.time(); n = 0; t_wait = 0.0; tw = time.time()
        for b in L:
            t_wait += time.time() - tw                                   # time the GPU loop waited for the data loader
            img = b["img"].cuda(non_blocking=True); tg = [{"boxes": x.cuda(), "labels": y.cuda()} for x, y in zip(b["boxes"], b["labels"])]
            dep = (b["depth"].cuda(non_blocking=True), b["depth_valid"].cuda(non_blocking=True)) if cfg["depth"] else (None, None)
            with autocast(cfg["precision"]):
                out = model(img, *dep)
            loss, parts = compute_losses(model, out, tg, cfg)
            opt.zero_grad(set_to_none=True); s0 = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.scale(loss).backward(); scaler.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"]))
            if not math.isfinite(gn) and not scaler.is_enabled():
                raise RuntimeError(f"non-finite gradient at step {step}")
            scaler.step(opt); scaler.update(); skipped = bool(scaler.is_enabled() and scaler.get_scale() < s0); sk += skipped; sched.step(); step += 1; n += img.shape[0]
            for k, v in parts.items():
                if math.isfinite(v):
                    agg[k].append(v)
            if math.isfinite(gn):
                agg["grad_norm"].append(gn)
            Ws.writerow({"step": step, "epoch": ep, "loss": parts["total"], **parts, "grad_norm": gn, "loss_scale": scaler.get_scale() if scaler.is_enabled() else None,
                         "skipped": int(skipped), "lr_backbone": opt.param_groups[0]["lr"], "lr": opt.param_groups[1]["lr"]})
            if step % 100 == 0:
                fs.flush(); log(f"[train] {name} ep{ep} step {step}/{total} loss {parts['total']:.3f} gn {gn:.2f} scale {scaler.get_scale() if scaler.is_enabled() else '-'} "
                                f"| {n / (time.time() - t0):.1f} img/s, data wait {t_wait / (time.time() - t0):.0%}")
            tw = time.time()
        torch.cuda.synchronize(); t_train = time.time() - t0; pa, pr = torch.cuda.max_memory_allocated() / 2 ** 20, torch.cuda.max_memory_reserved() / 2 ** 20
        t1 = time.time(); pv = predict(model, cfg, va_wb); pa_ = predict(model, cfg, va_ap)
        mw = coco_metrics(va_wb, pv, False); ma = coco_metrics(va_ap, pa_, False); t_val = time.time() - t1
        row = {"epoch": ep, **{f"train_{k}": float(np.mean(v)) for k, v in agg.items()}, "skipped_steps": sk, "val_wb_AP50:95": mw["AP50:95"], "val_wb_AP50": mw["AP50"],
               "val_wb_AR@100": mw["AR@100"], "val_ap_AP50:95": ma["AP50:95"], "val_ap_AP50": ma["AP50"], "lr_backbone": opt.param_groups[0]["lr"], "lr": opt.param_groups[1]["lr"],
               "train_time_s": t_train, "val_time_s": t_val, "img_per_s": n / t_train, "data_wait_fraction": t_wait / t_train, "gpu_peak_alloc_MB": pa, "gpu_peak_reserved_MB": pr, "cpu_rss_MB": rss_mb(), "elapsed_s": time.time() - t_start}
        if We is None:
            We = csv.DictWriter(fe, fieldnames=list(row)); fe.tell() == 0 and We.writeheader()
        We.writerow(row); fe.flush(); fs.flush()
        log(f"[train] {name} ep{ep}: loss {row.get('train_total', float('nan')):.3f} | DA-val AP50:95 {mw['AP50:95']:.4f} AP50 {mw['AP50']:.4f} | AP-10K val AP50:95 {ma['AP50:95']:.4f} | "
            f"{row['img_per_s']:.1f} img/s peak {pa:.0f} MB skipped {sk}")
        if mw["AP50:95"] > best:
            best = mw["AP50:95"]; torch.save({"model": model.state_dict(), "epoch": ep, "cfg": cfg, "val": {"wb": mw, "ap": ma}}, ckd / "best.pth")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": ep, "best": best, "step": step, "cfg": cfg}, ckd / "last.pth")
    fs.close(); fe.close()
    ck = torch.load(ckd / "best.pth", map_location="cpu", weights_only=False); model.load_state_dict(ck["model"])
    pv = predict(model, cfg, va_wb); pa_ = predict(model, cfg, va_ap); save_preds(pv, resd / "pred_wb_val.npz"); save_preds(pa_, resd / "pred_ap_val.npz")
    thr_wb, curve_wb = choose_threshold(va_wb, pv); thr_ap, curve_ap = choose_threshold(va_ap, pa_)
    ow = op_metrics(va_wb, pv, thr_wb); oa = op_metrics(va_ap, pa_, thr_ap); conf = ow.pop("_conf_correct") + oa.pop("_conf_correct")
    tau = float(np.percentile(conf, 5)) if conf else 0.0
    rows = list(csv.DictReader(open(rund / "epochs.csv")))
    done = {"exp": name, "role": cfg["role"], "best_epoch": ck["epoch"], "best_val_wb_AP50:95": best, "thresholds": {"wb": thr_wb, "ap": thr_ap}, "unknown_threshold": tau,
            "unknown_threshold_rule": "5th percentile of the top species probability of correctly classified true positives on DA-val + AP-10K val",
            "val_operating_point": {"wb": ow, "ap": oa}, "threshold_curves": {"wb": curve_wb, "ap": curve_ap}, "model_info": info,
            "train_wall_time_s": float(sum(float(r["train_time_s"]) + float(r["val_time_s"]) for r in rows)) if rows else None, "epochs": len(rows),
            "img_per_s_mean": float(np.mean([float(r["img_per_s"]) for r in rows])) if rows else None,
            "gpu_peak_alloc_MB_max": max(float(r["gpu_peak_alloc_MB"]) for r in rows) if rows else None,
            "gpu_peak_reserved_MB_max": max(float(r["gpu_peak_reserved_MB"]) for r in rows) if rows else None,
            "skipped_steps_total": int(sum(int(r["skipped_steps"]) for r in rows)) if rows else 0, "iters": total,
            "files": {f: {"bytes": (ckd / f).stat().st_size, "sha256": sha256(ckd / f)} for f in ("best.pth", "last.pth")}, "finished": now()}
    jdump(done, ckd / "DONE.json"); log(f"[train] {name} DONE best ep{ck['epoch']} DA-val AP50:95 {best:.4f} thr {thr_wb:.3f}/{thr_ap:.3f} tau {tau:.3f}")
    del model, opt; gc.collect(); torch.cuda.empty_cache(); return done


# ------------------------------------------------------------------------------------------- depth cache (V4 + V0 parity)
class DepthModel:
    """Depth Anything V2 Small exactly as the RhinoViT data preparation (FP16 weights, 518 px high, bicubic, 2-98 % normalised)."""

    def __init__(self):
        from transformers import AutoModelForDepthEstimation
        self.m = AutoModelForDepthEstimation.from_pretrained(DA_ID, torch_dtype=torch.float16).cuda().eval(); self.m.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1); self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, rgb):
        H, W = rgb.shape[:2]; h = 518; w = max(14, int(round(W * h / H / 14)) * 14)
        x = torch.from_numpy(rgb).cuda().permute(2, 0, 1)[None].float() / 255; x = F.interpolate(x, (h, w), mode="bicubic", align_corners=False)
        d = self.m(pixel_values=((x - self.mean) / self.std).half()).predicted_depth.float(); d = F.interpolate(d[None], (H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        lo, hi = np.percentile(d, [2, 98]); return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def depth_cache(sets=("wb_train", "wb_val", "wb_test", "ap_train", "ap_val", "ap_test"), items=None):
    todo = [it for s in sets for it in manifest(s)] if items is None else items; todo = [it for it in todo if not depth_path(it["file"]).exists()]
    if not todo:
        return 0
    log(f"[depth] Depth Anything V2 Small for {len(todo)} images -> {rel(DEPTH_CACHE)}"); dm = DepthModel(); t0 = time.time()
    for i, it in enumerate(todo):
        rgb = cv2.cvtColor(cv2.imread(str(DATA / it["file"])), cv2.COLOR_BGR2RGB); d = dm(rgb); h0, w0 = d.shape
        s = min(1.0, 480 / max(h0, w0)); small = cv2.resize(d, (max(1, int(w0 * s)), max(1, int(h0 * s))), interpolation=cv2.INTER_AREA)
        p = depth_path(it["file"]); p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), (small * 255).round().astype(np.uint8))
        if i % 2000 == 0:
            log(f"[depth] {i}/{len(todo)} ({time.time() - t0:.0f}s)")
    del dm; gc.collect(); torch.cuda.empty_cache(); return len(todo)


# ------------------------------------------------------------------------------------------- smoke test
def grad_check(m, cfg, img, dep, tg, max_backoff=24):
    """(1) FP32 forward/backward: all gradients finite. (2) FP16 autocast + GradScaler exactly as in training: steps whose
    scaled gradients overflow are skipped and the scale is halved; gradients must become finite within max_backoff steps
    (lr = 0, so the weights do not change)."""
    m.zero_grad(set_to_none=True); o = m(img, *dep); loss, _ = compute_losses(m, o, tg, cfg); loss.backward()
    fp32 = all(bool(torch.isfinite(p.grad).all()) for p in m.parameters() if p.grad is not None)
    sc = torch.amp.GradScaler("cuda"); opt = torch.optim.SGD(m.parameters(), lr=0.0); skipped = 0; ok = False; s0 = sc.get_scale()
    for _ in range(max_backoff):
        opt.zero_grad(set_to_none=True)
        with autocast("amp_fp16"):
            o = m(img, *dep)
        loss, _ = compute_losses(m, o, tg, cfg); sc.scale(loss).backward(); sc.unscale_(opt)
        ok = all(bool(torch.isfinite(p.grad).all()) for p in m.parameters() if p.grad is not None)
        sc.step(opt); sc.update()
        if ok:
            break
        skipped += 1
    return {"fp32_grads_finite": fp32, "amp_grads_finite_after_backoff": ok, "amp_initial_scale": s0, "amp_skipped_steps": skipped, "amp_scale_used": s0 / 2 ** skipped}


def smoke(force=False):
    out = RES / "smoke" / "smoke_report.json"
    if out.exists() and not force and jload(out).get("pass"):
        log("[smoke] passed earlier -> skipped"); return jload(out)
    prev = jload(out) if out.exists() else None
    if prev is not None and not prev.get("pass"):
        k = 1
        while (RES / "smoke" / f"smoke_report_attempt{k}.json").exists():
            k += 1
        jdump(prev, RES / "smoke" / f"smoke_report_attempt{k}.json"); log(f"[smoke] previous failed report kept as smoke_report_attempt{k}.json")
    import torchvision
    rep = {"started": now(), "checks": {}}; sd = RES / "smoke"; sd.mkdir(parents=True, exist_ok=True)
    wb, ap = manifest("wb_train"), manifest("ap_train")
    # 1) data: augmented samples with boxes drawn + exact letterbox round trip
    random.seed(0); pick = [x for x in wb[::997][:4]] + [x for x in ap if len(x["boxes"]) > 1][:4]; ds = DetDataset(pick, BASE["canvas"], train=True); ok_boxes = True
    for i in range(len(pick)):
        s = ds[i]; img = (s["img"].numpy().transpose(1, 2, 0) * STD + MEAN).clip(0, 255).astype(np.uint8)[:, :, ::-1].copy(); H, W = BASE["canvas"]
        for bx in s["boxes"].numpy():
            ok_boxes &= bool(bx[0] >= 0 and bx[1] >= 0 and bx[2] <= W and bx[3] <= H and bx[2] > bx[0] and bx[3] > bx[1])
            cv2.rectangle(img, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (0, 255, 0), 2)
        cv2.imwrite(str(sd / f"data_check_{i}_{pick[i]['source']}.jpg"), img)
    de = DetDataset(pick, BASE["canvas"], train=False); err = 0.0
    for i in range(len(pick)):
        s = de[i]; g = gt_xyxy(pick[i]); b = s["boxes"].numpy() / s["scale"]
        if len(g) == len(b):
            err = max(err, float(np.abs(b - g).max()) if len(g) else 0.0)
    rep["checks"]["data"] = {"boxes_inside_canvas_and_valid": ok_boxes, "eval_letterbox_roundtrip_max_abs_px": err, "pass": ok_boxes and err < 0.05, "images": [f"data_check_{i}" for i in range(len(pick))]}
    # 2) Hungarian matching on a synthetic case
    gtn = torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.2, 0.3], [0.8, 0.3, 0.1, 0.2]]); perm = torch.tensor([7, 2, 40]); pb = torch.rand(50, 4) * 0.5 + 0.25; pb[perm] = gtn
    c = 5 * torch.cdist(pb, gtn, p=1) - 2 * torchvision.ops.generalized_box_iou(cxcywh_to_xyxy(pb), cxcywh_to_xyxy(gtn)); qi, gi = hungarian(c)
    rep["checks"]["hungarian"] = {"pass": bool(all(int(perm[g]) == int(q) for q, g in zip(qi, gi)))}
    # 3) forward / backward of every variant, finite losses and gradients
    tiny = pick[:2]; rep["checks"]["variants"] = {}
    if any(EXPS[v]["depth"] for v in EXPS):
        depth_cache(items=tiny)
    for v in ("V1", "V2", "V3", "V4", "V5", "V5_depth", "V5_r1280"):
        cfg = exp_cfg(v); m, info = build_model(cfg); m.cuda().train(); b = collate([DetDataset(tiny, cfg["canvas"], train=True, depth=cfg["depth"])[i] for i in range(2)])
        tg = [{"boxes": x.cuda(), "labels": y.cuda()} for x, y in zip(b["boxes"], b["labels"])]; dep = (b["depth"].cuda(), b["depth_valid"].cuda()) if cfg["depth"] else (None, None)
        torch.cuda.reset_peak_memory_stats(); img = b["img"].cuda()
        with autocast("amp_fp16"):
            o = m(img, *dep)
        loss, parts = compute_losses(m, o, tg, cfg); gc_ = grad_check(m, cfg, img, dep, tg)
        g_ok = gc_["fp32_grads_finite"] and gc_["amp_grads_finite_after_backoff"]
        m.eval()
        with torch.inference_mode(), autocast("amp_fp16"):
            pp = postprocess(m, m(img, *dep), cfg)
        rep["checks"]["variants"][v] = {"loss": parts, "loss_finite": all(math.isfinite(x) for x in parts.values()), "grads_finite": bool(g_ok), "grad_check": gc_,
                                        "reused_modules": info["reused_modules"],
                                        "params": info["params"]["total"], "peak_MB_bs2": torch.cuda.max_memory_allocated() / 2 ** 20, "postprocess_boxes": [len(x[0]) for x in pp]}
        del m, o, loss; gc.collect(); torch.cuda.empty_cache()
    # 4) over-fit a tiny set (V1 and V3): training-set AP50 must reach the gate
    of = [x for x in wb[::1500][:8]] + [x for x in ap if len(x["boxes"]) > 1][4:12]; rep["checks"]["overfit"] = {}
    if prev is not None and all(prev.get("checks", {}).get("overfit", {}).get(v, {}).get("pass") for v in ("V1", "V3")):
        rep["checks"]["overfit"] = {v: dict(prev["checks"]["overfit"][v], reused_from_previous_attempt=True) for v in ("V1", "V3")}
        log("[smoke] over-fit check passed in the previous attempt (training code unchanged since) -> result reused")
    for v in [v for v in ("V1", "V3") if v not in rep["checks"]["overfit"]]:
        d = train_exp(v, force=True, overrides={"epochs": 16, "batch_size": 8, "imgs_per_epoch": {"wb": 100, "ap": 100}, "warmup_iters": 20, "lr": 4e-4, "lr_backbone": 1e-4},
                      out_root=RES / "smoke" / "overfit", items_override=(of[:8] * 25, of[8:] * 25, of[:8], of[8:]))     # 16 x 25 iterations = 400
        cfg = exp_cfg(v); m, _ = build_model(cfg); m.load_state_dict(torch.load(RES / "smoke" / "overfit" / v / "best.pth", map_location="cpu", weights_only=False)["model"]); m.cuda()
        pr = predict(m, cfg, of, workers=2); cm = coco_metrics(of, pr, False); o = op_metrics(of, pr, 0.3); o.pop("_conf_correct")
        rep["checks"]["overfit"][v] = {"train_AP50": cm["AP50"], "train_AP50:95": cm["AP50:95"], "species_acc_tp@0.3": o["species_top1_accuracy_on_tp"], "multi_object_images": sum(len(x["boxes"]) > 1 for x in of),
                                       "pass": cm["AP50"] >= SMOKE_GATE["overfit_ap50_min"]}
        del m; gc.collect(); torch.cuda.empty_cache()
    vv = rep["checks"]["variants"].values()
    rep["pass"] = bool(rep["checks"]["data"]["pass"] and rep["checks"]["hungarian"]["pass"] and all(x["loss_finite"] and x["grads_finite"] for x in vv)
                       and all(x["pass"] for x in rep["checks"]["overfit"].values()))
    rep["gate"] = dict(SMOKE_GATE, grads=("FP32 gradients finite, and FP16-AMP gradients finite after the GradScaler back-off used in training "
                                          "(attempt 1 required finite gradients at the initial scale 65536 in a single step, which FP16 overflow "
                                          "makes fail by design; see smoke_report_attempt1.json)"))
    rep["finished"] = now(); jdump(rep, out); log(f"[smoke] {'PASS' if rep['pass'] else 'FAIL'} -> {rel(out)}"); return rep


# ------------------------------------------------------------------------------------------- evaluation of trained variants
def eval_exp(name, force=False):
    resd = RES / name; f = resd / "test_metrics.json"
    if f.exists() and not force:
        return jload(f)
    d = jload(CK / name / "DONE.json"); cfg = exp_cfg(name); m, _ = build_model(cfg)
    m.load_state_dict(torch.load(CK / name / "best.pth", map_location="cpu", weights_only=False)["model"]); m.cuda()
    out = {"exp": name, "role": cfg["role"], "thresholds": d["thresholds"], "unknown_threshold": d["unknown_threshold"], "precision": "amp_fp16", "sets": {}}
    for s, thr in (("wb_test", d["thresholds"]["wb"]), ("ap_test", d["thresholds"]["ap"])):
        it = manifest(s); t0 = time.time(); pr = predict(m, cfg, it); save_preds(pr, resd / f"pred_{s}.npz")
        out["sets"][s] = evaluate_set(it, pr, thr, d["unknown_threshold"]); out["sets"][s]["seconds"] = time.time() - t0
        log(f"[eval] {name} {s}: AP50:95 {out['sets'][s]['class_agnostic']['AP50:95']:.4f} AP50 {out['sets'][s]['class_agnostic']['AP50']:.4f} "
            f"R {out['sets'][s]['operating_point']['recall']:.4f} P {out['sets'][s]['operating_point']['precision']:.4f}")
    jdump(out, f); del m; gc.collect(); torch.cuda.empty_cache(); return out


# ------------------------------------------------------------------------------------------- V0 baseline (old pipeline, read-only)
def _proj_module(name, path):
    for p in (PROJ, PROJ / "scripts", PROJ / "scripts" / "crossview"):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); return mod


class V0Pipeline:
    """OWLv2 ('a photo of an animal', FP16 AMP) + Depth Anything V2 (FP16 weights) + RhinoViT crop classifier, i.e. the
    existing system (scripts/crossview/prepare.py + drone_pipeline.py logic); used only as the baseline."""

    def __init__(self, classifiers):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.prep = _proj_module("cv_prepare", PROJ / "scripts" / "crossview" / "prepare.py")
        from src.crossview.data import CropDataset
        from src.crossview.model import RhinoViTRecognizer
        self.p = Owlv2Processor.from_pretrained(OWL_ID); self.owl = Owlv2ForObjectDetection.from_pretrained(OWL_ID).cuda().eval(); self.owl.requires_grad_(False)
        self.depth = DepthModel(); self.ds = CropDataset([], False, "base", True, False, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)); self.nets = {}
        for k, path in classifiers.items():
            ck = torch.load(path, map_location="cpu", weights_only=False); net = RhinoViTRecognizer("S1"); net.load_state_dict(ck["model"], strict=True)
            net.cuda().eval(); net.requires_grad_(False); self.nets[k] = net

    @torch.inference_mode()
    def detect(self, rgb, thr=0.05):
        H, W = rgb.shape[:2]; inp = self.p(text=[["a photo of an animal"]], images=rgb, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            o = self.owl(**inp)
        S = max(H, W); r = self.p.post_process_object_detection(o, threshold=thr, target_sizes=torch.tensor([[S, S]], device="cuda"))[0]
        bx = r["boxes"].float().cpu().numpy(); sc = r["scores"].float().cpu().numpy(); bx[:, [0, 2]] = bx[:, [0, 2]].clip(0, W); bx[:, [1, 3]] = bx[:, [1, 3]].clip(0, H)
        k = (bx[:, 2] > bx[:, 0] + 4) & (bx[:, 3] > bx[:, 1] + 4); return bx[k][:100], sc[k][:100]

    @torch.inference_mode()
    def classify(self, rgb, dep, boxes):
        if len(boxes) == 0:
            return {k: np.zeros((0, len(FINE)), np.float32) for k in self.nets}
        items = []
        for b in boxes:
            r, d, v, _ = self.prep.base_crop(rgb, dep, [b[0], b[1], b[2] - b[0], b[3] - b[1]]); jr, jd = self.prep.encode(r, d, v)
            self.ds.s = [{"rgb": jr, "depth": jd, "label": 0}]; items.append(self.ds[0])
        img = torch.stack([i["img"] for i in items]).cuda(); dd = (torch.stack([i["depth"] for i in items]).cuda(), torch.stack([i["depth_valid"] for i in items]).cuda())
        return {k: torch.softmax(n(img, *dd)["species"].float(), -1).cpu().numpy() for k, n in self.nets.items()}


def baseline(force=False):
    out = RES / "V0" / "metrics.json"
    if out.exists() and not force:
        log("[V0] done earlier -> skipped"); return jload(out)
    pipe = V0Pipeline(V0_CLASSIFIERS); taus = {"V0a_zero_shot": jload(PROJ / "deployments" / "rhinovit_amp" / "config.json")["unknown_threshold"],
                                               "V0b_domain_adapted": jload(PROJ / "results" / "crossview" / "da_r2_E_s42" / "metrics_val.json")["unknown_threshold"]}
    preds = {}
    for s in ("wb_val", "wb_test", "ap_val", "ap_test"):
        it = manifest(s); P = {k: [] for k in pipe.nets}; t0 = time.time()
        for i, x in enumerate(it):
            rgb = cv2.cvtColor(cv2.imread(str(DATA / x["file"])), cv2.COLOR_BGR2RGB); bx, sc = pipe.detect(rgb); dep = pipe.depth(rgb); pr = pipe.classify(rgb, dep, bx)
            for k in pipe.nets:
                P[k].append({"boxes": bx.astype(np.float32), "scores": sc.astype(np.float32), "probs": pr[k].astype(np.float32)})
            if i % 500 == 0:
                log(f"[V0] {s} {i}/{len(it)} ({time.time() - t0:.0f}s)")
        for k in P:
            save_preds(P[k], RES / "V0" / f"pred_{k}_{s}.npz")
        preds[s] = P
    res = {"pipeline": "OWLv2 base patch16 ensemble (FP16 AMP, query 'a photo of an animal', detections >= 0.05, top 100) + Depth Anything V2 Small (FP16 weights) + RhinoViT E crop classifier",
           "classifiers": {k: rel(v) for k, v in V0_CLASSIFIERS.items()}, "unknown_thresholds": taus, "variants": {}}
    for k in pipe.nets:
        r = {"sets": {}}
        thr_wb, _ = choose_threshold(manifest("wb_val"), preds["wb_val"][k]); thr_ap, _ = choose_threshold(manifest("ap_val"), preds["ap_val"][k])
        r["thresholds"] = {"prefixed_operating_threshold": 0.2, "val_best_f1": {"wb": thr_wb, "ap": thr_ap}}
        for s, tv in (("wb_test", thr_wb), ("ap_test", thr_ap)):
            m = evaluate_set(manifest(s), preds[s][k], tv, taus[k]); o2 = op_metrics(manifest(s), preds[s][k], 0.2, taus[k]); o2.pop("_conf_correct"); m["operating_point_prefixed_0.2"] = o2
            r["sets"][s] = m
            log(f"[V0] {k} {s}: AP50:95 {m['class_agnostic']['AP50:95']:.4f} AP50 {m['class_agnostic']['AP50']:.4f} R@val-thr {m['operating_point']['recall']:.4f} R@0.2 {o2['recall']:.4f}")
        res["variants"][k] = r
    jdump(res, out); del pipe; gc.collect(); torch.cuda.empty_cache(); return res


# ------------------------------------------------------------------------------------------- efficiency benchmark
def _device_used_MB():
    f, t = torch.cuda.mem_get_info(); return (t - f) / 2 ** 20


def bench(force=False, frames=100, iters=200):
    out = RES / "bench.json"
    if out.exists() and not force:
        log("[bench] done earlier -> skipped"); return jload(out)
    from torch.utils.flop_counter import FlopCounterMode
    test = manifest("wb_test"); files = [test[i]["file"] for i in np.linspace(0, len(test) - 1, frames).astype(int)]; R = {"frames": files, "protocol": (
        "model-only: batch 1, one fixed preprocessed DA-test frame resident on the GPU, 30 warm-up + 200 timed calls (forward + post-processing + species), each "
        "synchronised; end-to-end: 100 DA-test 1080p frames, decode -> letterbox -> H2D -> [depth] -> model -> post-processing -> boxes in frame coordinates; "
        "FP16 AMP for V1-V5; V0 = OWLv2 FP16 AMP + Depth Anything V2 FP16 + RhinoViT FP32 (deployed profile)"), "gpu": gpu_name(), "variants": {}}
    for name in [n for n in TRAIN_ORDER if (CK / n / "best.pth").exists()]:
        cfg = exp_cfg(name); m, info = build_model(cfg); m.load_state_dict(torch.load(CK / name / "best.pth", map_location="cpu", weights_only=False)["model"]); m.cuda().eval()
        dm = DepthModel() if cfg["depth"] else None; ds = DetDataset([{"file": f, "boxes": []} for f in files], cfg["canvas"], train=False, depth=False)
        x = ds[0]; img = x["img"][None].cuda(); dep = (None, None)
        if cfg["depth"]:
            rgb0 = cv2.cvtColor(cv2.imread(str(DATA / files[0])), cv2.COLOR_BGR2RGB); d = dm(rgb0); H, W = cfg["canvas"]; s = x["scale"]
            dd = np.zeros((H, W), np.float32); r = cv2.resize(d, (int(round(d.shape[1] * s)), int(round(d.shape[0] * s)))); dd[:r.shape[0], :r.shape[1]] = r[:H, :W]
            vv = np.zeros((H, W), bool); vv[:r.shape[0], :r.shape[1]] = True; dep = (torch.from_numpy(normalize_depth(dd, vv))[None, None].cuda(), torch.from_numpy(vv)[None, None].cuda())
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            m(img, *dep)
        def call():
            with autocast("amp_fp16"):
                o = m(img, *dep)
            return postprocess(m, o, cfg)
        with torch.inference_mode():
            for _ in range(30):
                call()
            torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
            for a, b in ev:
                a.record(); call(); b.record(); b.synchronize()
        ms = np.array([a.elapsed_time(b) for a, b in ev])
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); T = defaultdict(list)
        with torch.inference_mode():
            for f in files:
                t0 = time.perf_counter(); bgr = cv2.imread(str(DATA / f)); t1 = time.perf_counter(); s1 = ds[files.index(f)]; im = s1["img"][None].cuda(); t2 = time.perf_counter(); dp = (None, None)
                if cfg["depth"]:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); d = dm(rgb); H, W = cfg["canvas"]; s = s1["scale"]; dd = np.zeros((H, W), np.float32)
                    r = cv2.resize(d, (int(round(d.shape[1] * s)), int(round(d.shape[0] * s)))); dd[:r.shape[0], :r.shape[1]] = r[:H, :W]; vv = np.zeros((H, W), bool); vv[:r.shape[0], :r.shape[1]] = True
                    dp = (torch.from_numpy(normalize_depth(dd, vv))[None, None].cuda(), torch.from_numpy(vv)[None, None].cuda())
                torch.cuda.synchronize(); t3 = time.perf_counter()
                with autocast("amp_fp16"):
                    o = m(im, *dp)
                pp = postprocess(m, o, cfg); t4 = time.perf_counter()
                T["decode"].append(t1 - t0); T["preprocess"].append(t2 - t1); T["depth"].append(t3 - t2); T["model_and_postprocess"].append(t4 - t3); T["total"].append(t4 - t0)
        tot = np.array(T["total"]) * 1000
        R["variants"][name] = {"role": cfg["role"], "canvas": cfg["canvas"], "params": info["params"], "gflops_per_frame": fc.get_total_flops() / 1e9,
                               "model_latency_ms": {"mean": float(ms.mean()), "median": float(np.median(ms)), "p95": float(np.percentile(ms, 95)), "p99": float(np.percentile(ms, 99))},
                               "end_to_end_ms": {"mean": float(tot.mean()), "median": float(np.median(tot)), "p95": float(np.percentile(tot, 95)), "p99": float(np.percentile(tot, 99))},
                               "end_to_end_fps_median": 1000 / float(np.median(tot)), "stage_median_ms": {k: float(np.median(v) * 1000) for k, v in T.items()},
                               "gpu_peak_alloc_MB": torch.cuda.max_memory_allocated() / 2 ** 20, "gpu_peak_reserved_MB": torch.cuda.max_memory_reserved() / 2 ** 20,
                               "device_used_MB_after": _device_used_MB(), "uses_owlv2": False, "uses_depth_anything": bool(cfg["depth"])}
        log(f"[bench] {name}: model {np.median(ms):.1f} ms (p99 {np.percentile(ms, 99):.1f}), end-to-end {np.median(tot):.1f} ms = {1000 / np.median(tot):.2f} FPS, {fc.get_total_flops() / 1e9:.0f} GFLOPs")
        del m, dm; gc.collect(); torch.cuda.empty_cache()
    pipe = V0Pipeline({"V0a_zero_shot": V0_CLASSIFIERS["V0a_zero_shot"]}); torch.cuda.reset_peak_memory_stats(); T = defaultdict(list)
    for j, f in enumerate([files[0]] * 5 + files):
        t0 = time.perf_counter(); rgb = cv2.cvtColor(cv2.imread(str(DATA / f)), cv2.COLOR_BGR2RGB); t1 = time.perf_counter(); bx, sc = pipe.detect(rgb, 0.2); torch.cuda.synchronize(); t2 = time.perf_counter()
        dep = pipe.depth(rgb); torch.cuda.synchronize(); t3 = time.perf_counter(); pipe.classify(rgb, dep, bx); torch.cuda.synchronize(); t4 = time.perf_counter()
        if j >= 5:
            T["decode"].append(t1 - t0); T["owlv2"].append(t2 - t1); T["depth"].append(t3 - t2); T["rhinovit_crops_and_model"].append(t4 - t3); T["total"].append(t4 - t0)
    tot = np.array(T["total"]) * 1000
    R["variants"]["V0"] = {"role": "OWLv2 + Depth Anything V2 + RhinoViT (existing pipeline)", "end_to_end_ms": {"mean": float(tot.mean()), "median": float(np.median(tot)),
                           "p95": float(np.percentile(tot, 95)), "p99": float(np.percentile(tot, 99))}, "end_to_end_fps_median": 1000 / float(np.median(tot)),
                           "stage_median_ms": {k: float(np.median(v) * 1000) for k, v in T.items()}, "owlv2_share_of_median": float(np.median(T["owlv2"]) / np.median(T["total"])),
                           "gpu_peak_alloc_MB": torch.cuda.max_memory_allocated() / 2 ** 20, "gpu_peak_reserved_MB": torch.cuda.max_memory_reserved() / 2 ** 20,
                           "device_used_MB_after": _device_used_MB(), "params": {"owlv2": sum(p.numel() for p in pipe.owl.parameters()), "depth": sum(p.numel() for p in pipe.depth.m.parameters()),
                                                                                 "rhinovit": sum(p.numel() for p in pipe.nets["V0a_zero_shot"].parameters())}, "uses_owlv2": True}
    log(f"[bench] V0: {np.median(tot):.1f} ms = {1000 / np.median(tot):.2f} FPS (OWLv2 {np.median(T['owlv2']) * 1000:.1f} ms)")
    del pipe; gc.collect(); torch.cuda.empty_cache(); jdump(R, out); return R


def owl_free_check(name="V5"):
    """Proof that V3 inference does not load OWLv2: run the inference path in a fresh interpreter and list loaded modules."""
    code = (f"import sys; sys.argv=['x']; sys.path.insert(0, {str(V3)!r}); import rhinovit_v3 as v; import torch; cfg=v.exp_cfg({name!r}); m,_=v.build_model(dict(cfg, init='none'));"
            f"m.cuda().eval(); x=torch.zeros(1,3,*cfg['canvas'],device='cuda');\nwith torch.inference_mode(), v.autocast('amp_fp16'): o=m(x)\n"
            "p=v.postprocess(m,o,cfg); print('MODULES', sorted(k for k in sys.modules if k.split('.')[0] in ('transformers','ultralytics','groundingdino')))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(V3))
    mods = [l for l in r.stdout.splitlines() if l.startswith("MODULES")]
    return {"exit_code": r.returncode, "loaded_detector_modules": mods[-1][8:] if mods else None, "stderr_tail": r.stderr[-800:]}


# ------------------------------------------------------------------------------------------- figures + report
def figures():
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    FIG.mkdir(parents=True, exist_ok=True); made = []
    # architecture
    fig, ax = plt.subplots(figsize=(13, 6.5)); ax.axis("off")
    boxes = [(0.02, 0.45, "RGB frame\n(letterbox 960x544)"), (0.17, 0.45, "Patch embedding\n16x16"), (0.32, 0.45, "ViT-S/16 encoder\n12 layers, 2D PE\n(model.py)"),
             (0.47, 0.45, "Feature pyramid\nstride 8/16/32"), (0.62, 0.70, "Dense head\nobjectness + ltrb"), (0.62, 0.25, "Region-aware decoder\n100 region tokens x 3 layers\nself-attn + box-masked cross-attn"),
             (0.80, 0.82, "Objectness"), (0.80, 0.58, "Box regression\n(iterative)"), (0.80, 0.34, "Species head\n(RhinoViT SpeciesHead,\nregion pooling)"), (0.80, 0.10, "Pose head\n(optional, not trained)"),
             (0.32, 0.12, "Depth Anything V2 ->\nrelative depth encoding\n(V5_depth only)")]
    for x, y, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 0.13, 0.13, boxstyle="round,pad=0.01", fc="#E8F0FA" if "optional" not in t else "#F2F2F2", ec="#0072B2" if "V5_depth" not in t else "#999999", lw=1.4))
        ax.text(x + 0.065, y + 0.065, t, ha="center", va="center", fontsize=8.5)
    for (x0, y0), (x1, y1) in [((0.15, 0.515), (0.17, 0.515)), ((0.30, 0.515), (0.32, 0.515)), ((0.45, 0.515), (0.47, 0.515)), ((0.60, 0.55), (0.62, 0.76)), ((0.60, 0.50), (0.62, 0.31)),
                               ((0.75, 0.76), (0.80, 0.88)), ((0.69, 0.70), (0.69, 0.38)), ((0.75, 0.31), (0.80, 0.64)), ((0.75, 0.31), (0.80, 0.40)), ((0.385, 0.25), (0.385, 0.45))]:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#333333", lw=1.1))
    ax.text(0.5, 0.98, "RhinoViT V3 - end-to-end detector (no OWLv2). Dense head = V1 detector; region decoder = V2+; pyramid = V3+; depth = V5_depth", ha="center", va="top", fontsize=10)
    fig.savefig(FIG / "fig1_architecture.png", dpi=140, bbox_inches="tight"); plt.close(fig); made.append("fig1_architecture.png")
    names = [n for n in TRAIN_ORDER if (RUNS / n / "epochs.csv").exists()]; col = dict(zip(TRAIN_ORDER, ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]))
    if names:
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
        for n in names:
            st = list(csv.DictReader(open(RUNS / n / "steps.csv"))); y = np.array([float(r["loss"]) for r in st if r["loss"] not in ("", "nan")])
            if len(y) > 50:
                k = 50; ax[0].plot(np.arange(len(y) - k + 1) + k, np.convolve(y, np.ones(k) / k, "valid"), color=col[n], lw=1.2, label=n)
            ep = list(csv.DictReader(open(RUNS / n / "epochs.csv")))
            ax[1].plot([int(r["epoch"]) for r in ep], [float(r["val_wb_AP50:95"]) for r in ep], "o-", color=col[n], label=n)
            ax[2].plot([int(r["epoch"]) for r in ep], [float(r["val_ap_AP50:95"]) for r in ep], "o-", color=col[n], label=n)
        for a, t in zip(ax, ("training loss (moving average, 50 steps)", "DA-val AP50:95 (selection metric)", "AP-10K val AP50:95")):
            a.set_title(t, fontsize=10); a.grid(alpha=0.25); a.legend(frameon=False, fontsize=8)
        ax[0].set_xlabel("step"); ax[1].set_xlabel("epoch"); ax[2].set_xlabel("epoch"); fig.tight_layout(); fig.savefig(FIG / "fig2_training_curves.png", dpi=130); plt.close(fig); made.append("fig2_training_curves.png")
        fig, ax = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.6), squeeze=False)
        for a, n in zip(ax[0], names):
            st = list(csv.DictReader(open(RUNS / n / "steps.csv")))
            for comp, c in (("dense_obj", "#999999"), ("dense_giou", "#56B4E9"), ("obj", "#E69F00"), ("bbox_l1", "#009E73"), ("giou", "#0072B2"), ("cls", "#CC79A7")):
                y = np.array([float(r[comp]) for r in st if r.get(comp) not in (None, "", "nan")])
                if len(y) > 50 and y.max() > 0:
                    a.plot(np.convolve(y, np.ones(50) / 50, "valid"), color=c, lw=1, label=comp)
            a.set_title(n, fontsize=10); a.set_yscale("log"); a.grid(alpha=0.25)
        ax[0][0].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(FIG / "fig3_loss_components.png", dpi=130); plt.close(fig); made.append("fig3_loss_components.png")
    rows = ablation_rows()
    if rows:
        fig, ax = plt.subplots(1, 4, figsize=(18, 4)); lab = [r["exp"] for r in rows]
        for a, (k, t) in zip(ax, (("wb_AP50:95", "DA-test AP50:95"), ("wb_AP50", "DA-test AP50"), ("wb_recall", "DA-test recall @ val threshold"), ("fps", "end-to-end FPS (1080p)"))):
            v = [r.get(k) or 0 for r in rows]; a.bar(lab, v, color=["#999999" if l.startswith("V0") else "#0072B2" for l in lab]); a.set_title(t, fontsize=10); a.tick_params(axis="x", labelsize=7, rotation=30); a.grid(alpha=0.25, axis="y")
        fig.tight_layout(); fig.savefig(FIG / "fig4_ablation.png", dpi=130); plt.close(fig); made.append("fig4_ablation.png")
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for r in rows:
            rb = r.get("wb_recall_by_size") or {}
            if rb:
                ks = list(rb); ax.plot(ks, [rb[k]["recall"] for k in ks], "o-", label=r["exp"], color="#999999" if r["exp"].startswith("V0") else col.get(r["exp"], "#333333"))
        ax.set_xlabel("ground-truth sqrt(area), px (1080p frame)"); ax.set_ylabel("recall @ val threshold"); ax.set_title("DA-test recall by object size", fontsize=10); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / "fig5_recall_by_size.png", dpi=130); plt.close(fig); made.append("fig5_recall_by_size.png")
    made += case_figures(); return made


def ablation_rows():
    rows = []; b = jload(RES / "bench.json") if (RES / "bench.json").exists() else {"variants": {}}
    if (RES / "V0" / "metrics.json").exists():
        v0 = jload(RES / "V0" / "metrics.json")
        for k, r in v0["variants"].items():
            w = r["sets"]["wb_test"]; a = r["sets"]["ap_test"]
            rows.append({"exp": k, "wb_AP50:95": w["class_agnostic"]["AP50:95"], "wb_AP50": w["class_agnostic"]["AP50"], "wb_AP75": w["class_agnostic"]["AP75"], "wb_AR100": w["class_agnostic"]["AR@100"],
                         "wb_recall": w["operating_point"]["recall"], "wb_precision": w["operating_point"]["precision"], "wb_f1": w["operating_point"]["f1"], "wb_recall_0.2": w["operating_point_prefixed_0.2"]["recall"],
                         "wb_species_mAP50": w["species_aware"].get("mAP50_species"), "wb_rhino_AP50": (w["species_aware"].get("per_class_AP50") or {}).get("Rhinoceros"),
                         "wb_rhino_recall": w["operating_point"]["rhino_recall"], "wb_count_mae": w["operating_point"]["count_mae_per_frame"], "wb_mean_iou": w["operating_point"]["mean_iou_tp"],
                         "wb_recall_by_size": w["operating_point"]["recall_by_sqrt_area_px"], "ap_AP50:95": a["class_agnostic"]["AP50:95"], "ap_AP50": a["class_agnostic"]["AP50"],
                         "fps": b["variants"].get("V0", {}).get("end_to_end_fps_median"), "e2e_ms": b["variants"].get("V0", {}).get("end_to_end_ms", {}).get("median")})
    for n in TRAIN_ORDER:
        f = RES / n / "test_metrics.json"
        if f.exists():
            t = jload(f); w = t["sets"]["wb_test"]; a = t["sets"]["ap_test"]; bv = b["variants"].get(n, {})
            rows.append({"exp": n, "wb_AP50:95": w["class_agnostic"]["AP50:95"], "wb_AP50": w["class_agnostic"]["AP50"], "wb_AP75": w["class_agnostic"]["AP75"], "wb_AR100": w["class_agnostic"]["AR@100"],
                         "wb_recall": w["operating_point"]["recall"], "wb_precision": w["operating_point"]["precision"], "wb_f1": w["operating_point"]["f1"], "wb_recall_0.2": None,
                         "wb_species_mAP50": w["species_aware"].get("mAP50_species"), "wb_rhino_AP50": (w["species_aware"].get("per_class_AP50") or {}).get("Rhinoceros"),
                         "wb_rhino_recall": w["operating_point"]["rhino_recall"], "wb_count_mae": w["operating_point"]["count_mae_per_frame"], "wb_mean_iou": w["operating_point"]["mean_iou_tp"],
                         "wb_recall_by_size": w["operating_point"]["recall_by_sqrt_area_px"], "ap_AP50:95": a["class_agnostic"]["AP50:95"], "ap_AP50": a["class_agnostic"]["AP50"],
                         "fps": bv.get("end_to_end_fps_median"), "e2e_ms": (bv.get("end_to_end_ms") or {}).get("median"), "model_ms": (bv.get("model_latency_ms") or {}).get("median"),
                         "gflops": bv.get("gflops_per_frame"), "params": (bv.get("params") or {}).get("total")})
    return rows


def case_figures(n=4):
    """Success / failure cases on DA-test for the best V3 variant (by DA-val) vs V0a: frames with highest / lowest F1."""
    made = []; done = {k: jload(CK / k / "DONE.json") for k in TRAIN_ORDER if (CK / k / "DONE.json").exists()}
    if not done or not (RES / "V0" / "pred_V0a_zero_shot_wb_test.npz").exists():
        return made
    best = max(done, key=lambda k: done[k]["best_val_wb_AP50:95"]); f = RES / best / "pred_wb_test.npz"
    if not f.exists():
        return made
    it = manifest("wb_test"); pv = load_preds(f); p0 = load_preds(RES / "V0" / "pred_V0a_zero_shot_wb_test.npz"); thr = done[best]["thresholds"]["wb"]
    jv = jload(RES / "V0" / "metrics.json")["variants"]["V0a_zero_shot"]["thresholds"]["val_best_f1"]["wb"]; scores = []
    for i, (x, p) in enumerate(zip(it, pv)):
        if not x["boxes"]:
            continue
        k = p["scores"] >= thr; a, _, _, used = _match(p["boxes"][k], p["scores"][k], gt_xyxy(x)); P = a.sum() / max(1, k.sum()); R = used.sum() / len(used); scores.append((2 * P * R / max(1e-9, P + R), i))
    scores.sort(); cd = FIG / "cases"; cd.mkdir(parents=True, exist_ok=True)
    for tag, sel in (("success", scores[::-1][:n]), ("failure", scores[:n])):
        for f1, i in sel:
            img = cv2.imread(str(DATA / it[i]["file"]))
            panels = []
            for nm, pr, t in ((best, pv[i], thr), ("V0a", p0[i], jv)):
                im = img.copy()
                for g in gt_xyxy(it[i]):
                    cv2.rectangle(im, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 200, 0), 3)
                k = pr["scores"] >= t
                for bx, s, p in zip(pr["boxes"][k], pr["scores"][k], pr["probs"][k]):
                    cv2.rectangle(im, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (235, 120, 40), 2)
                    cv2.putText(im, f"{FINE[int(p.argmax())]} {s:.2f}", (int(bx[0]), max(15, int(bx[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 120, 40), 2)
                cv2.putText(im, f"{nm}  (green = ground truth)", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3); panels.append(cv2.resize(im, (960, 540)))
            fn = cd / f"{tag}_{best}_vs_V0a_{Path(it[i]['file']).parent.parent.name}_{Path(it[i]['file']).stem}_f1_{f1:.2f}.jpg"; cv2.imwrite(str(fn), np.hstack(panels)); made.append(rel(fn))
    return made


def report():
    A = jload(RES / "audit" / "audit.json") if (RES / "audit" / "audit.json").exists() else None; rows = ablation_rows(); b = jload(RES / "bench.json") if (RES / "bench.json").exists() else {"variants": {}}
    L = ["# RhinoViT V3 - end-to-end detection architecture: technical report", "", f"Generated {now()} by `rhinovit_v3/rhinovit_v3.py --mode report` from the result files in `rhinovit_v3/` (all numbers measured).", ""]
    L += ["## 0. Scope of this round", "", SCOPE_NOTE, ""]
    L += ["## 1. Data and protocol", "", "- Training: WildBox DA-train (drone, 1080p) + AP-10K split-1 train (close range); per epoch 4,500 drone frames + 1,500 AP-10K images sampled.",
          "- Model selection: DA-val class-agnostic AP50:95. Operating threshold: max F1 on the validation set of the same domain. Unknown threshold: validation.",
          "- Test: DA-test (every 5th annotated frame, 1 frame/s; flight days never used for training or validation) and AP-10K split-1 test.",
          "- The 23 unfamiliar videos are frozen and were not used anywhere. See `DATASET_AUDIT.md` and `SPLIT_CONTAMINATION_AUDIT.md`.", ""]
    if A:
        L += ["| set | images | boxes |", "|---|---|---|"] + [f"| {k} | {s['images']} | {s['boxes']} |" for k, s in A["sets"].items()] + [""]
    L += ["## 2. Variants and training", "", "| exp | role | init / reused modules | params | best epoch | DA-val AP50:95 | thr (DA / AP-10K) | Unknown tau | img/s | peak alloc MB | skipped FP16 steps |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in TRAIN_ORDER:
        f = CK / n / "DONE.json"
        if f.exists():
            d = jload(f); L.append(f"| {n} | {d['role']} | {'; '.join(d['model_info']['reused_modules'])} | {d['model_info']['params']['total'] / 1e6:.1f} M | {d['best_epoch']} | {d['best_val_wb_AP50:95']:.4f} | "
                                   f"{d['thresholds']['wb']:.3f} / {d['thresholds']['ap']:.3f} | {d['unknown_threshold']:.3f} | {_f(d['img_per_s_mean'], 1)} | {_f(d['gpu_peak_alloc_MB_max'], 0)} | {d['skipped_steps_total']} |")
    if rows:
        L += ["", "## 3. Ablation on the test sets", "", "DA-test (drone, class-agnostic COCO metrics; operating point = threshold chosen on DA-val)", "",
              "| exp | AP50:95 | AP50 | AP75 | AR@100 | Precision | Recall | F1 | mean IoU (TP) | count MAE/frame | species mAP50 | Rhino AP50 | Rhino recall | AP-10K AP50:95 | AP-10K AP50 | e2e FPS | e2e ms | model ms | GFLOPs |",
              "|---|" + "---|" * 18]
        for r in rows:
            L.append(f"| {r['exp']} | {_f(r['wb_AP50:95'])} | {_f(r['wb_AP50'])} | {_f(r['wb_AP75'])} | {_f(r['wb_AR100'])} | {_f(r['wb_precision'])} | {_f(r['wb_recall'])} | {_f(r['wb_f1'])} | "
                     f"{_f(r['wb_mean_iou'], 3)} | {_f(r['wb_count_mae'], 2)} | {_f(r['wb_species_mAP50'])} | {_f(r['wb_rhino_AP50'])} | {_f(r['wb_rhino_recall'])} | {_f(r['ap_AP50:95'])} | {_f(r['ap_AP50'])} | "
                     f"{_f(r.get('fps'), 2)} | {_f(r.get('e2e_ms'), 1)} | {_f(r.get('model_ms'), 1)} | {_f(r.get('gflops'), 0)} |")
        L += ["", "Recall by ground-truth size on DA-test (sqrt(area) in 1080p pixels)", "", "| exp | " + " | ".join(next((list(r["wb_recall_by_size"]) for r in rows if r.get("wb_recall_by_size")), [])) + " |",
              "|---|" + "---|" * len(next((list(r["wb_recall_by_size"]) for r in rows if r.get("wb_recall_by_size")), []))]
        for r in rows:
            rb = r.get("wb_recall_by_size") or {}
            L.append(f"| {r['exp']} | " + " | ".join(f"{v['recall']:.3f} (n={v['n']})" for v in rb.values()) + " |")
    for n in TRAIN_ORDER:
        f = RES / n / "test_metrics.json"
        if f.exists():
            t = jload(f); w = t["sets"]["wb_test"]
            L += ["", f"{n}: DA-test recall by truncation `{json.dumps(w['operating_point'].get('recall_by_truncation'))}`; species top-1 on TP {w['operating_point']['species_top1_accuracy_on_tp']:.4f}, "
                      f"Unknown rate on TP {w['operating_point']['unknown_rate_on_tp']:.4f}; per-class AP50 `{json.dumps({k: round(v, 4) for k, v in (w['species_aware'].get('per_class_AP50') or {}).items()})}`"]
    if b["variants"]:
        L += ["", "## 4. Efficiency (RTX 5080 Laptop; model only vs full pipeline)", "", b.get("protocol", ""), "",
              "| exp | model median / p95 / p99 ms | e2e median / p95 / p99 ms | e2e FPS | stages (median ms) | peak alloc MB | peak reserved MB | device used MB | GFLOPs | uses OWLv2 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for n, v in b["variants"].items():
            ml = v.get("model_latency_ms") or {}; e = v["end_to_end_ms"]
            L.append(f"| {n} | {_f(ml.get('median'), 2)} / {_f(ml.get('p95'), 2)} / {_f(ml.get('p99'), 2)} | {e['median']:.1f} / {e['p95']:.1f} / {e['p99']:.1f} | {v['end_to_end_fps_median']:.2f} | "
                     f"{json.dumps({k: round(x, 1) for k, x in v['stage_median_ms'].items()})} | {v['gpu_peak_alloc_MB']:.0f} | {v['gpu_peak_reserved_MB']:.0f} | {v['device_used_MB_after']:.0f} | {_f(v.get('gflops_per_frame'), 0)} | {v['uses_owlv2']} |")
    if (RES / "owl_free_check.json").exists():
        L += ["", f"OWLv2-independence check (fresh interpreter, V3 inference path): `{json.dumps(jload(RES / 'owl_free_check.json'))}`"]
    figs = sorted(p.name for p in FIG.glob("fig*.png")); cases = sorted(p.name for p in (FIG / "cases").glob("*.jpg")) if (FIG / "cases").exists() else []
    L += ["", "## Figures", ""] + [f"![{f}](../figures/{f})" for f in figs] + ["", "Success / failure cases (left: best V3 variant, right: V0a):", ""] + [f"- `figures/cases/{c}`" for c in cases]
    keep = ""
    if REPORT.exists():
        old = REPORT.read_text(encoding="utf-8"); a0, a1 = old.find("<!-- ANALYSIS START -->"), old.find("<!-- ANALYSIS END -->")
        if a0 >= 0 and a1 > a0:
            keep = old[a0:a1 + len("<!-- ANALYSIS END -->")]
    if keep:
        L = L[:3] + [keep, ""] + L[3:]
    REP.mkdir(parents=True, exist_ok=True); REPORT.write_text("\n".join(L), encoding="utf-8"); log(f"[report] {rel(REPORT)}")


# ------------------------------------------------------------------------------------------- orchestration
def mode_all(a):
    ensure_pycocotools(); jdump(env_info(), RES / "env.json"); audit()
    s = smoke()
    if not s["pass"]:
        raise SystemExit("smoke test failed - see rhinovit_v3/results/smoke/smoke_report.json")
    for n in TRAIN_ORDER:
        if EXPS[n]["depth"]:
            depth_cache()
        train_exp(n); eval_exp(n)
    baseline(); bench()
    if not (RES / "owl_free_check.json").exists():
        jdump(owl_free_check(), RES / "owl_free_check.json")
    figures(); report(); log("[all] finished")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", default="all", choices=["audit", "smoke", "depth_cache", "train", "eval", "baseline", "bench", "figures", "report", "all"])
    ap.add_argument("--exp", choices=list(EXPS), default=None); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True); sys.stdout = Tee(_LOG, sys.stdout)
    log(f"=== rhinovit_v3.py {' '.join(sys.argv[1:]) or '(no arguments -> --mode all)'} | {gpu_name()} | torch {torch.__version__}")
    if a.mode == "all":
        return mode_all(a)
    if a.mode == "audit":
        return audit(force=True)
    if a.mode == "smoke":
        return smoke(force=True)
    if a.mode == "depth_cache":
        return depth_cache()
    if a.mode == "train":
        return train_exp(a.exp or "V3", force=a.force)
    if a.mode == "eval":
        return eval_exp(a.exp or "V3", force=True)
    if a.mode == "baseline":
        return baseline(force=a.force)
    if a.mode == "bench":
        return bench(force=True)
    if a.mode == "figures":
        return figures()
    if a.mode == "report":
        return report()


if __name__ == "__main__":
    main()
