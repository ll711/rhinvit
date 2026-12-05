"""Data and model interfaces shared by training, accuracy and performance tests."""
import csv
import hashlib
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import nms

from models.fusion import FEATURE_DIMS, SemanticRhinoViT
from models.singleconv_reference import RhinoImageFeature, v3
from src.data.ap10k_dataset import AP10KRhinoDataset
from src.losses.heatmap_loss import KeypointMSELoss


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
CONFIG = json.loads((ROOT / "configs/experiment.json").read_text())
BASE = json.loads((ROOT / "configs/singleconv_reference.json").read_text())
BENCH = ROOT / "benchmarks"
RESULTS = ROOT / "results"
MODEL_IDS = ("A", "B", "C", "D", "E", "SingleConv", "V3", "CvT", "V1")
MEAN, STD = v3.MEAN / 255, v3.STD / 255
POSE_LOSS = KeypointMSELoss()
FORMAL_INIT = PROJECT / "cnn_and_transformer/run/checkpoints/best.pth"
v3.cv2.setNumThreads(1)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def csv_write(path, rows, fields=None, append=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fields:
        return
    with path.open("a" if append else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def pause_point(stage, boundary):
    marker = BENCH / "PAUSE_REQUEST.json"
    if marker.exists():
        write(BENCH / "PAUSED.json", {"status": "paused", "stage": stage, "boundary": boundary,
                                      "request": read(marker)})
        print(f"Pause checkpoint: {stage} before {boundary}", flush=True)
        raise SystemExit(75)


def cuda_init(seed=123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def precision(name):
    if name == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[name])


def experiment(name):
    return ROOT / "experiments" / CONFIG["variants"][name]["directory"]


def checkpoint_path(name):
    if name in CONFIG["variants"]:
        return ROOT / "checkpoints" / CONFIG["variants"][name]["directory"] / "best.pth"
    return {
        "SingleConv": FORMAL_INIT,
        "V3": PROJECT / "rhinovit_v3/checkpoints/V5/best.pth",
        "CvT": PROJECT / "experiments/v3_cvt_depth_comparison/checkpoints/A_CvT/best.pth",
        "CvT-depth-input": PROJECT / "experiments/v3_cvt_depth_comparison/checkpoints/B_CvT_DepthInput/best.pth",
        "CvT-depth-attn": PROJECT / "experiments/v3_cvt_depth_comparison/checkpoints/C_CvT_DepthAttn/best.pth",
        "V1": PROJECT / "checkpoints/rhinovit/seed123/best.pth",
    }[name]


def load_model(name, device="cuda"):
    path = checkpoint_path(name)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if name in CONFIG["variants"]:
        model = SemanticRhinoViT(BASE, CONFIG["variants"][name])
        if state["variant"] != CONFIG["variants"][name]:
            raise ValueError(f"Variant dimensions differ from the checkpoint at {path}")
    elif name == "SingleConv":
        model = RhinoImageFeature(state["cfg"])
    elif name == "V3":
        model = v3.V3Detector(state["cfg"])
    elif name == "V1":
        from src.models.rhinovit import build_model
        spec = read(path.with_name("config.json"))["config"]["model"]
        model = build_model(spec, pretrained=False)
    elif name.startswith("CvT"):
        from models.cvt_reference import CvTDetector
        model = CvTDetector(state["cfg"])
    else:
        raise ValueError(name)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def pose_data(split, train=False, depth=False):
    spec = BASE["pose"]
    return AP10KRhinoDataset(v3.AP, split, split_id=spec["split_id"], input_size=spec["input_size"],
                            heatmap_size=spec["heatmap_size"], sigma=spec["sigma"],
                            bbox_padding=spec["bbox_padding"], train=train, aug=spec["aug"], mean=MEAN, std=STD,
                            use_depth=depth, depth_dir=PROJECT / "depth_cache/da2_small", preload=False)


def batches(dataset, batch, workers, *, collate=None, seed=123):
    return DataLoader(dataset, batch, num_workers=workers, shuffle=False, pin_memory=True,
                      collate_fn=collate, generator=torch.Generator().manual_seed(seed))


def prepare_rgb(bgr, canvas):
    h, w = canvas
    ih, iw = bgr.shape[:2]
    scale = min(w / iw, h / ih)
    size = (max(1, round(iw * scale)), max(1, round(ih * scale)))
    image = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    out = np.zeros((h, w, 3), np.float32)
    out[:size[1], :size[0]] = (rgb - v3.MEAN) / v3.STD
    return torch.from_numpy(np.ascontiguousarray(out.transpose(2, 0, 1))), scale


def decode_boxes(out):
    height, width = out["canvas"]
    dec = out["dec"][-1]
    box = v3.cxcywh_to_xyxy(dec["box"]) * dec["box"].new_tensor([width, height, width, height])
    return box, dec["obj"].sigmoid(), dec["q"]


def species_probabilities(model, output, boxes, queries):
    return model.species_logits(output, boxes, queries).softmax(-1)


def to_detections(model, out, *, species=True, threshold=0.0, timer=None):
    from models.fusion import scope
    with scope(timer, "Box Decode"):
        box, score, queries = decode_boxes(out)
    with scope(timer, "Species Head") if species else nullcontext():
        probs = species_probabilities(model, out, box, queries) if species else None
    results = []
    with scope(timer, "Post-processing"):
        for index, (b, s) in enumerate(zip(box, score)):
            h, w = out["canvas"]
            b = torch.stack([b[:, 0].clamp(0, w), b[:, 1].clamp(0, h), b[:, 2].clamp(0, w), b[:, 3].clamp(0, h)], -1)
            keep = torch.where(s >= threshold)[0]
            keep = keep[nms(b[keep].float(), s[keep].float(), CONFIG["performance"]["nms_iou"])]
            pred = {"boxes": b[keep].float().cpu().numpy(), "scores": s[keep].float().cpu().numpy()}
            if probs is not None:
                pred["probs"] = probs[index, keep].float().cpu().numpy()
            results.append(pred)
    return results


@torch.inference_mode()
def detect_manifest(model, items, canvas, batch=4, amp="bf16", workers=8):
    ds = v3.DetDataset(items, canvas, train=False, depth=False)
    pred = []
    for row in batches(ds, batch, workers, collate=v3.collate):
        with precision(amp):
            y = model(row["img"].cuda(non_blocking=True))
        for result, scale, (dx, dy), (w, h) in zip(to_detections(model, y), row["scale"], row["offset"], row["orig"]):
            boxes = (result["boxes"] - np.array([dx, dy, dx, dy], np.float32)) / scale
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
            result["boxes"] = boxes
            pred.append(result)
    if len(pred) != len(items):
        raise RuntimeError(f"Predictions {len(pred)} != images {len(items)}")
    return pred
