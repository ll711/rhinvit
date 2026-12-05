"""Shared data, precision, checkpoint, and evaluation operations."""
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.ap10k_dataset import AP10KRhinoDataset
from src.engine import evaluate_predictions, predict
from src.losses.heatmap_loss import KeypointMSELoss
from model import FEATURES, PROJECT, ROOT, RhinoImageFeature, v3


OUT = ROOT / "run"
CONFIG = ROOT / "config.json"
if (ROOT / ".deps").is_dir():
    sys.path.insert(0, str(ROOT / ".deps"))
POSE_LOSS = KeypointMSELoss()
MEAN, STD = v3.MEAN / 255, v3.STD / 255
DET_HEADS = ("neck", "dense", "decoder", "region_proj", "species")


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def clean_json(value):
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(clean_json(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv_row(path, row):
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def atomic_save(path, state):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cuda_start(seed):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires native CUDA BF16")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def amp():
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def pose_data(cfg, split):
    spec = dict(cfg["pose"])
    aug = spec.pop("aug")
    return AP10KRhinoDataset(v3.AP, split, **spec, train=split == "train", aug=aug,
                             mean=MEAN, std=STD, preload=False)


def det_data(cfg, items, train=False):
    return v3.DetDataset(items, cfg["detection"]["canvas"], train=train, depth=False)


def loader(dataset, batch, workers, seed=0, pose=False):
    return DataLoader(dataset, batch, shuffle=False, num_workers=workers, pin_memory=True,
                      collate_fn=None if pose else v3.collate,
                      generator=torch.Generator().manual_seed(seed))


def make_model(cfg, initialise=False):
    model = RhinoImageFeature(cfg)
    provenance = {}
    if initialise:
        for task, heads in (("detection", DET_HEADS), ("pose", ("pose_head",))):
            path = PROJECT / cfg["initial_heads"][task]
            source = torch.load(path, map_location="cpu", weights_only=True)["model"]
            counts = {}
            for name in heads:
                prefix = "head." if task == "pose" else name + "."
                state = {key.removeprefix(prefix): value for key, value in source.items() if key.startswith(prefix)}
                getattr(model, name).load_state_dict(state, strict=True)
                counts[name] = len(state)
            provenance[task] = {"path": cfg["initial_heads"][task], "sha256": sha256(path), "tensors": counts}
    return model.cuda(), provenance


def det_forward(model, batch):
    x = batch["img"].cuda(non_blocking=True)
    with amp():
        out = model(x)
    return out


def det_loss(model, output, batch):
    targets = [{"boxes": x.cuda(non_blocking=True), "labels": y.cuda(non_blocking=True)}
               for x, y in zip(batch["boxes"], batch["labels"])]
    return v3.compute_losses(model, output, targets, model.cfg)


def pose_loss(model, batch):
    with amp():
        y = model.pose(batch["img"].cuda(non_blocking=True))
    return POSE_LOSS(y.float(), batch["heatmap"].cuda(non_blocking=True),
                     batch["target_weight"].cuda(non_blocking=True))


def module_gradients(model):
    b = model.backbone
    modules = {"conv": b.conv, "rgb": b.rgb, "gate": b.gate, "cross": b.cross,
               "cross_norm": b.cross_norm, "joint": b.blocks, "readout": b.readout,
               **{name: getattr(model, name) for name in DET_HEADS}, "pose_head": model.pose_head}
    norms = {}
    for name, module in modules.items():
        squared = [p.grad.detach().float().norm().square() for p in module.parameters() if p.grad is not None]
        norms[name] = torch.stack(squared).sum().sqrt() if squared else b.queries.new_zeros(())
    norms.update(zip(FEATURES, b.queries.grad.detach().float().norm(dim=1)))
    return dict(zip(norms, torch.stack(list(norms.values())).cpu().tolist()))


def cosine(tokens):
    normed = torch.nn.functional.normalize(tokens.float(), dim=-1)
    return normed @ normed.transpose(-1, -2)


def module_parameters(model):
    result = {"encoder." + key: sum(p.numel() for p in mod.parameters())
              for key, mod in model.backbone.named_children()}
    result["encoder.queries"] = model.backbone.queries.numel()
    result.update({key: sum(p.numel() for p in mod.parameters()) for key, mod in model.named_children() if key != "backbone"})
    result["total"] = sum(p.numel() for p in model.parameters())
    return result


class PosePrediction(nn.Module):
    uses_depth = False

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, _depth=None):
        return self.model.pose(image)


@torch.no_grad()
def evaluate_pose(model, cfg, dataset, save_dir=None):
    batches = loader(dataset, cfg["training"]["pose_eval_batch"], min(2, cfg["training"]["workers"]), pose=True)
    coords, scores, loss, _ = predict(PosePrediction(model), batches, "cuda", torch.bfloat16, POSE_LOSS)
    metrics, instances, errors, coco = evaluate_predictions(dataset, coords, scores)
    if save_dir is not None:
        write_json(save_dir / "pred_pose.json", {"coords": {k: v.tolist() for k, v in coords.items()},
                   "scores": {k: v.tolist() for k, v in scores.items()}, "coco_results": coco,
                   "per_instance_oks": instances, "per_keypoint": errors})
    return {**metrics, "loss": loss, "instances": len(dataset), "images": len(dataset.images)}


@torch.no_grad()
def predict_detection(model, cfg, items, with_loss=False):
    model.eval()
    dataset = det_data(cfg, items)
    batches = loader(dataset, cfg["training"]["det_eval_batch"], cfg["training"]["workers"])
    predictions = []
    loss_sum = 0.0
    for batch in batches:
        out = det_forward(model, batch)
        if with_loss:
            loss_sum += float(det_loss(model, out, batch)[0]) * len(batch["index"])
        for (box, score, probs), scale, (ox, oy), (w, h) in zip(
                v3.postprocess(model, out, model.cfg), batch["scale"], batch["offset"], batch["orig"]):
            box = (box - np.array([ox, oy, ox, oy], np.float32)) / scale
            box[:, [0, 2]] = box[:, [0, 2]].clip(0, w)
            box[:, [1, 3]] = box[:, [1, 3]].clip(0, h)
            predictions.append({"boxes": box, "scores": score, "probs": probs})
    if len(predictions) != len(items):
        raise RuntimeError("Evaluation missed some manifest rows")
    return predictions, loss_sum / len(items) if with_loss else None
