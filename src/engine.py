"""Shared train / eval helpers used by scripts."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data.ap10k_dataset import AP10KRhinoDataset
from .metrics.coco_eval import coco_keypoint_eval, oks, per_keypoint_errors
from .metrics.decode import crop_to_image, decode_heatmaps, heatmap_to_input, instance_score
from .utils.seed import worker_init_fn


def make_dataset(cfg, split, train, mean, std, use_depth, preload=True):
    d = cfg["data"]
    return AP10KRhinoDataset(d["root"], split, d.get("split_id", 1), d["input_size"], d["heatmap_size"],
                             d.get("sigma", 2.0), d.get("bbox_padding", 1.25), train=train,
                             aug=cfg.get("aug") if train else None, use_depth=use_depth,
                             depth_dir=d.get("depth_cache"), mean=mean, std=std, preload=preload)


def make_loader(ds, batch_size, shuffle, num_workers, seed=0, drop_last=False):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=True, drop_last=drop_last, worker_init_fn=worker_init_fn, generator=g,
                      persistent_workers=num_workers > 0)


@torch.no_grad()
def predict(model, loader, device, amp_dtype=None, loss_fn=None, keep_heatmaps=False):
    model.eval()
    ds = loader.dataset
    preds, scores, losses, heat = {}, {}, [], {}
    for b in loader:
        img = b["img"].to(device, non_blocking=True)
        depth = b["depth"].to(device, non_blocking=True) if model.uses_depth else None
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(img, depth)
        out = out.float()
        if loss_fn is not None:
            losses.append(loss_fn(out, b["heatmap"].to(device), b["target_weight"].to(device)).item() * img.shape[0])
        hm = out.cpu().numpy()
        coords, maxv = decode_heatmaps(hm)
        coords = heatmap_to_input(coords, ds.input_size, ds.heatmap_size)
        for i in range(hm.shape[0]):
            aid = int(b["ann_id"][i])
            preds[aid] = crop_to_image(coords[i], b["M"][i].numpy())
            scores[aid] = maxv[i]
            if keep_heatmaps:
                heat[aid] = hm[i]
    val_loss = float(np.sum(losses) / len(ds)) if losses else float("nan")
    return preds, scores, val_loss, heat


def evaluate_predictions(ds, preds, scores):
    results = []
    for a in ds.coco_gt["annotations"]:
        if a["id"] not in preds:
            continue
        p, m = preds[a["id"]], scores[a["id"]]
        kp = np.concatenate([p, m[:, None]], -1).reshape(-1).tolist()
        results.append({"image_id": a["image_id"], "category_id": a["category_id"], "keypoints": kp,
                        "score": instance_score(m)})
    stats = coco_keypoint_eval(ds.coco_gt, results)
    per_inst = {a["id"]: oks(preds[a["id"]], a["keypoints"], a["area"]) for a in ds.coco_gt["annotations"]
                if a["id"] in preds}
    pk = per_keypoint_errors(preds, ds.coco_gt["annotations"])
    return stats, per_inst, pk, results
