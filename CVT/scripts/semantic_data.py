"""Visible landmarks and named, auditable proxies for the five feature paths."""
from collections import Counter

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from core import MEAN, STD, ROOT, digest, pose_data, read, v3, write
from models.fusion import FEATURE_DIMS
from src.data.ap10k_meta import flip_permutation
from src.data.transforms import affine_points


HEAD = np.arange(3)
BODY = np.arange(3, 17)


def corners(box):
    x, y, w, h = box
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


def mask_polygon(poly, h, w):
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 1)
    return mask.astype(bool)


def make_targets(image, kpts, vis, box_poly, valid_poly):
    h, w = image.shape[-2:]
    genuine = (vis > 0) & (kpts[:, 0] >= 0) & (kpts[:, 0] < w) & (kpts[:, 1] >= 0) & (kpts[:, 1] < h)
    position = (kpts / np.array([w, h], np.float32)).clip(0, 1).astype(np.float32)
    drop = kpts[2, 1] - kpts[3, 1]
    box_h = max(1.0, float(np.ptp(box_poly[:, 1])))
    valid = mask_polygon(valid_poly, h, w)
    outside = valid & ~mask_polygon(box_poly, h, w)
    inside = valid & mask_polygon(box_poly.mean(0) + 0.6 * (box_poly - box_poly.mean(0)), h, w)
    raw = (image.numpy() * STD[:, None, None] + MEAN[:, None, None]).clip(0, 1)
    target, masks = {}, {}
    for name, ids in (("head_xy", HEAD), ("body_xy", BODY)):
        target[name] = position[ids].reshape(-1)
        masks[name] = np.repeat(genuine[ids], 2)
    target["head_drop"] = np.array([np.clip(0.5 + 0.5 * drop / box_h, 0, 1)], np.float32)
    masks["head_drop"] = np.array([genuine[2] and genuine[3]])
    for name, region in (("context_rgb", outside), ("appearance_rgb", inside)):
        usable = int(region.sum()) >= 32
        target[name] = raw[:, region].mean(axis=1) if usable else np.zeros(3, np.float32)
        masks[name] = np.full(3, usable, bool)
    return {"target": target, "mask": masks}


def empty_targets():
    return {"target": {k: np.zeros(n, np.float32) for k, n in FEATURE_DIMS.items()},
            "mask": {k: np.zeros(n, bool) for k, n in FEATURE_DIMS.items()}}


class PoseFeatures(Dataset):
    def __init__(self, split, train=False):
        self.pose = pose_data(split, train=train)

    def __len__(self):
        return len(self.pose)

    def __getitem__(self, index):
        item = self.pose[index]
        ann = self.pose.instances[index]
        im = self.pose.images[ann["image_id"]]
        affine = item["M"].numpy()
        item["features"] = make_targets(item["img"], item["kpts_crop"].numpy(), item["vis"].numpy(),
                                        affine_points(corners(ann["bbox"]), affine),
                                        affine_points(corners([0, 0, im["width"]-1, im["height"]-1]), affine))
        return item


def source_data(split):
    return read(v3.AP / "annotations" / f"ap10k-{split}-split1.json")


def primary_instances(split):
    output = {}
    for item in source_data(split)["annotations"]:
        if item["num_keypoints"] <= 0 or item.get("iscrowd"):
            continue
        iid = item["image_id"]
        if iid not in output or item["area"] > output[iid]["area"]:
            output[iid] = item
    return output


class DetectionFeatures(Dataset):
    def __init__(self, items, canvas, train, annotations):
        self.detector = v3.DetDataset(items, canvas, train=train, depth=False)
        self.annotations = annotations

    def __len__(self):
        return len(self.detector)

    def __getitem__(self, index):
        row = self.detector[index]
        source = self.detector.items[index]
        ann = self.annotations.get(source.get("image_id")) if source["source"] == "ap10k" else None
        if ann is None:
            row["features"] = empty_targets()
            return row
        points = np.array(ann["keypoints"], np.float32).reshape(17, 3)
        xy = points[:, :2]
        box = corners(ann["bbox"])
        iw, ih = row["orig"]
        real = corners([0, 0, iw - 1, ih - 1])
        for array in (xy, box, real):
            array *= row["scale"]
            array += np.array(row["offset"], np.float32)
            if row["flip"]:
                array[:, 0] = row["img"].shape[-1] - 1 - array[:, 0]
        if row["flip"]:
            points = points[flip_permutation()]
        row["features"] = make_targets(row["img"], points[:, :2], points[:, 2], box, real)
        return row


def detection_collate(rows):
    result = v3.collate(rows)
    result["features"] = torch.utils.data.default_collate([row["features"] for row in rows])
    return result


def feature_loss(output, labels):
    values = {}
    for name, logit in output.items():
        target = labels["target"][name].to(logit.device)
        mask = labels["mask"][name].to(logit.device)
        error = torch.nn.functional.smooth_l1_loss(logit.float().sigmoid(), target, reduction="none", beta=0.1)
        values[name] = (error * mask).sum() / mask.sum().clamp_min(1)
    return values


def audit():
    result = {"definitions": {
        "head_xy": "AP-10K left eye, right eye and nose coordinates with visibility masks",
        "head_drop": "AP-10K geometric proxy, clipped [0,1] at 0.5 + 0.5*(nose_y-neck_y)/box_height",
        "body_xy": "14 AP-10K neck, tail-root and limb coordinates with visibility masks",
        "context_rgb": "Mean RGB on source-valid crop pixels outside the reference box",
        "appearance_rgb": "Mean RGB inside the central 60% of the reference-box sides",
    }, "target_scope": "AP-10K geometry is annotated. RGB descriptors and head lowering are derived observations. AP-10K supplies no segmentation, feeding behaviour, material or habitat labels.",
        "animal_kingdom_audit": "Local public metadata contains 0 rhinoceros Eating train clips and 1 test clip. No local clip media is present.",
        "splits": {}}
    identities = {}
    for split in ("train", "val", "test"):
        ann_path = v3.AP / "annotations" / f"ap10k-{split}-split1.json"
        ds = PoseFeatures(split)
        identities[split] = set(ds.pose.images)
        labels, counts, drop_values = [], Counter(), []
        for i in range(len(ds)):
            row = ds[i]
            fields = row["features"]
            labels.append({"annotation": row["ann_id"], "image": row["image_id"],
                           "path": ds.pose.image_path(row["image_id"]).relative_to(v3.DATA).as_posix(), **fields})
            for k, mask in fields["mask"].items():
                counts[k] += int(mask.sum())
            if fields["mask"]["head_drop"].any():
                drop_values.append(float(fields["target"]["head_drop"][0]))
        write(ROOT / "datasets/semantic_labels" / f"rhino_{split}.json", labels)
        manifests = {name: {"path": str(v3.MAN / f"{name}_{split}.json"),
                            "sha256": digest(v3.MAN / f"{name}_{split}.json")} for name in ("ap", "wb")}
        write(ROOT / "datasets/manifests" / f"{split}.json", manifests)
        result["splits"][split] = {"annotation_sha256": digest(ann_path), "rhino_instances": len(ds),
                                   "valid_scalar_targets": counts,
                                   "head_drop_encoded_quantiles_0_25_50_75_100": np.percentile(drop_values, [0, 25, 50, 75, 100])}
    result["ap_rhino_image_id_overlaps"] = {f"{a}_{b}": len(identities[a] & identities[b])
                                            for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    if any(result["ap_rhino_image_id_overlaps"].values()):
        raise RuntimeError("AP-10K rhino image ID overlap")
    write(ROOT / "datasets/label_audit/semantic_audit.json", result)
    return result
