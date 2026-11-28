"""AP-10K rhino (category 45) top-down instance dataset with optional depth."""
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .ap10k_meta import NUM_KEYPOINTS, RHINO_CATEGORY_ID, flip_permutation
from . import transforms as T

SPLIT_FILES = {"train": "ap10k-train-split{}.json", "val": "ap10k-val-split{}.json",
               "test": "ap10k-test-split{}.json"}


def load_rhino_split(root, split, split_id=1, cat_id=RHINO_CATEGORY_ID):
    ann_path = Path(root) / "annotations" / SPLIT_FILES[split].format(split_id)
    with open(ann_path) as f:
        ann = json.load(f)
    anns = sorted([a for a in ann["annotations"] if a["category_id"] == cat_id], key=lambda a: a["id"])
    img_ids = sorted({a["image_id"] for a in anns})
    images = {im["id"]: im for im in ann["images"] if im["id"] in set(img_ids)}
    cat = [c for c in ann["categories"] if c["id"] == cat_id]
    gt = {"info": ann.get("info", {}), "licenses": ann.get("licenses", []),
          "images": [images[i] for i in img_ids], "annotations": anns, "categories": cat}
    return images, anns, gt


class AP10KRhinoDataset(Dataset):
    def __init__(self, root, split, split_id=1, input_size=224, heatmap_size=56, sigma=2.0,
                 bbox_padding=1.25, train=False, aug=None, use_depth=False, depth_dir=None,
                 mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), preload=True, drop_unlabeled=None):
        self.root = Path(root)
        self.split = split
        self.train = train
        self.input_size = int(input_size)
        self.heatmap_size = int(heatmap_size)
        self.sigma = float(sigma)
        self.bbox_padding = float(bbox_padding)
        self.aug = aug or {}
        self.use_depth = use_depth
        self.depth_dir = Path(depth_dir) if depth_dir else None
        self.mean = np.array(mean, np.float32).reshape(3, 1, 1)
        self.std = np.array(std, np.float32).reshape(3, 1, 1)
        self.images, anns, self.coco_gt = load_rhino_split(root, split, split_id)
        if drop_unlabeled is None:
            drop_unlabeled = train
        self.instances = [a for a in anns if (a["num_keypoints"] > 0 or not drop_unlabeled)]
        self.flip_perm = flip_permutation()
        self._img_cache, self._depth_cache = {}, {}
        if preload:
            for iid in sorted({a["image_id"] for a in self.instances}):
                self._img_cache[iid] = self._read_image(iid)
                if use_depth:
                    self._depth_cache[iid] = self._read_depth(iid)

    def __len__(self):
        return len(self.instances)

    def image_path(self, image_id):
        return self.root / "data" / self.images[image_id]["file_name"]

    def _read_image(self, image_id):
        img = cv2.imread(str(self.image_path(image_id)), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.image_path(image_id))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _read_depth(self, image_id):
        p = self.depth_dir / self.split / f"{image_id}.npy"
        d = np.load(p)
        im = self.images[image_id]
        if d.shape != (im["height"], im["width"]):
            raise ValueError(f"depth/image size mismatch for {image_id}: {d.shape} vs {(im['height'], im['width'])}")
        return d

    def get_image(self, image_id):
        return self._img_cache[image_id] if image_id in self._img_cache else self._read_image(image_id)

    def get_depth(self, image_id):
        return self._depth_cache[image_id] if image_id in self._depth_cache else self._read_depth(image_id)

    def sample_params(self):
        a = self.aug
        scale, rot, flip = 1.0, 0.0, False
        if self.train:
            lo, hi = a.get("scale", [1.0, 1.0])
            scale = random.uniform(lo, hi)
            if random.random() < a.get("rot_prob", 0.0):
                rot = random.uniform(-a.get("rot", 0.0), a.get("rot", 0.0))
            flip = random.random() < a.get("flip", 0.0)
        return scale, rot, flip

    def build(self, inst, scale=1.0, rot=0.0, flip=False, jitter=False):
        S = self.input_size
        c, size = T.bbox_center_size(inst["bbox"], 1.0, self.bbox_padding)
        size = size * scale
        M = T.get_affine_matrix(c, size, (S, S), rot, flip)
        img = T.warp_rgb(self.get_image(inst["image_id"]), M, (S, S))
        kp = np.array(inst["keypoints"], dtype=np.float64).reshape(NUM_KEYPOINTS, 3)
        xy = T.affine_points(kp[:, :2], M)
        vis = kp[:, 2].copy()
        if flip:
            xy, vis = xy[self.flip_perm], vis[self.flip_perm]
        if jitter:
            img = T.color_jitter(img, self.aug.get("brightness", 0.0), self.aug.get("contrast", 0.0),
                                 self.aug.get("saturation", 0.0))
        out = {"img_uint8": img, "kpts": xy, "vis": vis, "M": M, "center": c, "size": size}
        if self.use_depth:
            d, valid = T.warp_depth(self.get_depth(inst["image_id"]), M, (S, S))
            out["depth"] = T.normalize_depth(d, valid)
            out["depth_valid"] = valid
        return out

    def __getitem__(self, idx):
        inst = self.instances[idx]
        scale, rot, flip = self.sample_params()
        s = self.build(inst, scale, rot, flip, jitter=self.train)
        weights = ((s["vis"] > 0) & (s["kpts"][:, 0] >= 0) & (s["kpts"][:, 0] <= self.input_size - 1)
                   & (s["kpts"][:, 1] >= 0) & (s["kpts"][:, 1] <= self.input_size - 1)).astype(np.float32)
        hm, w = T.generate_heatmaps(s["kpts"], weights, self.input_size, self.heatmap_size, self.sigma)
        img = s["img_uint8"].astype(np.float32).transpose(2, 0, 1) / 255.0
        img = (img - self.mean) / self.std
        item = {
            "img": torch.from_numpy(img),
            "heatmap": torch.from_numpy(hm),
            "target_weight": torch.from_numpy(w),
            "M": torch.from_numpy(s["M"].astype(np.float64)),
            "ann_id": inst["id"], "image_id": inst["image_id"],
            "kpts_crop": torch.from_numpy(s["kpts"].astype(np.float32)),
            "vis": torch.from_numpy(s["vis"].astype(np.float32)),
        }
        if self.use_depth:
            item["depth"] = torch.from_numpy(s["depth"][None].astype(np.float32))
        else:
            item["depth"] = torch.zeros(1, 1, 1)
        return item
