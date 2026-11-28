"""Crop dataset for cross-view recognition. Base crops are 224 px at 1.5x box padding; the model
input is the 1.25x view (V1 protocol) produced by ONE 3x3 transform applied identically to RGB,
depth and keypoints. Training-only augmentation:
  base       : scale 0.9-1.1, rotation +-10 deg, shift +-5 %, h-flip (L/R keypoint swap), mild colour jitter
  crossview  : + scale 0.6-1.4, rotation +-30 deg, shift +-15 %, perspective, resolution reduction,
               motion blur, Gaussian blur, strong brightness/contrast, partial occlusion
(simulated degradation only - not a substitute for real drone validation)."""
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..data import transforms as T
from ..data.ap10k_meta import flip_permutation

S = 224
EVAL_ZOOM = 1.5 / 1.25


def decode(s):
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(s["rgb"], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if s.get("depth") is None:
        return rgb, None, None
    q = cv2.imdecode(np.frombuffer(s["depth"], np.uint8), cv2.IMREAD_UNCHANGED)
    return rgb, (q.astype(np.float32) - 1) / 254.0, q > 0


def center_affine(scale, rot_deg, tx, ty, flip):
    c = (S - 1) / 2
    a = np.radians(rot_deg)
    A = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]) * np.array([[scale], [scale], [1]])
    A[2] = [0, 0, 1]
    M = np.array([[1, 0, c + tx], [0, 1, c + ty], [0, 0, 1]]) @ A @ np.array([[1, 0, -c], [0, 1, -c], [0, 0, 1]])
    if flip:
        M = np.array([[-1, 0, S - 1], [0, 1, 0], [0, 0, 1]]) @ M
    return M


def motion_blur(img, k, ang):
    K = np.zeros((k, k), np.float32); K[k // 2] = 1
    R = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), ang, 1.0)
    K = cv2.warpAffine(K, R, (k, k)); K /= max(K.sum(), 1e-6)
    return cv2.filter2D(img, -1, K)


class CropDataset(Dataset):
    def __init__(self, samples, train=False, aug="base", use_depth=False, use_pose=False, mean=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225), occlude=None):
        self.s, self.train, self.aug, self.use_depth, self.use_pose = samples, train, aug, use_depth, use_pose
        self.mean = np.array(mean, np.float32).reshape(3, 1, 1); self.std = np.array(std, np.float32).reshape(3, 1, 1)
        self.perm = flip_permutation()
        self.occlude = occlude              # evaluation-only occlusion experiments: callable(sample, rgb) -> mask

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        s = self.s[i]
        rgb, dep, val = decode(s)
        cv = self.train and self.aug == "crossview"
        flip = False
        if self.train:
            sc = random.uniform(0.6, 1.4) if cv else random.uniform(0.9, 1.1)
            rot = random.uniform(-30, 30) if cv else random.uniform(-10, 10)
            sh = 0.15 if cv else 0.05
            flip = random.random() < 0.5
            M = center_affine(EVAL_ZOOM * sc, rot, random.uniform(-sh, sh) * S, random.uniform(-sh, sh) * S, flip)
            if cv and random.random() < 0.5:
                src = np.float32([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]])
                dst = src + np.random.uniform(-0.12, 0.12, (4, 2)).astype(np.float32) * S
                M = cv2.getPerspectiveTransform(src, dst) @ M
        else:
            M = center_affine(EVAL_ZOOM, 0, 0, 0, False)
        img = cv2.warpPerspective(rgb, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        occ_mask = np.zeros((S, S), bool)
        if self.train:
            x = img.astype(np.float32)
            b = random.uniform(-0.4, 0.4) if cv else random.uniform(-0.2, 0.2)
            c = random.uniform(-0.4, 0.4) if cv else random.uniform(-0.2, 0.2)
            x = x * (1 + b); m = x.mean(); x = (x - m) * (1 + c) + m
            g = x.mean(-1, keepdims=True); x = (x - g) * (1 + random.uniform(-0.1, 0.1)) + g
            img = np.clip(x, 0, 255).astype(np.uint8)
            if cv:
                if random.random() < 0.5:                          # resolution reduction (distance)
                    r = random.randint(16, 96)
                    img = cv2.resize(cv2.resize(img, (r, r), interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_LINEAR)
                if random.random() < 0.3:
                    img = motion_blur(img, random.choice([3, 5, 7, 9]), random.uniform(0, 180))
                if random.random() < 0.3:
                    img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 2.0))
                if random.random() < 0.5:                          # partial occlusion
                    for _ in range(random.randint(1, 2)):
                        a = random.uniform(0.05, 0.25) * S * S; ar = random.uniform(0.5, 2)
                        w = int(min(S, np.sqrt(a * ar))); h = int(min(S, a / max(w, 1)))
                        x0 = random.randint(0, S - w); y0 = random.randint(0, S - h)
                        img[y0:y0 + h, x0:x0 + w] = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8) if random.random() < 0.5 else np.random.randint(0, 255, 3, dtype=np.uint8)
                        occ_mask[y0:y0 + h, x0:x0 + w] = True
        if self.occlude is not None:
            m = self.occlude(s, M)
            img = img.copy(); img[m] = np.array([124, 116, 104], np.uint8)        # ImageNet-mean grey
            occ_mask |= m
        x = (img.astype(np.float32).transpose(2, 0, 1) / 255.0 - self.mean) / self.std
        out = {"img": torch.from_numpy(x), "label": s["label"], "idx": i}
        if self.use_depth:
            if dep is None:
                d = np.full((S, S), 0.5, np.float32); vw = np.zeros((S, S), bool)
            else:
                dw = cv2.warpPerspective(dep, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)
                vw = cv2.warpPerspective(val.astype(np.uint8), M, (S, S), flags=cv2.INTER_NEAREST, borderValue=0) > 0
                vw &= ~occ_mask
                d = T.normalize_depth(dw, vw)                       # per-crop robust normalisation (no fitted statistics)
            out["depth"] = torch.from_numpy(d[None]); out["depth_valid"] = torch.from_numpy(vw[None])
        else:
            out["depth"] = torch.zeros(1, 1, 1); out["depth_valid"] = torch.zeros(1, 1, 1, dtype=torch.bool)
        hm = np.zeros((17, 56, 56), np.float32); hw = np.zeros(17, np.float32); has = 0.0
        if self.use_pose and "kpts" in s:
            k = s["kpts"]; xy = np.concatenate([k[:, :2], np.ones((17, 1))], 1) @ M.T
            xy = xy[:, :2] / xy[:, 2:3]; vis = k[:, 2].copy()
            if flip:
                xy, vis = xy[self.perm], vis[self.perm]
            w = ((vis > 0) & (xy[:, 0] >= 0) & (xy[:, 0] <= S - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= S - 1)).astype(np.float32)
            hm, hw = T.generate_heatmaps(xy, w, S, 56, 2.0); has = 1.0
        out.update({"heatmap": torch.from_numpy(hm), "hm_weight": torch.from_numpy(hw), "has_pose": torch.tensor(has)})
        return out
