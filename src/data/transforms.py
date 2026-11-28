"""Geometric / photometric transforms for top-down pose estimation.

A single 2x3 affine matrix M (source image -> crop) is used for RGB, depth and
keypoints so that all three stay aligned (incl. flip / scale / rotation).
Pixel-centre convention: integer coordinates are pixel centres.
"""
import math
import random

import cv2
import numpy as np


def bbox_center_size(bbox, aspect_ratio=1.0, padding=1.25):
    """COCO bbox (x, y, w, h) -> centre and (w, h) of a padded window with the
    requested aspect ratio. The window is only ever enlarged, so the rhino plus
    surrounding environmental context is kept."""
    x, y, w, h = [float(v) for v in bbox]
    c = np.array([x + 0.5 * w, y + 0.5 * h], dtype=np.float64)
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    else:
        w = h * aspect_ratio
    return c, np.array([w, h], dtype=np.float64) * padding


def get_affine_matrix(center, size, out_size, rot_deg=0.0, flip=False):
    """Matrix mapping source coords to crop coords. size = (w, h) source window,
    out_size = (W, H) crop. Rotation is about the window centre; flip mirrors the
    crop horizontally (x -> W-1-x)."""
    W, H = out_size
    s = W / float(size[0])
    a = math.radians(rot_deg)
    cos, sin = math.cos(a), math.sin(a)
    A = s * np.array([[cos, sin], [-sin, cos]], dtype=np.float64)
    t = np.array([(W - 1) / 2.0, (H - 1) / 2.0]) - A @ np.asarray(center, dtype=np.float64)
    M = np.concatenate([A, t[:, None]], axis=1)
    if flip:
        F = np.array([[-1.0, 0.0, W - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        M = (F @ np.vstack([M, [0.0, 0.0, 1.0]]))[:2]
    return M


def affine_points(pts, M):
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ M[:, :2].T + M[:, 2]


def invert_affine(M):
    return cv2.invertAffineTransform(np.asarray(M, dtype=np.float64))


def warp_rgb(img, M, out_size):
    return cv2.warpAffine(img, M, tuple(out_size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def warp_depth(depth, M, out_size):
    """Warp a raw depth map; returns (warped, valid_mask). Non-finite source
    values and out-of-image regions are marked invalid."""
    depth = np.asarray(depth, dtype=np.float32)
    finite = np.isfinite(depth)
    src = np.where(finite, depth, 0.0).astype(np.float32)
    d = cv2.warpAffine(src, M, tuple(out_size), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    valid = cv2.warpAffine(finite.astype(np.uint8), M, tuple(out_size), flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return d, valid


def normalize_depth(d, valid, lo=2.0, hi=98.0):
    """Robust per-crop min-max normalisation to [0, 1] using percentiles of the
    valid region. Direction is preserved (Depth Anything V2 outputs relative
    inverse depth, so 1 = nearest within the crop). Invalid pixels -> median."""
    out = np.full(d.shape, 0.5, dtype=np.float32)
    if valid.sum() < 16:
        return out
    v = d[valid]
    a, b = np.percentile(v, [lo, hi])
    if not np.isfinite(a) or not np.isfinite(b) or (b - a) < 1e-6:
        return out
    out = np.clip((d - a) / (b - a), 0.0, 1.0).astype(np.float32)
    out[~valid] = float(np.median(out[valid]))
    return out


def color_jitter(img, brightness=0.2, contrast=0.2, saturation=0.1):
    """Mild photometric jitter (no hue shift, to keep rhino colour realistic)."""
    x = img.astype(np.float32)
    if brightness > 0:
        x *= 1.0 + random.uniform(-brightness, brightness)
    if contrast > 0:
        m = x.mean()
        x = (x - m) * (1.0 + random.uniform(-contrast, contrast)) + m
    if saturation > 0:
        g = (x @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
        x = (x - g) * (1.0 + random.uniform(-saturation, saturation)) + g
    return np.clip(x, 0, 255).astype(np.uint8)


def generate_heatmaps(kpts, weights, input_size, heatmap_size, sigma=2.0):
    """Gaussian targets at sub-pixel locations. kpts in crop (input) coords."""
    K = kpts.shape[0]
    stride = input_size / heatmap_size
    hm = np.zeros((K, heatmap_size, heatmap_size), dtype=np.float32)
    w = weights.astype(np.float32).copy()
    xs = np.arange(heatmap_size, dtype=np.float32)
    for k in range(K):
        if w[k] <= 0:
            continue
        mx = (kpts[k, 0] + 0.5) / stride - 0.5
        my = (kpts[k, 1] + 0.5) / stride - 0.5
        if mx < -0.5 or my < -0.5 or mx > heatmap_size - 0.5 or my > heatmap_size - 0.5:
            w[k] = 0.0
            continue
        hm[k] = np.exp(-((xs[None, :] - mx) ** 2 + (xs[:, None] - my) ** 2) / (2 * sigma ** 2))
    return hm, w
