"""Heatmap decoding and coordinate recovery to original image space."""
import numpy as np

from ..data.transforms import affine_points, invert_affine


def decode_heatmaps(hm):
    """hm: [B,K,H,W] numpy. Argmax + quarter-pixel shift toward the higher
    neighbour. Returns coords [B,K,2] (heatmap px), maxvals [B,K]."""
    B, K, H, W = hm.shape
    flat = hm.reshape(B, K, -1)
    idx = flat.argmax(-1)
    maxvals = flat.max(-1)
    xs = (idx % W).astype(np.float64)
    ys = (idx // W).astype(np.float64)
    coords = np.stack([xs, ys], -1)
    for b in range(B):
        for k in range(K):
            x, y = int(xs[b, k]), int(ys[b, k])
            h = hm[b, k]
            if 0 < x < W - 1:
                coords[b, k, 0] += 0.25 * np.sign(h[y, x + 1] - h[y, x - 1])
            if 0 < y < H - 1:
                coords[b, k, 1] += 0.25 * np.sign(h[y + 1, x] - h[y - 1, x])
    return coords, maxvals


def heatmap_to_input(coords, input_size, heatmap_size):
    stride = input_size / heatmap_size
    return (coords + 0.5) * stride - 0.5


def crop_to_image(pts, M):
    return affine_points(pts, invert_affine(M))


def instance_score(maxvals, thr=0.2):
    """mmpose-style rescoring: mean confidence of keypoints above thr."""
    m = maxvals > thr
    return float(maxvals[m].mean()) if m.any() else 0.0
