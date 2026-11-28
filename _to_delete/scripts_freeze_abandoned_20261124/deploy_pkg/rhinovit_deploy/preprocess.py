"""Frozen crop construction - identical to scripts/crossview/prepare.py (base_crop, encode) used for every
training, validation and test crop and by the drone pipeline:
  * square window of side 1.5 x max(w, h) centred on the box, warped to 224 x 224 (cv2.warpAffine, bilinear,
    constant-0 border); the depth map is warped with the same matrix and gets a validity mask
  * RGB is stored as JPEG (quality 95) and depth as PNG uint8 (round(d * 254 + 1), 0 = invalid); the model always
    sees the decoded versions, exactly as in the experiments.
"""
import cv2
import numpy as np

from src.data import transforms as T

BASE = 224
PAD = 1.5


def base_crop(rgb, dep, box, pad=PAD):
    c, size = T.bbox_center_size(box, 1.0, pad)
    M = T.get_affine_matrix(c, size, (BASE, BASE))
    r = T.warp_rgb(rgb, M, (BASE, BASE))
    d, v = T.warp_depth(dep, M, (BASE, BASE)) if dep is not None else (None, None)
    return r, d, v, M


def encode(r, d, v):
    jr = cv2.imencode(".jpg", cv2.cvtColor(r, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    if d is None:
        return jr, None
    q = np.where(v, np.clip(d * 254 + 1, 1, 255), 0).astype(np.uint8)
    return jr, cv2.imencode(".png", q)[1].tobytes()


def make_samples(rgb, dep, boxes):
    """Boxes [x, y, w, h(, score)] in frame pixels -> (samples, base matrices)."""
    samples, Ms = [], []
    for b in boxes:
        r, d, v, M = base_crop(rgb, dep, b[:4])
        jr, jd = encode(r, d, v)
        samples.append({"rgb": jr, "depth": jd, "label": 0}); Ms.append(M)
    return samples, Ms
