"""Drawing helpers (pose skeletons, heatmaps, depth, attention overlays)."""
import cv2
import numpy as np

from ..data.ap10k_meta import GROUPS, NUM_KEYPOINTS, SKELETON

GROUP_COLORS = {"head": (255, 80, 80), "neck_tail": (255, 210, 0), "front_limbs": (60, 200, 255),
                "hind_limbs": (120, 255, 120)}
KP_COLOR = [None] * NUM_KEYPOINTS
for g, ids in GROUPS.items():
    for i in ids:
        KP_COLOR[i] = GROUP_COLORS[g]


def draw_pose(img, kpts, vis=None, color=None, radius=None, thickness=None, label=None):
    """img RGB uint8; kpts [K,2]; vis [K] (>0 = draw). color overrides group colours."""
    out = img.copy()
    h, w = out.shape[:2]
    r = radius or max(2, int(round(min(h, w) / 160)))
    t = thickness or max(1, r // 2)
    kpts = np.asarray(kpts, np.float64)
    vis = np.ones(len(kpts)) if vis is None else np.asarray(vis)
    for a, b in SKELETON:
        if vis[a] > 0 and vis[b] > 0:
            c = color or KP_COLOR[b]
            cv2.line(out, tuple(np.round(kpts[a]).astype(int)), tuple(np.round(kpts[b]).astype(int)), c, t, cv2.LINE_AA)
    for k in range(len(kpts)):
        if vis[k] > 0:
            c = color or KP_COLOR[k]
            cv2.circle(out, tuple(np.round(kpts[k]).astype(int)), r, c, -1, cv2.LINE_AA)
            cv2.circle(out, tuple(np.round(kpts[k]).astype(int)), r, (0, 0, 0), 1, cv2.LINE_AA)
    if label:
        cv2.putText(out, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def colorize(x, cmap=cv2.COLORMAP_INFERNO, vmin=None, vmax=None):
    x = np.asarray(x, np.float32)
    lo = np.nanmin(x) if vmin is None else vmin
    hi = np.nanmax(x) if vmax is None else vmax
    y = np.clip((x - lo) / max(hi - lo, 1e-8), 0, 1)
    y = np.nan_to_num(y)
    return cv2.cvtColor(cv2.applyColorMap((y * 255).astype(np.uint8), cmap), cv2.COLOR_BGR2RGB)


def overlay(img, heat, alpha=0.5, cmap=cv2.COLORMAP_JET):
    h = cv2.resize(np.asarray(heat, np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    return (img * (1 - alpha) + colorize(h, cmap) * alpha).astype(np.uint8)


def draw_grid(img, n, color=(255, 255, 255)):
    out = img.copy()
    h, w = out.shape[:2]
    for i in range(1, n):
        cv2.line(out, (int(i * w / n), 0), (int(i * w / n), h), color, 1)
        cv2.line(out, (0, int(i * h / n)), (w, int(i * h / n)), color, 1)
    return out


def montage(imgs, cols, pad=4, bg=255):
    h = max(i.shape[0] for i in imgs); w = max(i.shape[1] for i in imgs)
    rows = int(np.ceil(len(imgs) / cols))
    out = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), bg, np.uint8)
    for k, im in enumerate(imgs):
        r, c = divmod(k, cols)
        out[pad + r * (h + pad): pad + r * (h + pad) + im.shape[0], pad + c * (w + pad): pad + c * (w + pad) + im.shape[1]] = im
    return out


def save_rgb(path, img):
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
