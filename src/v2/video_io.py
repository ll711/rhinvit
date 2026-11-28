"""Video decoding audit helpers: timestamps, VFR, resolution changes, shot cuts, pHash."""
import cv2
import numpy as np


def phash(img_rgb_or_gray, hash_size=8, highfreq=4):
    """DCT perceptual hash (64 bit) as a bool array."""
    g = img_rgb_or_gray if img_rgb_or_gray.ndim == 2 else cv2.cvtColor(img_rgb_or_gray, cv2.COLOR_RGB2GRAY)
    n = hash_size * highfreq
    g = cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:hash_size, :hash_size]
    return (d > np.median(d[1:].ravel() if False else d.ravel()[1:])).ravel()


def hamming(a, b):
    return int(np.count_nonzero(a != b))


def hsv_hist(img_rgb):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(h, None).flatten()


def scan_video(path, keyframe_every_s=1.0, thumb=(160, 90), cut_corr=0.55, cut_diff=30.0):
    """Decode every frame once. Returns metadata, per-frame timestamps, shot cuts,
    keyframes (RGB thumbnails 320x180) with their timestamps, decode errors."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"decodable": False}
    fps = cap.get(cv2.CAP_PROP_FPS); n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ts, shapes, cuts, keys, key_ts = [], set(), [], [], []
    prev_h = prev_t = None
    next_key = 0.0
    i = bad = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if f is None or f.size == 0:
            bad += 1; continue
        ts.append(t); shapes.add(f.shape)
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        th = cv2.resize(rgb, thumb, interpolation=cv2.INTER_AREA)
        h = hsv_hist(th)
        if prev_h is not None:
            corr = cv2.compareHist(prev_h, h, cv2.HISTCMP_CORREL)
            diff = float(np.abs(th.astype(np.int16) - prev_t.astype(np.int16)).mean())
            if corr < cut_corr and diff > cut_diff:
                cuts.append({"frame": i, "t": t, "corr": float(corr), "diff": diff})
        if t >= next_key:
            keys.append(cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)); key_ts.append(t); next_key = t + keyframe_every_s
        prev_h, prev_t = h, th
        i += 1
    cap.release()
    ts = np.array(ts)
    dt = np.diff(ts) if len(ts) > 1 else np.array([0.0])
    return {"decodable": True, "fps_meta": fps, "frames_meta": n_meta, "frames_decoded": i, "decode_errors": bad,
            "resolutions": sorted({f"{s[1]}x{s[0]}" for s in shapes}), "duration_s": float(ts[-1] - ts[0] + (np.median(dt) if len(dt) else 0)) if len(ts) else 0.0,
            "dt_median": float(np.median(dt)), "dt_std": float(np.std(dt)), "dt_max": float(dt.max()) if len(dt) else 0.0,
            "vfr": bool(np.std(dt) > 0.1 * max(np.median(dt), 1e-6)), "timestamps": ts.tolist(), "cuts": cuts,
            "keyframes": keys, "key_ts": key_ts}


def shots_from_cuts(n_frames, cuts, min_len=5):
    b = [0] + [c["frame"] for c in cuts] + [n_frames]
    return [(s, e) for s, e in zip(b[:-1], b[1:]) if e - s >= min_len]
