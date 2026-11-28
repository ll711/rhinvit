"""Camera ego-motion features with ONE parametrisation for both sources:
  oracle    : ground-plane-induced homography from WildBox K, [R|t] and the animal's ground
              contact plane (annotation only -> Oracle reference, NOT an onboard input)
  deployable: background homography from ORB features + RANSAC between consecutive frames
              (animal boxes masked) -> what an onboard system can compute from pixels.
Feature at the animal box centre p (previous frame), H mapping prev -> cur:
  [du/diag, dv/diag, 0.5*log|det J|, rotation(J)]  (J = local Jacobian of H at p)."""
import cv2
import numpy as np


def apply_h(H, p):
    q = H @ np.array([p[0], p[1], 1.0]); return q[:2] / q[2]


def h_features(H, p, diag):
    if H is None or not np.all(np.isfinite(H)):
        return np.zeros(4, np.float32), 0.0
    q = apply_h(H, p)
    e = 1.0
    J = np.stack([(apply_h(H, p + [e, 0]) - q) / e, (apply_h(H, p + [0, e]) - q) / e], 1)
    det = np.linalg.det(J)
    if det <= 0:
        return np.zeros(4, np.float32), 0.0
    rot = np.arctan2(J[1, 0] - J[0, 1], J[0, 0] + J[1, 1])
    return np.array([(q[0] - p[0]) / diag, (q[1] - p[1]) / diag, 0.5 * np.log(det), rot], np.float32), 1.0


def plane_homography(K0, R0, t0, K1, R1, t1, up_w, Xground_w):
    """Homography induced by the ground plane through Xground_w (normal up_w)."""
    Rrel = R1 @ R0.T; trel = t1 - Rrel @ t0
    n = R0 @ up_w; X0 = R0 @ Xground_w + t0; d = -(n @ X0)
    return K1 @ (Rrel - np.outer(trel, n) / d) @ np.linalg.inv(K0)


_ORB = None


def orb_detect(gray, boxes, scale):
    global _ORB
    if _ORB is None:
        _ORB = cv2.ORB_create(nfeatures=2000, fastThreshold=10)
    mask = np.full(gray.shape, 255, np.uint8)
    for b in boxes:
        x, y, w, h = [v * scale for v in b]
        cv2.rectangle(mask, (int(x - 0.1 * w), int(y - 0.1 * h)), (int(x + 1.1 * w), int(y + 1.1 * h)), 0, -1)
    kp, des = _ORB.detectAndCompute(gray, mask)
    return np.float32([k.pt for k in kp]) / scale if kp else np.zeros((0, 2), np.float32), des


def match_homography(k0, d0, k1, d1, min_inliers=25):
    if d0 is None or d1 is None or len(k0) < 8 or len(k1) < 8:
        return None, 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    if len(m) < 8:
        return None, 0
    a = np.float32([k0[x.queryIdx] for x in m]); b = np.float32([k1[x.trainIdx] for x in m])
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    n = int(inl.sum()) if inl is not None else 0
    return (H if n >= min_inliers else None), n
