"""AP-10K keypoint definition (official order, 17 keypoints) and OKS sigmas.

Keypoint names / skeleton are read from the annotation file's category 45 entry;
the sigmas and flip pairs follow the AP-10K reference config used by mmpose
(configs/_base_/datasets/ap10k.py). Note: AP-10K has NO horn / ear keypoints.
"""
import numpy as np

RHINO_CATEGORY_ID = 45
KEYPOINT_NAMES = [
    "left_eye", "right_eye", "nose", "neck", "root_of_tail",
    "left_shoulder", "left_elbow", "left_front_paw",
    "right_shoulder", "right_elbow", "right_front_paw",
    "left_hip", "left_knee", "left_back_paw",
    "right_hip", "right_knee", "right_back_paw",
]
NUM_KEYPOINTS = len(KEYPOINT_NAMES)
FLIP_PAIRS = [(0, 1), (5, 8), (6, 9), (7, 10), (11, 14), (12, 15), (13, 16)]
# 1-based skeleton from the annotation file, converted to 0-based
SKELETON = [(a - 1, b - 1) for a, b in [
    [1, 2], [1, 3], [2, 3], [3, 4], [4, 5], [4, 6], [6, 7], [7, 8], [4, 9], [9, 10],
    [10, 11], [5, 12], [12, 13], [13, 14], [5, 15], [15, 16], [16, 17]]]
OKS_SIGMAS = np.array([0.025, 0.025, 0.026, 0.035, 0.035, 0.079, 0.072, 0.062, 0.079,
                       0.072, 0.062, 0.107, 0.087, 0.089, 0.107, 0.087, 0.089], dtype=np.float64)
# Keypoint groups used for analysis (feature families in the spec)
GROUPS = {
    "head": [0, 1, 2],
    "neck_tail": [3, 4],
    "front_limbs": [5, 6, 7, 8, 9, 10],
    "hind_limbs": [11, 12, 13, 14, 15, 16],
}


def flip_permutation():
    perm = list(range(NUM_KEYPOINTS))
    for a, b in FLIP_PAIRS:
        perm[a], perm[b] = b, a
    return np.array(perm, dtype=np.int64)
