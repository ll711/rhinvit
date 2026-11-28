"""Phase 2: inspect the AP-10K rhino subset (split 1) and save stats + figures."""
import _bootstrap  # noqa: F401
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.ap10k_dataset import load_rhino_split
from src.data.ap10k_meta import KEYPOINT_NAMES, NUM_KEYPOINTS, SKELETON, flip_permutation
from src.utils.vis import draw_pose, montage, save_rgb

ROOT = _bootstrap.ROOT
DATA = ROOT / "datasets/ap10k/ap-10k"
OUT = ROOT / "outputs/dataset"


def main():
    (OUT / "vis").mkdir(parents=True, exist_ok=True)
    report, rows, hashes, problems = {}, [], {}, []
    cat_check = json.load(open(DATA / "annotations/ap10k-train-split1.json"))["categories"]
    cat = [c for c in cat_check if c["id"] == 45][0]
    assert cat["keypoints"] == KEYPOINT_NAMES, "keypoint order mismatch"
    assert [(a - 1, b - 1) for a, b in cat["skeleton"]] == SKELETON
    report["category"] = cat
    report["flip_permutation"] = flip_permutation().tolist()
    for split in ["train", "val", "test"]:
        images, anns, gt = load_rhino_split(DATA, split, 1)
        per_img = Counter(a["image_id"] for a in anns)
        vis_counts = np.zeros((NUM_KEYPOINTS, 3), int)
        for a in anns:
            im = images[a["image_id"]]
            p = DATA / "data" / im["file_name"]
            raw = p.read_bytes()
            h = hashlib.md5(raw).hexdigest()
            hashes.setdefault(h, []).append((split, a["image_id"]))
            arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                problems.append(f"{split} {im['file_name']} unreadable")
            elif arr.shape[:2] != (im["height"], im["width"]):
                problems.append(f"{split} {im['file_name']} size {arr.shape[:2]} != json {(im['height'], im['width'])}")
            x, y, w, hh = a["bbox"]
            if x < -1 or y < -1 or x + w > im["width"] + 1 or y + hh > im["height"] + 1 or w <= 1 or hh <= 1:
                problems.append(f"{split} ann {a['id']} bbox {a['bbox']} outside image {im['width']}x{im['height']}")
            kp = np.array(a["keypoints"], float).reshape(NUM_KEYPOINTS, 3)
            for k in range(NUM_KEYPOINTS):
                vis_counts[k, int(kp[k, 2])] += 1
            lab = kp[:, 2] > 0
            if lab.sum() != a["num_keypoints"]:
                problems.append(f"{split} ann {a['id']} num_keypoints {a['num_keypoints']} != labelled {lab.sum()}")
            inside_img = ((kp[lab, 0] >= 0) & (kp[lab, 0] < im["width"]) & (kp[lab, 1] >= 0) & (kp[lab, 1] < im["height"]))
            inside_box = ((kp[lab, 0] >= x - 2) & (kp[lab, 0] <= x + w + 2) & (kp[lab, 1] >= y - 2) & (kp[lab, 1] <= y + hh + 2))
            if (~inside_img).any():
                problems.append(f"{split} ann {a['id']} {int((~inside_img).sum())} keypoints outside image")
            if (kp[~lab, :2] != 0).any():
                problems.append(f"{split} ann {a['id']} unlabelled keypoint with non-zero coords")
            rows.append({"split": split, "ann_id": a["id"], "image_id": a["image_id"], "file": im["file_name"],
                         "img_w": im["width"], "img_h": im["height"], "bbox_w": w, "bbox_h": hh, "area": a["area"],
                         "bbox_frac_of_image": w * hh / (im["width"] * im["height"]),
                         "num_keypoints": a["num_keypoints"], "kp_outside_bbox": int((~inside_box).sum()),
                         "instances_in_image": per_img[a["image_id"]], "background_id": im.get("background"),
                         "iscrowd": a["iscrowd"]})
        report[split] = {
            "images": len(images), "instances": len(anns),
            "instances_per_image": dict(Counter(per_img.values())),
            "zero_keypoint_instances": sum(a["num_keypoints"] == 0 for a in anns),
            "visibility_counts_per_keypoint": {KEYPOINT_NAMES[k]: {"v0_unlabelled": int(vis_counts[k, 0]),
                                                                   "v1": int(vis_counts[k, 1]), "v2": int(vis_counts[k, 2])}
                                               for k in range(NUM_KEYPOINTS)},
            "visibility_flag_totals": {"0": int(vis_counts[:, 0].sum()), "1": int(vis_counts[:, 1].sum()),
                                       "2": int(vis_counts[:, 2].sum())},
        }
        # visualise every image with all GT rhino instances
        vis_imgs = []
        for iid in sorted(images):
            im = images[iid]
            img = cv2.cvtColor(cv2.imread(str(DATA / "data" / im["file_name"])), cv2.COLOR_BGR2RGB)
            for a in [a for a in anns if a["image_id"] == iid]:
                kp = np.array(a["keypoints"], float).reshape(NUM_KEYPOINTS, 3)
                x, y, w, hh = map(int, a["bbox"])
                cv2.rectangle(img, (x, y), (x + w, y + hh), (255, 255, 255), 2)
                img = draw_pose(img, kp[:, :2], kp[:, 2])
            (OUT / "vis" / split).mkdir(exist_ok=True)
            save_rgb(OUT / "vis" / split / f"{iid}.jpg", img)
            s = 256 / max(img.shape[:2])
            vis_imgs.append(cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s))))
        save_rgb(OUT / f"montage_{split}.jpg", montage(vis_imgs, 8))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "instances.csv", index=False)
    # leakage checks
    ids = {s: set(df[df.split == s].image_id) for s in ["train", "val", "test"]}
    files = {s: set(df[df.split == s].file) for s in ["train", "val", "test"]}
    report["leakage"] = {
        "image_id_overlap": {f"{a}-{b}": len(ids[a] & ids[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]},
        "file_overlap": {f"{a}-{b}": len(files[a] & files[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]},
        "identical_image_bytes_across_splits": [v for v in hashes.values() if len({s for s, _ in v}) > 1],
    }
    desc = df.groupby("split")[["img_w", "img_h", "bbox_w", "bbox_h", "area", "bbox_frac_of_image", "num_keypoints"]].describe().T
    desc.to_csv(OUT / "describe_by_split.csv")
    report["area_bins_COCO"] = {s: {"small(<32^2)": int((g.area < 32 ** 2).sum()), "medium": int(((g.area >= 32 ** 2) & (g.area < 96 ** 2)).sum()),
                                    "large(>=96^2)": int((g.area >= 96 ** 2).sum())} for s, g in df.groupby("split")}
    report["background_id_counts"] = {s: {str(k): int(v) for k, v in g.drop_duplicates("image_id").background_id.value_counts().items()}
                                      for s, g in df.groupby("split")}
    report["kp_outside_bbox_total"] = int(df.kp_outside_bbox.sum())
    report["problems"] = problems
    with open(OUT / "dataset_stats.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ["train", "val", "test"]}, indent=1)[:4000])
    print(json.dumps({k: report[k] for k in ["leakage", "area_bins_COCO", "background_id_counts", "kp_outside_bbox_total"]}, indent=1))
    print("problems:", len(problems)); print("\n".join(problems[:50]))


if __name__ == "__main__":
    main()
