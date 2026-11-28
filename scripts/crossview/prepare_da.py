"""OPTIONAL drone domain-adaptation (DA) experiment - data split. Reported SEPARATELY from the zero-shot study.

Split by capture session (flight day / flight), decided a priori from video metadata only:
  rhino videos (already cropped in cache/crossview/drone_test.pkl, 1 frame/s):
      DA-train : flight days 2025-02-17, 2025-02-18
      DA-val   : flight day  2025-02-25
      DA-test  : flight days 2025-02-24, 2025-02-28, 2025-03-03, 2025-03-04, 2025-03-05, 2025-03-12
  non-rhino videos:
      DA-test  : the 9 official-VAL non-rhino videos already in drone_test.pkl (unchanged)
      DA-train / DA-val : official-TRAIN non-rhino videos downloaded for this experiment (fetch job 301),
                 chosen so that elephants (elep2, 2024-06-26) and giraffes (gira1, 2024-01-18) come from flight days
                 that do NOT occur in DA-test; zebras (zebr3 morning flights 08:47-08:55, 2025-08-02) share the DAY
                 (not the flight) with two DA-test zebra videos (12:05, 12:55) - flagged in the report;
                 gazelles are NOT used for DA training (all train gazelle flights are minutes apart from the test flight),
                 so drone Antelope in DA-test is a species never seen from the drone during adaptation.
Crops are built exactly like drone_test (GT boxes, 1.5x square crop, 224 px, Depth Anything V2 Small, 1 bg crop/frame).
Writes cache/crossview/da_{train,val,test}.pkl and datasets/manifests_crossview/da_split.json.
"""
import json, pickle, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/crossview"))

import cv2
import numpy as np

from prepare import Depth, base_crop, bg_boxes, encode
from src.crossview.labels import WILDBOX_MAP, fine_id

WB = ROOT / "datasets/wildbox"; CACHE = ROOT / "cache/crossview"; MAN = ROOT / "datasets/manifests_crossview"
RHINO_DAYS = {"train": {"20250217", "20250218"}, "val": {"20250225"},
              "test": {"20250224", "20250228", "20250303", "20250304", "20250305", "20250312"}}
NONRHINO = {"train": ["elep2/DJI_20240626142859_0001_V", "elep2/DJI_20240626143248_0002_V", "elep2/DJI_20240626143443_0003_V",
                      "gira1/DJI_20240118140338_0007_V", "zebr3/DJI_20250802085130_0007_V", "zebr3/DJI_20250802085520_0008_V"],
            "val": ["elep2/DJI_20240626143832_0004_V", "gira1/DJI_20240118140539_0008_V", "zebr3/DJI_20250802084740_0006_V"]}


def day(video):
    m = re.search(r"DJI_(\d{8})", video)
    return m.group(1) if m else None


def main():
    t0 = time.time(); rng = np.random.default_rng(2026)
    drone = pickle.load(open(CACHE / "drone_test.pkl", "rb"))
    split = {"train": [], "val": [], "test": []}
    for s in drone:
        top = s["file_path"].split("/")[0]
        if top.startswith("rhin"):
            d = day(s["video"]); sp = [k for k, v in RHINO_DAYS.items() if d in v]
            assert len(sp) == 1, (s["video"], d)
            split[sp[0]].append(s)
        else:
            split["test"].append(s)                     # official-VAL non-rhino videos: DA-test only
    # new non-rhino crops from official-TRAIN videos
    d = json.load(open(WB / "WildBox_train.json")); cats = {c["id"]: c["name"] for c in d["categories"]}
    want = {v: sp for sp, vs in NONRHINO.items() for v in vs}
    ims = {im["id"]: im["file_path"] for im in d["images"] if "/".join(im["file_path"].split("/")[:2]) in want}
    frames = defaultdict(list)
    for a in d["annotations"]:
        if a["image_id"] in ims:
            fp = ims[a["image_id"]]; parts = fp.split("/")
            frames[fp].append((a["bbox"], cats[a["category_id"]], f"{parts[1]}/{parts[2]}/t{a['track_id']}", parts[1]))
    by_seg = defaultdict(list)
    for fp in frames:
        by_seg[fp.rsplit("/", 1)[0]].append(fp)
    depth = Depth(); n_new = Counter()
    for seg, fps in sorted(by_seg.items()):
        sp = want["/".join(seg.split("/")[:2])]
        for fp in sorted(fps)[::10]:                    # 1 frame per second (10 Hz annotations), as drone_test
            rgb = cv2.cvtColor(cv2.imread(str(WB / fp)), cv2.COLOR_BGR2RGB); dep = depth(rgb)
            for b, spc, key, video in frames[fp]:
                r, d_, v_, _ = base_crop(rgb, dep, b); jr, jd = encode(r, d_, v_)
                split[sp].append({"src": "wildbox_da", "rgb": jr, "depth": jd, "label": fine_id(WILDBOX_MAP[spc]), "label_name": WILDBOX_MAP[spc],
                                  "species_raw": spc, "box_px": float(np.sqrt(b[2] * b[3])), "file_path": fp, "track": key, "video": video,
                                  "group": f"wildbox/{video}"})
                n_new[(sp, WILDBOX_MAP[spc])] += 1
            for bb in bg_boxes(rgb.shape[0], rgb.shape[1], [x[0] for x in frames[fp]], 1, rng, 0.05, 0.25):
                r, d_, v_, _ = base_crop(rgb, dep, bb); jr, jd = encode(r, d_, v_)
                split[sp].append({"src": "wildbox_da_bg", "rgb": jr, "depth": jd, "label": fine_id("Background"), "label_name": "Background",
                                  "species_raw": "background", "box_px": float(bb[2]), "file_path": fp, "track": None, "video": fp.split("/")[1],
                                  "group": f"wildbox/{fp.split('/')[1]}"})
                n_new[(sp, "Background")] += 1
        print("da crops", seg, sp, f"{time.time() - t0:.0f}s", flush=True)
    vids = {k: {s["video"] for s in v} for k, v in split.items()}
    assert not (vids["train"] & vids["val"]) and not (vids["train"] & vids["test"]) and not (vids["val"] & vids["test"]), "video leakage"
    rdays = {k: {day(s["video"]) for s in v if s["file_path"].startswith("rhin")} for k, v in split.items()}
    assert not (rdays["train"] & rdays["test"]) and not (rdays["val"] & rdays["test"]) and not (rdays["train"] & rdays["val"]), "rhino day leakage"
    for k, v in split.items():
        pickle.dump(v, open(CACHE / f"da_{k}.pkl", "wb"))
    summ = {k: {"n": len(v), "by_label": dict(Counter(s["label_name"] for s in v)), "videos": sorted(vids[k]),
                "rhino_flight_days": sorted(rdays[k])} for k, v in split.items()}
    rec = {"created": time.strftime("%FT%T"), "rule": __doc__, "rhino_days": {k: sorted(v) for k, v in RHINO_DAYS.items()},
           "nonrhino_train_val_videos": NONRHINO, "nonrhino_test": "the 9 official-VAL non-rhino WildBox videos (unchanged from drone_test)",
           "splits": summ, "new_crops": {f"{a}/{b}": c for (a, b), c in n_new.items()}}
    json.dump(rec, open(MAN / "da_split.json", "w"), indent=1)
    print(json.dumps({k: {"n": v["n"], "by_label": v["by_label"], "n_videos": len(v["videos"])} for k, v in summ.items()}, indent=1))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
