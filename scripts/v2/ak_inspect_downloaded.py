"""Run AFTER the official Animal Kingdom download (request form) has been placed
in datasets/animal_kingdom/. Measures real clip duration / fps / resolution for
rhino and large-herbivore clips and reads the Charades-style annotation CSVs.
Does nothing (and says so) if the data is not present."""
import sys
from pathlib import Path
import json

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AK = ROOT / "datasets/animal_kingdom"
OUT = ROOT / "outputs/v2/animal_kingdom"


def main():
    vids = {p.stem: p for p in AK.rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")}
    csvs = [p for p in AK.rglob("*.csv") if "action" in str(p).lower() or "annot" in str(p).lower()]
    if not vids:
        print("Animal Kingdom videos not found under", AK, "- complete the official request form first.")
        return 0
    want = pd.concat([pd.read_csv(OUT / "rhino_clips.csv").assign(group="rhino"),
                      pd.read_csv(OUT / "large_herbivore_clips.csv").rename(columns={"split": "type"}).assign(group="large_herbivore")])
    rows = []
    for vid, g in want.drop_duplicates("video_id")[["video_id", "group"]].values:
        p = vids.get(vid)
        if p is None:
            rows.append({"video_id": vid, "group": g, "found": False}); continue
        cap = cv2.VideoCapture(str(p))
        fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        rows.append({"video_id": vid, "group": g, "found": True, "fps": fps, "frames": n, "duration_s": n / fps if fps else None,
                     "width": cap.get(cv2.CAP_PROP_FRAME_WIDTH), "height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT)})
        cap.release()
    d = pd.DataFrame(rows); d.to_csv(OUT / "downloaded_clip_properties.csv", index=False)
    print(d.groupby("group")[["fps", "duration_s"]].describe().T)
    print("annotation csvs:", [str(c.relative_to(AK)) for c in csvs])
    return 0


if __name__ == "__main__":
    sys.exit(main())
