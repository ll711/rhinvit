"""Run the frozen pipeline on a folder of frames or a video file.

  python code/tools/infer_frames.py --model r2_D_s123 --input <folder-or-video> --out <output-folder> [--render] [--every 1]

Outputs: predictions.json and predictions.csv (one row per detection: frame, bbox, detector score, English species
or 'Unknown', confidence, coarse class, keypoints for pose-trained models, behaviour = null) and, with --render,
an annotated MP4 ('Rhinoceros | Confidence: 96.2%' / 'Unknown').
"""
import argparse, csv, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from rhinovit_deploy.pipeline import Pipeline, label_text
from rhinovit_deploy.release import inference_config


def frames(src, every):
    p = Path(src)
    if p.is_dir():
        for i, f in enumerate(sorted(x for x in p.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png"))):
            if i % every == 0:
                yield f.name, cv2.imread(str(f))
    else:
        cap = cv2.VideoCapture(str(p)); i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % every == 0:
                yield f"frame_{i:06d}", img
            i += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="release model id (default: the primary zero-shot model)")
    ap.add_argument("--input", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--render", action="store_true"); ap.add_argument("--every", type=int, default=1); ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args()
    mid = a.model or inference_config()["default_model"]
    pipe = Pipeline(mid); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    recs, writer, t0, n = [], None, time.time(), 0
    for name, bgr in frames(a.input, a.every):
        res = pipe(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); n += 1
        for r in res:
            recs.append({"frame": name, **{k: v for k, v in r.items() if k != "probs"}})
        if a.render:
            img = bgr.copy()
            for r in res:
                x, y, w, h = [int(v) for v in r["bbox_xywh"]]
                col = (40, 120, 235) if r["species"] == "Rhinoceros" else ((150, 150, 150) if r["unknown"] else (40, 180, 90))
                cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
                cv2.putText(img, label_text(r), (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
                for kx, ky, kv in (r.get("keypoints") or {}).values():
                    if kv >= r.get("keypoint_draw_threshold", 1.0):
                        cv2.circle(img, (int(kx), int(ky)), 4, (0, 255, 255), -1, cv2.LINE_AA)
            if writer is None:
                writer = cv2.VideoWriter(str(out / "predictions.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (img.shape[1], img.shape[0]))
            writer.write(img)
    if writer is not None:
        writer.release()
    json.dump({"model": mid, "frames": n, "seconds": time.time() - t0, "detections": recs}, open(out / "predictions.json", "w", encoding="utf-8"), indent=1)
    if recs:
        with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
            W = csv.DictWriter(f, fieldnames=list(recs[0])); W.writeheader(); [W.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()}) for r in recs]
    print(f"{n} frames, {len(recs)} detections, {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
