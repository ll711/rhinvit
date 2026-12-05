"""Unpaced sequential video benchmark using the real detector output for pose crops."""
import argparse
import csv
import math
import time
from collections import Counter, defaultdict
from contextlib import contextmanager

import cv2
import numpy as np
import torch

from accuracy import validation_thresholds
from core import (BENCH, CONFIG, MEAN, PROJECT, STD, csv_write, cuda_init, load_model, pause_point, precision, prepare_rgb,
                  read, to_detections, v3, write)
from models.fusion import scope
from src.data.transforms import bbox_center_size, get_affine_matrix, warp_rgb
from src.metrics.decode import crop_to_image, decode_heatmaps, heatmap_to_input
from src.utils.vis import draw_pose


SPEC = CONFIG["performance"]
CANVAS = tuple(SPEC["base_canvas_hw"])
DEST = BENCH / "video"
MODES = {"detection_only": (False, False, False, False),
         "detection_species": (True, False, False, False),
         "detection_species_semantics": (True, True, False, False),
         "detection_species_pose": (True, False, True, False),
         "complete_pipeline": (True, True, True, False),
         "complete_with_visualisation": (True, True, True, True)}


class StageTimer:
    def __init__(self):
        self.events = []

    @contextmanager
    def __call__(self, label):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            end.record()
            self.events.append((label, start, end, (time.perf_counter()-t0)*1000))

    def collect(self):
        torch.cuda.synchronize()
        result = defaultdict(lambda: [0.0, 0.0, 0])
        for name, a, b, wall in self.events:
            r = result[name]
            r[0] += a.elapsed_time(b)
            r[1] += wall
            r[2] += 1
        return result


def pose_batch(bgr, boxes):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensors, transforms = [], []
    for x0,y0,x1,y1 in boxes:
        center, size = bbox_center_size((x0,y0,x1-x0,y1-y0), 1.0, 1.25)
        affine = get_affine_matrix(center, size, (224,224))
        crop = warp_rgb(rgb, affine, (224,224))
        image = ((crop.astype(np.float32)/255 - MEAN) / STD).transpose(2,0,1)
        tensors.append(torch.from_numpy(np.ascontiguousarray(image)))
        transforms.append(affine)
    return torch.stack(tensors).cuda(), transforms


def probability(logits, index=0):
    return {key: x[index].float().sigmoid().cpu().numpy() for key, x in logits.items()}


@torch.inference_mode()
def predict_frame(model, bgr, mode, threshold, timer=None):
    species, semantic, pose, visual = MODES[mode]
    with scope(timer, "Image Preprocessing / Transfer"):
        x, scale = prepare_rgb(bgr, CANVAS)
        x = x[None].cuda()
    with precision("bf16"):
        out = model(x, timer=timer)
    result = to_detections(model, out, species=species, threshold=threshold, timer=timer)[0]
    h,w = bgr.shape[:2]
    boxes = result["boxes"] / scale
    boxes[:, [0,2]] = boxes[:, [0,2]].clip(0, w)
    boxes[:, [1,3]] = boxes[:, [1,3]].clip(0, h)
    result["boxes"] = boxes
    if semantic:
        with scope(timer, "Semantic Output Transfer"):
            result["semantic_frame"] = probability(out["semantic_logits"])
    pose_indices = np.flatnonzero((boxes[:,2] - boxes[:,0] > 1) & (boxes[:,3] - boxes[:,1] > 1)) if pose else []
    result["poses"] = []
    for left in range(0, len(pose_indices), 4):
        ids = pose_indices[left:left+4]
        with scope(timer, "Predicted Box Crop / Transfer"):
            crops, matrices = pose_batch(bgr, boxes[ids])
        with precision("bf16"):
            hm, aux = model.pose_with_features(crops, timer=timer)
        with scope(timer, "Pose Post-processing"):
            points, scores = decode_heatmaps(hm.float().cpu().numpy())
            points = heatmap_to_input(points,224,56)
            for i, (key, matrix) in enumerate(zip(ids, matrices)):
                semantic_pose = probability(aux, i) if semantic else {}
                result["poses"].append({"box_index": int(key), "xy": crop_to_image(points[i], matrix),
                                        "scores": scores[i], "features": semantic_pose})
    if not visual:
        return result, None
    with scope(timer, "Overlay Rendering"):
        overlay = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for p in result["poses"]:
            overlay = draw_pose(overlay, p["xy"], (p["scores"] >= 0.1).astype(np.uint8), radius=3)
        palette = (12,226,182)
        for i, (x0,y0,x1,y1) in enumerate(boxes.astype(int)):
            label = v3.FINE[int(result["probs"][i].argmax())]
            cv2.rectangle(overlay, (x0,y0), (x1,y1), palette, 1)
            cv2.putText(overlay, f"{label} {result['scores'][i]:.2f}", (x0, max(12,y0-3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, palette, 1, cv2.LINE_AA)
        cv2.putText(overlay, f"D  |  {len(boxes)} detections  |  {len(result['poses'])} pose crops",
                    (14,22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, palette, 1, cv2.LINE_AA)
        if result.get("semantic_frame"):
            first = result["poses"][0]["features"] if result["poses"] else result["semantic_frame"]
            drop = (float(first["head_drop"][0]) - 0.5) * 2.0
            cv2.putText(overlay, f"Nose-neck vertical offset {drop:+.2f} box heights",
                        (14,44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, palette, 1, cv2.LINE_AA)
            for i, name in enumerate(("context_rgb", "appearance_rgb")):
                color = tuple(int(np.clip(v,0,1)*255) for v in first[name])
                cv2.rectangle(overlay, (14+108*i,53), (35+108*i,64), color, -1)
                cv2.putText(overlay, name.removesuffix("_rgb"), (40+108*i,63), cv2.FONT_HERSHEY_SIMPLEX, 0.37, palette, 1, cv2.LINE_AA)
        overlay = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    return result, overlay


def source_meta(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {path}")
    result = {"source_width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "source_height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
              "source_nominal_fps": cap.get(cv2.CAP_PROP_FPS), "source_frames": round(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return result


def load_next(cap):
    ok, image = cap.read()
    return image if ok else None


def config_summary(rows, meta, elapsed):
    t = np.array([r["latency_ms"] for r in rows], np.float64)
    arr = np.sort(t)
    slow = lambda p: 1000/arr[-max(1,math.ceil(len(arr)*p)):].mean()
    return {**meta, "frames": len(rows), "elapsed_s": elapsed, "average_fps": len(rows)/elapsed,
            "median_frame_fps": 1000/np.percentile(t,50), "low_1pct_fps": slow(0.01), "low_0_1pct_fps": slow(0.001),
            "p50_ms": np.percentile(t,50), "p95_ms": np.percentile(t,95), "p99_ms": np.percentile(t,99),
            "mean_detected": np.mean([int(r["detections"]) for r in rows]), "mean_pose_crops": np.mean([int(r["pose_crops"]) for r in rows]),
            "max_detected": max(int(r["detections"]) for r in rows), "max_pose_crops": max(int(r["pose_crops"]) for r in rows),
            "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
            "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20}


def annotated_video():
    clips = defaultdict(list)
    for row in v3.manifest("wb_test"):
        if row["seg"].startswith(("rhin1/", "rhin2/")):
            clips[row["video"]].append(row)
    count = SPEC["video_warmup_frames"] + SPEC["video_measure_frames_per_source"]
    candidates = [rows for rows in clips.values() if len(rows) >= count]
    if candidates:
        rows = max(candidates, key=lambda r: (len({len(item["boxes"]) for item in r}), len(r)))[:count]
    else:
        ordered = sorted(clips.values(), key=lambda r: (len({len(item["boxes"]) for item in r}), len(r)), reverse=True)
        rows = [row for flight in ordered for row in flight][:count]
        if len(rows) != count:
            return None, None
    path = DEST / "wildbox_annotated_sequence.mp4"
    if not path.exists():
        meta = rows[0]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (meta["w"], meta["h"]))
        if not writer.isOpened():
            raise RuntimeError("Unable to encode the annotated WildBox sequence")
        for row in rows:
            image = cv2.imread(str(v3.DATA / row["file"]))
            if image is None:
                raise FileNotFoundError(row["file"])
            writer.write(image)
        writer.release()
    write(DEST / "wildbox_annotated_sequence_manifest.json", [
        {"frame": i, "file": row["file"], "reference_animal_count": len(row["boxes"])} for i,row in enumerate(rows)])
    return path, [len(row["boxes"]) for row in rows]


def run_clip(model, model_name, mode, path, clip, rep, threshold, *, seconds=None, counts=None, profile=False):
    pause_point("video", f"{model_name}/{mode}/{clip}/repeat {rep}")
    meta = {"model": model_name, "mode": mode, "source": clip, "repeat": rep, "precision": "bf16",
            "model_width": CANVAS[1], "model_height": CANVAS[0], "score_threshold": threshold,
            "final_nms_iou": SPEC["nms_iou"], **source_meta(path)}
    print(f"Video {model_name} {mode} {clip} repeat {rep}{' sustained' if seconds else ''}", flush=True)
    cap = cv2.VideoCapture(str(path))
    warm = SPEC["video_warmup_frames"]
    for _ in range(warm):
        buffer = load_next(cap)
        if buffer is None:
            raise RuntimeError("Video ended in the warm-up")
        predict_frame(model, buffer, mode, threshold)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    writer = None
    if MODES[mode][-1]:
        out = DEST / f"overlay_{clip}_rep{rep}.mp4"
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), meta["source_nominal_fps"],
                                 (meta["source_width"], meta["source_height"]))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot initialise {out}")
    label = "sustained" if seconds else ("profile" if profile else "sequence")
    tag = f"{label}_{model_name}_{mode}_{clip}_rep{rep}"
    raw_path = DEST / f"{tag}.csv"
    live_stream = raw_path.open("w", newline="", encoding="utf-8") if seconds else None
    live_writer = None
    rows, timings, examples = [], [], []
    frame_number = 0
    heads = Counter()
    started_unix, started = time.time(), time.perf_counter()
    index = warm
    limit = SPEC["video_measure_frames_per_source"]
    while (time.perf_counter()-started < seconds) if seconds else (frame_number < limit):
        start = time.perf_counter()
        bgr = load_next(cap)
        if bgr is None:
            if not seconds:
                raise RuntimeError("Video ended before the required 300 sequential frames")
            cap.release()
            cap = cv2.VideoCapture(str(path))
            bgr = load_next(cap)
            index = 0
            if bgr is None:
                raise RuntimeError("Video decode failed after a loop boundary")
        timer = StageTimer() if profile else None
        output, overlay = predict_frame(model, bgr, mode, threshold, timer)
        if writer is not None:
            writer.write(overlay)
        torch.cuda.synchronize()
        end = time.perf_counter()
        frame_number += 1
        row = {"model": model_name, "mode": mode, "source": clip, "repeat": rep, "frame": frame_number,
               "source_index": index, "seconds_from_start": end-started, "timestamp_unix_s": time.time(),
               "latency_ms": (end-start)*1000, "detections": len(output["boxes"]), "pose_crops": len(output["poses"]),
               "reference_animals": counts[index] if counts is not None else None,
               "allocated_mib": torch.cuda.memory_allocated()/2**20, "reserved_mib": torch.cuda.memory_reserved()/2**20}
        if live_stream is not None:
            if live_writer is None:
                live_writer = csv.DictWriter(live_stream, list(row))
                live_writer.writeheader()
            live_writer.writerow(row)
            if frame_number % 256 == 0:
                live_stream.flush()
        else:
            rows.append(row)
        for key in ("semantic_frame", "poses"):
            if output.get(key):
                heads[key] += 1
        if not seconds and len(examples) < 3 and (frame_number == 1 or output["poses"]):
            examples.append({"frame": index, **output})
        if timer is not None:
            timings.extend({"model": model_name, "source": clip, "repeat": rep, "frame": frame_number, "module": key,
                            "cuda_event_ms": val[0], "host_dispatch_ms": val[1], "calls": val[2]} for key,val in timer.collect().items())
        index += 1
        if seconds and frame_number % 2000 == 0:
            print(f"Sustained: {frame_number} frames in {end-started:.1f}s", flush=True)
    if writer is not None:
        writer.release()
    elapsed = time.perf_counter()-started
    cap.release()
    if live_stream is not None:
        live_stream.close()
        with raw_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    else:
        csv_write(raw_path, rows)
    if examples:
        write(DEST / f"{tag}_examples.json", examples)
    if profile:
        csv_write(DEST / f"module_{model_name}_{rep}.csv", timings)
    result = config_summary(rows, {**meta, "protocol": label, "warmup": warm, "start_unix": started_unix,
                                   "end_unix": time.time(), "frames_with_semantic_output": heads["semantic_frame"],
                                   "frames_with_pose_output": heads["poses"]}, elapsed)
    write(DEST / f"{tag}.json", result)
    print(f"Video {tag}: {result['average_fps']:.2f} FPS, {result['frames']} frames, {result['frames_with_pose_output']} with pose", flush=True)


def files_to_csv():
    records = [read(path) for pattern in ("sequence_*.json", "sustained_*.json", "profile_*.json")
               for path in sorted(DEST.glob(pattern)) if not path.name.endswith("_examples.json")]
    csv_write(BENCH / "video_benchmark.csv", records)
    counts = defaultdict(list)
    for path in sorted(DEST.glob("sequence_*complete_pipeline*.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                for field in ("detections", "reference_animals"):
                    if row[field] != "":
                        counts[(row["source"],field,int(row[field]))].append(float(row["latency_ms"]))
    csv_write(BENCH / "video_instance_scaling.csv", [{"source": source, "count_basis": basis,"instances": n,
                  "frames": len(v),"fps": 1000/np.mean(v),"median_ms": np.median(v),"p95_ms": np.percentile(v,95)}
                  for (source,basis,n),v in sorted(counts.items())])
    modules = defaultdict(list)
    for path in sorted(DEST.glob("module_*.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                modules[(row["model"],row["module"])].append((float(row["cuda_event_ms"]),float(row["host_dispatch_ms"]),int(row["calls"])))
    csv_write(BENCH / "module_latency.csv", [{"model": model,"module": module,"profiled_frames": len(values),
                "cuda_mean_ms": np.mean(values,axis=0)[0], "cuda_p95_ms": np.percentile(values,95,axis=0)[0],
                "host_dispatch_mean_ms": np.mean(values,axis=0)[1], "mean_calls_when_present": np.mean(values,axis=0)[2]}
                for (model,module),values in sorted(modules.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("sustained", "clips", "modules", "summarize", "all"), default="all")
    phase = parser.parse_args().phase
    DEST.mkdir(parents=True, exist_ok=True)
    if phase == "summarize":
        files_to_csv()
        return
    cuda_init()
    model = load_model("D")
    cutoffs = validation_thresholds(model,"D",CANVAS)
    threshold = cutoffs["thresholds"]["ap"]
    aerial_threshold = cutoffs["thresholds"]["wb"]
    paths = [PROJECT / name for name in SPEC["video_cases"]]
    if phase in ("sustained", "all"):
        if not (DEST / "sustained_D_complete_pipeline_nestler_2_close_rep1.json").exists():
            run_clip(model,"D","complete_pipeline",paths[-1],"nestler_2_close",1,threshold,seconds=SPEC["sustained_seconds"])
        files_to_csv()
    if phase in ("clips", "all"):
        if not (DEST / "sustained_D_complete_pipeline_nestler_2_close_rep1.json").exists():
            run_clip(model,"D","complete_pipeline",paths[-1],"nestler_2_close",1,threshold,seconds=SPEC["sustained_seconds"])
            files_to_csv()
        for i, path in enumerate(paths,1):
            clip = f"nestler_{i}"
            for mode in MODES:
                for rep in range(1,SPEC["video_repeats"]+1):
                    done = DEST / f"sequence_D_{mode}_{clip}_rep{rep}.json"
                    if not done.exists():
                        run_clip(model,"D",mode,path,clip,rep,threshold)
        ann, counts = annotated_video()
        if ann is not None:
            for rep in range(1,SPEC["video_repeats"]+1):
                if not (DEST / f"sequence_D_complete_pipeline_wildbox_annotated_rep{rep}.json").exists():
                    run_clip(model,"D","complete_pipeline",ann,"wildbox_annotated",rep,aerial_threshold,counts=counts)
        files_to_csv()
    if phase in ("modules", "all"):
        del model
        for name in ("D", "E", "A"):
            model = load_model(name)
            cutoff = validation_thresholds(model,name,CANVAS)["thresholds"]["ap"]
            for rep in range(1,SPEC["video_repeats"]+1):
                if not (DEST / f"profile_{name}_complete_pipeline_nestler_2_rep{rep}.json").exists():
                    run_clip(model,name,"complete_pipeline",paths[-1],"nestler_2",rep,cutoff,profile=True)
        files_to_csv()


if __name__ == "__main__":
    main()
