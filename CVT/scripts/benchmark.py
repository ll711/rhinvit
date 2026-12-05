"""Matched precision, resolution and batch sweeps on real image inputs."""
import argparse
import csv
import gc
import importlib.metadata
import os
import platform
import time
from contextlib import contextmanager, nullcontext

import cv2
import numpy as np
import torch
import torchvision

from core import (BENCH, CONFIG, MODEL_IDS, ROOT, checkpoint_path, csv_write, cuda_init, decode_boxes, digest,
                  load_model, pause_point, pose_data, precision, prepare_rgb, read, species_probabilities, to_detections, v3, write)
from src.data.transforms import bbox_center_size, get_affine_matrix, warp_depth, warp_rgb, normalize_depth
from src.metrics.decode import crop_to_image, decode_heatmaps, heatmap_to_input


SPEC = CONFIG["performance"]
RECORDS = BENCH / "configurations"


def mib(value):
    return value / 2**20


def rss_mib():
    with open("/proc/self/statm") as stream:
        return mib(int(stream.read().split()[1]) * os.sysconf("SC_PAGE_SIZE"))


def environment():
    hostenv = BENCH / "host_environment.json"
    libs = {name: importlib.metadata.version(name) for name in
            ("torch", "torchvision", "numpy", "scipy", "timm", "pycocotools")}
    libs["opencv"] = cv2.__version__
    gpu = torch.cuda.get_device_properties(0)
    write(BENCH / "benchmark_environment.json", {"host": read(hostenv) if hostenv.exists() else None, "libraries": libs,
          "python": platform.python_version(), "container_kernel": platform.release(), "container_os": platform.platform(),
          "gpu": gpu.name, "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
          "cuda_compute_capability": [gpu.major, gpu.minor], "torch_available_gpu_memory_mib": mib(gpu.total_memory),
          "has_flash_sdpa": torch.backends.cuda.is_flash_attention_available(), "tf32": False,
          "precision_definition": "CUDA BF16 / FP16 autocast with FP32 sensitive operations, and FP32 with TF32 disabled",
          "image": "rhino-vit:cu128 (existing local image)", "container": "rhinovit-cvt-20261205",
          "benchmarks_are_serial_on_one_GPU": True, "protocol": SPEC})


def image_choices():
    whole = v3.manifest("wb_test")
    rhinos = [row for row in whole if any(box["label"] == "Rhinoceros" for box in row["boxes"])]
    rows = [rhinos[j] for j in np.linspace(0, len(rhinos)-1, 16, dtype=int)]
    write(BENCH / "image_inputs.json", [row["file"] for row in rows])
    return rows


def plans(name):
    base = tuple(SPEC["base_canvas_hw"])
    dims = [tuple(v) for v in SPEC["resolutions_hw"]]
    if name == "V1":
        return [("gpu_pose_cached_depth", (224,224), p, 1) for p in SPEC["precisions"]] + [
            ("gpu_pose_cached_depth", (224,224), "bf16", b) for b in SPEC["batches"][1:]] + [
            ("image_pose_cached_depth", (224,224), "bf16", 1)]
    if name.startswith("CvT-depth-"):
        return [("gpu_detection_cached_depth", base, "bf16", 1)]
    rows = [("gpu_detection", base, p, 1) for p in SPEC["precisions"]]
    rows += [("gpu_detection", shape, "bf16", 1) for shape in dims if shape != base]
    rows += [("gpu_detection", (224,224), "bf16", b) for b in SPEC["batches"][1:]]
    rows += [("image_detection", base, p, 1) for p in SPEC["precisions"]]
    if name in SPEC["image_resolution_models"]:
        rows += [("image_detection", shape, "bf16", 1) for shape in dims if shape != base]
    if name in ("A", "B", "C", "D", "E", "SingleConv"):
        rows += [("gpu_pose_rgb", (224,224), "bf16", 1)]
    return rows


def config_id(name, mode, canvas, amp, batch):
    return f"{name}_{mode}_{canvas[1]}x{canvas[0]}_{amp}_b{batch}"


@contextmanager
def proposal_nms_events(events):
    original = torchvision.ops.nms

    def wrapped(boxes, scores, iou_threshold):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = original(boxes, scores, iou_threshold)
        end.record()
        events.append((start, end))
        return result

    torchvision.ops.nms = wrapped
    try:
        yield
    finally:
        torchvision.ops.nms = original


def read_bgr(row):
    path = v3.DATA / row["file"]
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def prepare_frames(rows, canvas):
    return torch.stack([prepare_rgb(read_bgr(row), canvas)[0] for row in rows], dim=0)


def pose_crop(ds, i, depth):
    ann = ds.instances[i]
    rgb = ds.get_image(ann["image_id"])
    center, size = bbox_center_size(ann["bbox"], 1.0, ds.bbox_padding)
    side = ds.input_size
    affine = get_affine_matrix(center, size, (side, side))
    crop = warp_rgb(rgb, affine, (side, side))
    rgb = (crop.astype(np.float32).transpose(2, 0, 1) / 255.0 - ds.mean) / ds.std
    if depth:
        values, mask = warp_depth(ds.get_depth(ann["image_id"]), affine, (side, side))
        d = normalize_depth(values, mask)
        return torch.from_numpy(rgb), torch.from_numpy(d[None].astype(np.float32)), affine
    return torch.from_numpy(rgb), None, affine


def input_factory(name, mode, canvas, batch, inputs, model):
    if "pose" in mode:
        cached = name == "V1"
        ds = pose_data("test", depth=cached)
        if cached:
            data = model.backbone.data_config
            ds.mean = np.array(data["mean"], np.float32).reshape(3,1,1)
            ds.std = np.array(data["std"], np.float32).reshape(3,1,1)
        def provider(i):
            x, d, transforms = zip(*(pose_crop(ds, (i*batch+j) % len(ds), cached) for j in range(batch)))
            return torch.stack(x), (torch.stack(d) if cached else None), transforms
        return provider
    if "cached_depth" in mode:
        previous = v3.DEPTH_CACHE
        v3.DEPTH_CACHE = ROOT.parent / "experiments/v3_cvt_depth_comparison/data/depth_cache"
        try:
            rows = v3.DetDataset(inputs, canvas, train=False, depth=True)
            data = [rows[i] for i in range(batch)]
        finally:
            v3.DEPTH_CACHE = previous
        return lambda i: (torch.stack([row["img"] for row in data]),
                          (torch.stack([row["depth"] for row in data]), torch.stack([row["depth_valid"] for row in data])), None)
    if mode == "image_detection":
        def image_provider(i):
            rows = [inputs[(i * batch + j) % len(inputs)] for j in range(batch)]
            images = [read_bgr(row) for row in rows]
            prepared = [prepare_rgb(img, canvas) for img in images]
            return torch.stack([x for x, _ in prepared]), None, [(s, *img.shape[:2]) for (_, s), img in zip(prepared, images)]
        return image_provider
    return lambda i: (prepare_frames([inputs[(i * batch + j) % len(inputs)] for j in range(batch)], canvas), None, None)


def to_device(x, depth):
    if isinstance(depth, tuple):
        depth = tuple(t.cuda() for t in depth)
    elif depth is not None:
        depth = depth.cuda()
    return x.cuda(), depth


def raw_forward(model, mode, x, depth):
    if "pose" in mode:
        return model(x, depth) if depth is not None else model.pose(x)
    return model(x, *depth) if depth is not None else model(x)


def raw_species(model, out):
    boxes, _, queries = decode_boxes(out)
    return species_probabilities(model, out, boxes, queries)


def benchmark_config(model, details, inputs):
    name, mode = details["model"], details["mode"]
    canvas = details["height"], details["width"]
    batch, amp = details["batch"], details["precision"]
    provider = input_factory(name, mode, canvas, batch, inputs, model)
    is_image = mode.startswith("image_")
    is_pose = "pose" in mode
    x, depth = (None, None) if is_image else to_device(*provider(0)[:2])
    nms_capture = []
    include_probe = not is_image and not is_pose

    def measure(index, timed):
        begin = time.perf_counter()
        if is_image:
            px, pd, transforms = provider(index)
            image, distance = to_device(px, pd)
        else:
            image, distance = x, depth
        start = torch.cuda.Event(enable_timing=True) if timed and not is_image else None
        end = torch.cuda.Event(enable_timing=True) if start is not None else None
        nms_capture.clear()
        if start is not None:
            start.record()
        with proposal_nms_events(nms_capture) if include_probe and timed else nullcontext():
            with precision(amp):
                result = raw_forward(model, mode, image, distance)
            if not is_image and not is_pose:
                raw_species(model, result)
        if end is not None:
            end.record()
            end.synchronize()
        if is_image and is_pose:
            xy, _ = decode_heatmaps(result.float().cpu().numpy())
            coords = heatmap_to_input(xy, 224, 56)
            for coord, matrix in zip(coords, transforms):
                crop_to_image(coord, matrix)
        elif is_image:
            detections = to_detections(model, result)
            if len(detections) != batch:
                raise RuntimeError("Unexpected number of detection outputs")
            for pred, (scale, height, width) in zip(detections, transforms):
                pred["boxes"] /= scale
                pred["boxes"][:, [0, 2]] = pred["boxes"][:, [0, 2]].clip(0, width)
                pred["boxes"][:, [1, 3]] = pred["boxes"][:, [1, 3]].clip(0, height)
        if end is None:
            torch.cuda.synchronize()
        nms_ms = sum(a.elapsed_time(b) for a,b in nms_capture)
        total = 1000*(time.perf_counter()-begin)
        gpu_inclusive = start.elapsed_time(end) if start is not None else None
        return total if is_image else max(0.0001, (gpu_inclusive or 0) - nms_ms), gpu_inclusive, nms_ms

    high = details["width"] >= SPEC["high_resolution_min_width"]
    check_x, check_depth = to_device(*provider(0)[:2]) if is_image else (x, depth)
    with precision(amp):
        check = raw_forward(model, mode, check_x, check_depth)
    components = [check] if is_pose else [check["dec"][-1]["box"], check["dec"][-1]["obj"], raw_species(model, check)]
    if not all(bool(torch.isfinite(value).all()) for value in components):
        raise RuntimeError("Non-finite checkpoint inference in the requested precision")
    del check, components, check_x, check_depth
    qualification = []
    if high:
        measure(0, False)
        qualification = [measure(i, True)[0] for i in range(3)]
        predicted = np.median(qualification) * (SPEC["iterations"] + SPEC["warmup"]) / 1000
        if predicted > SPEC["high_resolution_seconds_per_config"]:
            return {"status": "runtime_budget", "trial_ms": qualification, "projected_one_repeat_s": predicted,
                    "allocated_mib": mib(torch.cuda.max_memory_allocated()), "reserved_mib": mib(torch.cuda.max_memory_reserved()),
                    "error": "Exact input exceeded the predeclared high-resolution per-config runtime cap"}, []
    repeats = SPEC["high_resolution_repeats"] if high else SPEC["repeats"]
    total_rows = []
    torch.cuda.reset_peak_memory_stats()
    for rep in range(repeats):
        for i in range(SPEC["warmup"]):
            measure(i, False)
        torch.cuda.synchronize()
        started = time.time()
        for i in range(SPEC["iterations"]):
            duration, gpu, nms_ms = measure(i, True)
            total_rows.append({**details, "repeat": rep + 1, "iteration": i + 1, "latency_ms": duration,
                               "gpu_forward_inclusive_ms": gpu, "internal_proposal_nms_ms": nms_ms,
                               "sample_unix": time.time(), "repeat_start_unix": started})
    return {"status": "ok", "trial_ms": qualification, "warmup_per_repeat": SPEC["warmup"], "repeats": repeats,
            "measurements_per_repeat": SPEC["iterations"], "allocated_mib": mib(torch.cuda.max_memory_allocated()),
            "reserved_mib": mib(torch.cuda.max_memory_reserved()), "process_rss_mib": rss_mib()}, total_rows


def measured_complexity(model, details, inputs):
    name, mode = details["model"], details["mode"]
    canvas = details["height"], details["width"]
    provider = input_factory(name, mode, canvas, 1, inputs, model)
    x, depth = to_device(*provider(0)[:2])
    amp = details["precision"]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True, with_flops=True) as prof:
        with precision(amp):
            result = raw_forward(model, mode, x, depth)
        if "pose" not in mode:
            raw_species(model, result)
        torch.cuda.synchronize()
    total_flops = 0
    kernels = set()
    for event in prof.events():
        total_flops += int(event.flops or 0)
        if event.name in ("aten::_scaled_dot_product_flash_attention", "aten::_scaled_dot_product_efficient_attention",
                          "aten::_scaled_dot_product_cudnn_attention"):
            kernels.add(event.name)
            shapes = event.input_shapes
            if len(shapes) >= 2 and len(shapes[0]) == 4 and len(shapes[1]) == 4:
                batch, heads, queries, width = shapes[0]
                keys = shapes[1][-2]
                total_flops += 4 * batch * heads * queries * keys * width
    return {"gflops_covered": total_flops / 1e9, "gmacs_covered": total_flops / 2e9, "sdpa_kernels": sorted(kernels),
            "definition": "Profiler-counted convolution and matmul FLOPs plus fused attention QK and AV products. Scalar operations and unsupported profiler operators are excluded."}


def summarize():
    chunks = []
    raw_fields = None
    with (BENCH / "fps_raw.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for path in sorted(RECORDS.glob("*.json")):
            item = read(path)
            file = path.with_suffix(".csv")
            if item["status"] == "ok":
                with file.open(newline="", encoding="utf-8") as source:
                    raw = list(csv.DictReader(source))
                m = np.array([float(row["latency_ms"]) for row in raw])
                if writer is None:
                    raw_fields = list(raw[0])
                    writer = csv.DictWriter(stream, raw_fields)
                    writer.writeheader()
                writer.writerows(raw)
                rep_fps = []
                for rep in range(1, item["repeats"]+1):
                    a = m[[int(row["repeat"]) == rep for row in raw]]
                    rep_fps.append(1000*item["batch"]/a.mean())
                item.update({"samples": len(m), "fps": 1000*item["batch"]/m.mean(), "mean_ms": m.mean(),
                             "p50_ms": np.percentile(m, 50), "p95_ms": np.percentile(m, 95), "p99_ms": np.percentile(m, 99),
                             "std_ms": m.std(), "median_repeat_fps": np.median(rep_fps), "min_repeat_fps": min(rep_fps),
                             "mean_internal_proposal_nms_ms": np.mean([float(r["internal_proposal_nms_ms"]) for r in raw])})
            item["trial_ms"] = ";".join(str(x) for x in item.get("trial_ms", []))
            item["sdpa_kernels"] = ";".join(item.get("sdpa_kernels", []))
            chunks.append(item)
    if chunks:
        fields = list(dict.fromkeys(k for a in chunks for k in a))
        normalized = [{k: a.get(k) for k in fields} for a in chunks]
        csv_write(BENCH / "fps_summary.csv", normalized, fields)
        csv_write(BENCH / "resolution_benchmark.csv", [a for a in normalized if a["batch"] == 1 and a["precision"] == "bf16"
                  and a["mode"] in ("gpu_detection", "image_detection")], fields)
        csv_write(BENCH / "batch_size_benchmark.csv", [a for a in normalized if a["height"] == 224 and a["width"] == 224
                  and a["precision"] == "bf16" and a["mode"].startswith("gpu_")], fields)
        latency_keys = ("model", "mode", "height", "width", "batch", "precision", "samples", "mean_ms", "std_ms", "p50_ms", "p95_ms", "p99_ms")
        csv_write(BENCH / "latency_distribution.csv", [{k: row.get(k) for k in latency_keys} for row in normalized if row["status"] == "ok"], latency_keys)


@torch.inference_mode()
def run(names, axis="all"):
    cuda_init()
    RECORDS.mkdir(parents=True, exist_ok=True)
    environment()
    inputs = image_choices()
    for name in names:
        model = load_model(name)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        encoder = sum(p.numel() for p in model.backbone.parameters())
        for mode, canvas, amp, batch in plans(name):
            if axis == "batch" and not (batch > 1 or (canvas == (224,224) and amp == "bf16" and mode.startswith("gpu"))):
                continue
            if axis == "main" and batch != 1:
                continue
            height, width = canvas
            path = RECORDS / (config_id(name, mode, canvas, amp, batch) + ".json")
            if path.exists():
                continue
            pause_point("image benchmark", path.stem)
            detail = {"model": name, "mode": mode, "height": height, "width": width, "precision": amp, "batch": batch,
                      "params": total, "encoder_params": encoder, "trainable_params": trainable, "start_unix": time.time()}
            if name in ("A", "B", "C", "D", "E", "SingleConv"):
                detail["spatial_tokens"] = (height//2) * (width//2)
            print(f"Running {path.stem}", flush=True)
            try:
                result, rows = benchmark_config(model, detail, inputs)
                if result["status"] == "ok" and batch == 1 and amp == "bf16" and mode.startswith("gpu_"):
                    try:
                        result.update(measured_complexity(model, detail, inputs))
                    except RuntimeError as issue:
                        result["complexity_profile_error"] = str(issue)
            except (AssertionError, ValueError, RuntimeError) as issue:
                status = "oom" if isinstance(issue, torch.OutOfMemoryError) else "incompatible"
                result, rows = {"status": status, "error": str(issue)}, []
            result.update(detail)
            result.update({"end_unix": time.time(), "checkpoint_sha256": digest(checkpoint_path(name))})
            if rows:
                csv_write(path.with_suffix(".csv"), rows)
            write(path, result)
            print(f"{path.stem}: {result['status']}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        summarize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=[*MODEL_IDS, "CvT-depth-input", "CvT-depth-attn"])
    parser.add_argument("--axis", choices=("all", "main", "batch"), default="all")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    else:
        run(args.models, args.axis)


if __name__ == "__main__":
    main()
