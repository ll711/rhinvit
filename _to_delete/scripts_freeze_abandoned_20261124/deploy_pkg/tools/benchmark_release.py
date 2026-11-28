"""Hardware benchmark of the FROZEN release - identical protocol on every GPU (RTX 5080 Laptop 16 GB reference,
RTX 4060 Laptop 8 GB target). Nothing is trained, tuned or quantised; all models run in eval mode with
requires_grad_(False) under torch.inference_mode().

  * recognizer (each release model or --models): parameters, GFLOPs (torch.utils.flop_counter; matmul/conv/
    attention, 1 MAC = 2 FLOPs), latency bs1 fp32 / bs1 bf16 / bs16 bf16 / bs64 bf16, peak VRAM
  * components on a golden 1080p frame: JPEG decode, Depth Anything V2 Small, OWLv2
  * full pipeline (decode -> OWLv2 -> depth -> crops -> recognizer) on the 60 frozen benchmark frames
    (golden/bench_frames, one continuous WildBox segment), per primary model: per-stage and total latency,
    frames per second, peak allocated / reserved VRAM
Timing: warm-up then repeated runs, torch.cuda.synchronize() around every measurement.
Writes results/benchmark_<gpu>.json.

  python code/tools/benchmark_release.py [--models all|primary] [--repeats 100]
"""
import argparse, json, resource, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from rhinovit_deploy.pipeline import Pipeline
from rhinovit_deploy.recognizer import FrozenRecognizer
from rhinovit_deploy.release import GOLDEN, RESULTS, gpu_info, gpu_tag, models_config
from rhinovit_deploy.thirdparty import DepthEstimator, Detector


def timeit(fn, warm=20, it=100):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(it):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(1000 * (time.perf_counter() - t))
    ts = np.array(ts)
    return {"mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "std_ms": float(ts.std()),
            "per_second": float(1000 / ts.mean())}


def vram():
    return {"peak_allocated_MB": torch.cuda.max_memory_allocated() / 2 ** 20, "peak_reserved_MB": torch.cuda.max_memory_reserved() / 2 ** 20}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="all"); ap.add_argument("--repeats", type=int, default=100); a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    mc = models_config()["models"]
    ids = list(mc) if a.models == "all" else [m for m, c in mc.items() if c["role"] == "primary"] if a.models == "primary" else a.models.split(",")
    R = {"started": time.strftime("%FT%T"), "environment": gpu_info(), "protocol": __doc__, "recognizer": {}, "components": {}, "pipeline": {}}
    frame_file = sorted((GOLDEN / "bench_frames").glob("*.jpg"))[0]
    frame = cv2.cvtColor(cv2.imread(str(frame_file)), cv2.COLOR_BGR2RGB)
    for mid in ids:
        rec = FrozenRecognizer(mid); net = rec.net
        x1 = torch.randn(1, 3, 224, 224, device="cuda")
        d = lambda n: (torch.rand(n, 1, 224, 224, device="cuda"), torch.ones(n, 1, 224, 224, dtype=torch.bool, device="cuda")) if rec.uses_depth else ()
        with torch.enable_grad(), FlopCounterMode(display=False) as fc:     # FLOP counting only (all parameters frozen; no graph is built)
            net(x1, *d(1), with_pose=rec.pose)
        r = {"params": rec.n_params(), "GFLOPs_per_crop": fc.get_total_flops() / 1e9, "uses_depth": rec.uses_depth, "pose_head_evaluated": rec.pose}
        for name, bs, prec in (("bs1_fp32", 1, "fp32"), ("bs1_bf16", 1, "bf16"), ("bs16_bf16", 16, "bf16"), ("bs64_bf16", 64, "bf16")):
            xb = torch.randn(bs, 3, 224, 224, device="cuda"); db = d(bs)

            @torch.inference_mode()
            def f(xb=xb, db=db, prec=prec):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=prec == "bf16"):
                    net(xb, *db, with_pose=rec.pose)
            torch.cuda.reset_peak_memory_stats()
            t = timeit(f, 20, a.repeats); t["crops_per_second"] = t["per_second"] * bs; t.update(vram()); r[name] = t
        R["recognizer"][mid] = r; print(mid, {k: round(v["mean_ms"], 3) for k, v in r.items() if isinstance(v, dict)}, flush=True)
        del rec, net; torch.cuda.empty_cache()
    det, dep = Detector(), DepthEstimator()
    R["components"]["jpeg_decode_1080p"] = timeit(lambda: cv2.imread(str(frame_file)), 3, 30)
    torch.cuda.reset_peak_memory_stats(); R["components"]["depth_anything_v2_small_1080p"] = {**timeit(lambda: dep(frame), 5, 30), **vram()}
    torch.cuda.reset_peak_memory_stats(); R["components"]["owlv2_1080p"] = {**timeit(lambda: det(frame), 5, 30), **vram()}
    files = sorted((GOLDEN / "bench_frames").glob("*.jpg"))
    for mid in [m for m, c in mc.items() if c["role"] == "primary"]:
        pipe = Pipeline(mid, detector=det, depth=dep)
        for f in files[:5]:
            pipe(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); per, n_det = [], 0
        for f in files:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            out = pipe(rgb); torch.cuda.synchronize(); per.append(1000 * (time.perf_counter() - t0)); n_det += len(out)
        per = np.array(per)
        R["pipeline"][mid] = {"frames": len(files), "mean_ms_per_frame": float(per.mean()), "median_ms": float(np.median(per)), "p95_ms": float(np.percentile(per, 95)),
                              "fps": float(1000 / per.mean()), "detections_per_frame": n_det / len(files), **vram()}
        print("pipeline", mid, round(R["pipeline"][mid]["fps"], 2), "FPS", flush=True)
        del pipe; torch.cuda.empty_cache()
    R["cpu_peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    R["finished"] = time.strftime("%FT%T")
    RESULTS.mkdir(exist_ok=True); out = RESULTS / f"benchmark_{gpu_tag()}.json"
    json.dump(R, open(out, "w", encoding="utf-8"), indent=1); print("saved", out)


if __name__ == "__main__":
    main()
