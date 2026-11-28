"""Computational benchmark of the cross-view recognition pipeline (RTX 5080 Laptop measurements only).
FLOPs via torch.utils.flop_counter (matmul/conv/attention, 1 MAC = 2 FLOPs; element-wise ops excluded)."""
import json, resource, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/crossview"))

import cv2
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from evaluate import FROZEN, load_model
from src.crossview.rounds import SHARED
from prepare import Depth, Owl


def timeit(fn, warm=20, it=100):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(it):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(1000 * (time.perf_counter() - t))
    ts = np.array(ts)
    return {"mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "fps": float(1000 / ts.mean())}


def main():
    assert FROZEN.exists()
    exps = json.load(open(FROZEN))["representatives"]           # one locked run per model letter
    frame = cv2.cvtColor(cv2.imread(str(next((ROOT / "datasets/wildbox/rhin2").rglob("frame_*.jpg")))), cv2.COLOR_BGR2RGB)
    R = {"gpu": torch.cuda.get_device_name(0), "note": "RTX 5080 Laptop measurements; not RTX 3500 Ada / onboard results"}
    jpg = next((ROOT / "datasets/wildbox/rhin2").rglob("frame_*.jpg"))
    R["jpeg_1080p_decode"] = timeit(lambda: cv2.imread(str(jpg)), 3, 30)
    for letter, e in exps.items():
        model, cfg = load_model(e)
        x = torch.randn(1, 3, 224, 224, device="cuda")
        d = (torch.rand(1, 1, 224, 224, device="cuda"), torch.ones(1, 1, 224, 224, dtype=torch.bool, device="cuda")) if cfg["depth"] else ()
        with torch.enable_grad(), FlopCounterMode(display=False) as fc:
            model(x, *d, with_pose=True)
        r = {"params_total": sum(p.numel() for p in model.parameters()), "GFLOPs_species+pose": fc.get_total_flops() / 1e9,
             "GMACs_species+pose": fc.get_total_flops() / 2e9}
        for prec in ("fp32", "bf16"):
            def f(prec=prec):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=prec == "bf16"):
                    model(x, *d)
            torch.cuda.reset_peak_memory_stats(); r[f"classifier_bs1_{prec}"] = timeit(f); r[f"classifier_bs1_{prec}"]["peak_vram_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20
        xb = torch.randn(16, 3, 224, 224, device="cuda")
        db = (torch.rand(16, 1, 224, 224, device="cuda"), torch.ones(16, 1, 224, 224, dtype=torch.bool, device="cuda")) if cfg["depth"] else ()
        def fb():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model(xb, *db)
        r["classifier_bs16_bf16"] = timeit(fb)
        R[f"model_{letter}"] = r; del model; torch.cuda.empty_cache()
    dep = Depth(); owl = Owl()
    R["depth_anything_v2_small_1080p"] = timeit(lambda: dep(frame), 5, 30)
    R["owlv2_detector_1080p"] = timeit(lambda: owl(frame, 0.2), 5, 30)
    R["cpu_peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out = SHARED / "benchmark.json"; json.dump(R, open(out, "w"), indent=1); print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
