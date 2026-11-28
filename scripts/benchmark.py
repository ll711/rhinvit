"""Computational benchmark (batch size 1, on-board style).

FLOPs are counted with torch.utils.flop_counter.FlopCounterMode, which counts
matmul / conv / attention ops as 2 x multiply-accumulates. MACs := FLOPs / 2 for
those ops. Element-wise ops (GELU, LayerNorm, softmax, adds) are NOT counted.

Latency: GPU warm-up, torch.cuda.synchronize() around every timed region,
N repeats -> mean / median / P95, FPS = 1000 / mean. Peak GPU memory via
torch.cuda.max_memory_allocated. Images come from the VALIDATION split (timing
only). Three pipelines are reported separately:
  (1) Model A  : no depth at all
  (2) Model D  : pre-computed depth cache (offline; NOT a real-time number)
  (3) Model D  : live Depth Anything V2 Small on each frame (the real on-board path)
Object detection is NOT included (GT boxes are used in V1)."""
import _bootstrap  # noqa: F401
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from src.data import transforms as T
from src.engine import make_dataset
from src.metrics.decode import crop_to_image, decode_heatmaps, heatmap_to_input
from src.models.depth_estimator import FrozenDepthEstimator
from src.models.rhinovit import build_model
from src.utils.config import load_config

ROOT = _bootstrap.ROOT


def timeit(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {"mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)),
            "std_ms": float(ts.std()), "fps": float(1000 / ts.mean()), "n": int(iters)}


def count_flops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    f = fc.get_total_flops()
    return {"GFLOPs": f / 1e9, "GMACs": f / 2e9}


def params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.warmup, args.iters = 3, 10
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
           "batch_size": 1, "warmup": args.warmup, "iters": args.iters, "notes": __doc__}
    cfgA = load_config(ROOT / "configs/baseline.yaml"); cfgD = load_config(ROOT / "configs/rhinovit.yaml")
    for c in (cfgA, cfgD):
        c["data"]["root"] = str(ROOT / c["data"]["root"]); c["data"]["depth_cache"] = str(ROOT / c["data"]["depth_cache"])
    mA = build_model(cfgA["model"], pretrained=False).to(dev).eval()
    mD = build_model(cfgD["model"], pretrained=False).to(dev).eval()
    with torch.no_grad():
        mD.backbone.pe.alpha.fill_(0.1)
    dc = mD.backbone.data_config
    ds = make_dataset(cfgD, "val", False, dc["mean"], dc["std"], True)
    inst = ds.instances[0]
    img_full = ds.get_image(inst["image_id"]); depth_cached = ds.get_depth(inst["image_id"])
    res["example_image_hw"] = list(img_full.shape[:2])
    mean = np.array(dc["mean"], np.float32).reshape(3, 1, 1); std = np.array(dc["std"], np.float32).reshape(3, 1, 1)

    # ---- parameters
    pe = mD.backbone.pe
    res["params"] = {
        "A_total": params(mA), "D_total": params(mD),
        "vit_backbone": params(mD.backbone.vit), "depth_encoder": params(pe.depth_encoder), "alpha": 1,
        "keypoint_head": params(mD.head),
        "A_trainable": sum(p.numel() for p in mA.parameters() if p.requires_grad),
        "D_trainable": sum(p.numel() for p in mD.parameters() if p.requires_grad),
    }
    est = FrozenDepthEstimator(device=dev, dtype=torch.float16)
    res["params"]["depth_estimator_frozen"] = params(est.model)

    # ---- stage functions
    S = 224
    def preprocess():
        c, size = T.bbox_center_size(inst["bbox"], 1.0, 1.25)
        M = T.get_affine_matrix(c, size, (S, S))
        crop = T.warp_rgb(img_full, M, (S, S))
        x = (crop.astype(np.float32).transpose(2, 0, 1) / 255.0 - mean) / std
        return torch.from_numpy(x)[None].to(dev, non_blocking=False), M

    def depth_crop(raw, M):
        d, v = T.warp_depth(raw, M, (S, S))
        return torch.from_numpy(T.normalize_depth(d, v)[None, None]).to(dev)

    x, M = preprocess()
    dmap = depth_crop(depth_cached.astype(np.float32), M)

    def run_backbone(m, d=None):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return m.backbone(x, d)

    zD = run_backbone(mD, dmap)
    fmap = zD[:, 1:].transpose(1, 2).reshape(1, 384, 14, 14)

    def post(h):
        c, mv = decode_heatmaps(h.float().cpu().numpy())
        return crop_to_image(heatmap_to_input(c[0], S, 56), M)

    def depth_est():
        return est.predict([img_full])[0]

    with torch.no_grad():
        hm = mD.head(fmap.float())

    def head_bf16():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return mD.head(fmap)

    stages = {
        "1_rgb_preprocess_cpu": lambda: preprocess(),
        "2_depth_estimation_DA2S_fp16": depth_est,
        "2b_depth_crop_normalise_cpu": lambda: depth_crop(depth_cached.astype(np.float32), M),
        "2c_depth_cache_load_fp16_npy": lambda: np.load(ds.depth_dir / "val" / f"{inst['image_id']}.npy"),
        "3_depth_patch_encoding": lambda: pe.depth_encoder(dmap),
        "4_vit_forward_A_bf16": lambda: run_backbone(mA),
        "4_vit_forward_D_bf16_incl_HDPE": lambda: run_backbone(mD, dmap),
        "5_keypoint_decoder_bf16": head_bf16,
        "6_postprocess_decode_cpu": lambda: post(hm),
    }
    res["stage_latency"] = {}
    for k, f in stages.items():
        with torch.no_grad():
            res["stage_latency"][k] = timeit(f, args.warmup if "depth_estimation" not in k else max(5, args.warmup // 3),
                                             args.iters if "depth_estimation" not in k else max(10, args.iters // 2))
        print(k, round(res["stage_latency"][k]["mean_ms"], 3), flush=True)

    def e2e_A():
        xx, MM = preprocess()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = mA(xx)
        return post(h)

    def e2e_D_cached():
        xx, MM = preprocess()
        d = depth_crop(np.load(ds.depth_dir / "val" / f"{inst['image_id']}.npy").astype(np.float32), MM)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = mD(xx, d)
        return post(h)

    def e2e_D_live():
        xx, MM = preprocess()
        raw = est.predict([img_full])[0]
        d = depth_crop(raw, MM)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = mD(xx, d)
        return post(h)

    res["end_to_end"] = {}
    for k, f in {"A_no_depth": e2e_A, "D_precomputed_depth_cache": e2e_D_cached, "D_live_depth_estimation": e2e_D_live}.items():
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        r = timeit(f, args.warmup, args.iters if "live" not in k else max(10, args.iters // 2))
        r["peak_gpu_mem_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20
        res["end_to_end"][k] = r
        print(k, round(r["mean_ms"], 2), "ms", round(r["peak_gpu_mem_MB"], 1), "MB", flush=True)
    # model-only (GPU) latency, fp32 and bf16
    res["model_only"] = {}
    for name, m, d in (("A", mA, None), ("D", mD, dmap)):
        for prec in ("fp32", "bf16"):
            def f(m=m, d=d, prec=prec):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=prec == "bf16"):
                    return m(x, d)
            torch.cuda.reset_peak_memory_stats()
            r = timeit(f, args.warmup, args.iters)
            r["peak_gpu_mem_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20
            res["model_only"][f"{name}_{prec}"] = r
    # ---- FLOPs / MACs (fp32 graph)
    # FlopCounterMode's module tracker needs autograd enabled (forward only, no backward)
    with torch.enable_grad():
        res["flops"] = {
            "A_pose_model": count_flops(lambda: mA(x)),
            "D_pose_model": count_flops(lambda: mD(x, dmap)),
            "D_depth_encoder_only": count_flops(lambda: pe.depth_encoder(dmap)),
            "D_keypoint_head_only": count_flops(lambda: mD.head(fmap.float())),
        }
        inputs = est.processor(images=[img_full], return_tensors="pt")
        pv = inputs["pixel_values"].to(dev, torch.float16)
        res["depth_estimator_input_hw"] = list(pv.shape[-2:])
        res["flops"]["depth_estimator_DA2S"] = count_flops(lambda: est.model(pixel_values=pv))
    # ---- storage
    ck = sorted((ROOT / "checkpoints").glob("*/seed*/best.pth"))
    res["storage"] = {"checkpoint_MB_each": (ck[0].stat().st_size / 2 ** 20) if ck else None,
                      "checkpoints_total_MB": sum(c.stat().st_size for c in ck) / 2 ** 20,
                      "depth_cache_MB": sum(p.stat().st_size for p in (ROOT / "depth_cache/da2_small").rglob("*.npy")) / 2 ** 20}
    out = ROOT / "outputs/benchmark"; out.mkdir(parents=True, exist_ok=True)
    with open(out / ("benchmark_quick.json" if args.quick else "benchmark.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: res[k] for k in ["params", "flops", "end_to_end"]}, indent=1))


if __name__ == "__main__":
    main()
