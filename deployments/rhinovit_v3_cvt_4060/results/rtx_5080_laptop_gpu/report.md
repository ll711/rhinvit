# RhinoViT V3-CvT-D on NVIDIA GeForce RTX 5080 Laptop GPU

Generated 2026-11-27T23:57:43 by `rhinovit_v3_cvt_4060.py`. Reference: RTX 5080 Laptop results shipped in `reference_5080/`.

- GPU before / after: `{"name": "NVIDIA GeForce RTX 5080 Laptop GPU", "driver_version": "617.42", "temperature.gpu": "47", "power.draw": "19.39 W", "power.limit": "[N/A]", "clocks.sm": "180 MHz", "clocks.mem": "9001 MHz", "pstate": "P4", "memory.used": "689 MiB", "memory.total": "16303 MiB"}` / `{"name": "NVIDIA GeForce RTX 5080 Laptop GPU", "driver_version": "617.42", "temperature.gpu": "50", "power.draw": "26.72 W", "power.limit": "[N/A]", "clocks.sm": "540 MHz", "clocks.mem": "9001 MHz", "pstate": "P4", "memory.used": "851 MiB", "memory.total": "16303 MiB"}`
- torch 2.11.0+cu128, CUDA 12.8

## Self-test (same 16 frames and depth maps as the RTX 5080; every RTX 5080 detection above the threshold must be reproduced)

| model | matched | species agreement | mean / max abs score diff | mean IoU | pass |
|---|---|---|---|---|---|
| Baseline | 1.000 (44) | 1.000 | 0.0005 / 0.0071 | 0.9998 | True |
| A_CvT | 1.000 (64) | 1.000 | 0.0003 / 0.0019 | 0.9998 | True |
| B_CvT_DepthInput | 1.000 (56) | 1.000 | 0.0002 / 0.0012 | 0.9998 | True |
| C_CvT_DepthAttn | 1.000 (55) | 1.000 | 0.0010 / 0.0090 | 0.9998 | True |

Depth Anything V2 on this GPU vs the RTX 5080 depth maps (8-bit levels): `{"mean_abs_diff_levels": 0.0, "max_abs_diff_levels": 0, "fraction_pixels_diff_gt2": 0.0, "pass": true}`
Overall: **PASS**

## Speed and memory (batch 1, FP16 AMP)

batch 1, FP16 AMP. model-only: one 1080p DA-test frame resident on the GPU, 30 warm-up + 200 timed calls (forward + post-processing). end-to-end: 16 DA-test 1080p frames x 3 passes (first 4 excluded): decode -> [Depth Anything V2] -> letterbox -> model -> boxes

| model | model ms (median / p99) | end-to-end ms (median / p99) | FPS | stages (median ms) | peak alloc MB | GFLOPs | RTX 5080: model ms / FPS |
|---|---|---|---|---|---|---|---|
| Baseline | 29.4 / 35.1 | 78.7 / 1077.1 | 12.71 | {"decode": 40.2, "depth": 0.1, "preprocess": 7.0, "model_and_postprocess": 30.7, "total": 78.7} | 270 | 221 | nan / nan |
| A_CvT | 34.7 / 40.4 | 79.2 / 96.3 | 12.62 | {"decode": 37.1, "depth": 0.1, "preprocess": 6.9, "model_and_postprocess": 35.0, "total": 79.2} | 264 | 250 | nan / nan |
| B_CvT_DepthInput | 36.0 / 41.3 | 124.4 / 142.3 | 8.04 | {"decode": 36.9, "depth": 37.6, "preprocess": 13.8, "model_and_postprocess": 36.4, "total": 124.4} | 359 | 251 | nan / nan |
| C_CvT_DepthAttn | 43.2 / 48.1 | 132.5 / 151.2 | 7.55 | {"decode": 36.8, "depth": 37.9, "preprocess": 13.7, "model_and_postprocess": 43.9, "total": 132.5} | 355 | 291 | nan / nan |
