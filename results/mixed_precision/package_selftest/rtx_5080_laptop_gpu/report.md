# RhinoViT hardware comparison: RTX 5080 Laptop vs RTX 5080 Laptop

Generated 2026-11-24T20:57:27 by `run_mixed_precision.py --mode hw` on NVIDIA GeForce RTX 5080 Laptop GPU. Same frozen weights, same inputs, same code and protocols as the RTX 5080 Laptop reference run; nothing retrained, fine-tuned or quantised. QUICK SELF-TEST (reduced protocol) - not a result.

## 1. Hardware and software

| item | RTX 5080 Laptop (reference) | RTX 5080 Laptop |
|---|---|---|
| gpu | NVIDIA GeForce RTX 5080 Laptop GPU | NVIDIA GeForce RTX 5080 Laptop GPU |
| gpu_capability | 12.0 | 12.0 |
| gpu_total_memory_MB | 16275.4375 | 16275.4375 |
| gpu_sm_count | 60 | 60 |
| torch | 2.11.0+cu128 | 2.11.0+cu128 |
| cuda_runtime | 12.8 | 12.8 |
| cudnn | 91900 | 91900 |
| python | 3.12.3 | 3.12.3 |
| cpu_count | 32 | 32 |
| power_backend | nvidia-smi | nvidia-smi |
| driver_version | 617.42 | 617.42 |
| enforced.power.limit | 115.00 W | 115.00 W |
| power.max_limit | 175.00 W | 175.00 W |
| clocks.max.sm | 3090 MHz | 3090 MHz |
| transformers | 4.57.6 | 4.57.6 |

Package integrity: `{"package": true, "n_files": 1907, "pass": true}`; deployment self-test: **PASS**.

## 2. Numerical parity (same weights, same crops, same precision on both GPUs)

Pre-registered gate: `{"fp32": {"max_abs_prob_diff": 0.001, "min_top1_agreement_fine": 0.999, "min_unknown_agreement": 0.999}, "reduced_precision": {"max_mean_abs_prob_diff": 0.001, "min_top1_agreement_fine": 0.995, "min_unknown_agreement": 0.995}}`. Overall: **PASS**

| model | split | precision | top-1 agreement | flips | max abs dp | mean abs dp | Unknown agreement | keypoint diff px (mean) | delta rhino recall | delta coarse bal.acc | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r2_E_s123 | close_val | fp32 | 1.00000 | 0 | 0.00e+00 | 0.00e+00 | 1.00000 | 0.000 | 0.0000 | 0.0000 | PASS |
| r2_E_s123 | close_val | amp_fp16 | 1.00000 | 0 | 0.00e+00 | 0.00e+00 | 1.00000 | 0.001 | 0.0000 | 0.0000 | PASS |
| r2_E_s123 | close_val | amp_bf16 | 1.00000 | 0 | 1.39e-02 | 2.10e-04 | 0.99738 | 0.162 | 0.0000 | 0.0000 | PASS |
| r2_E_s123 | close_val | fp16_deploy | 1.00000 | 0 | 0.00e+00 | 0.00e+00 | 1.00000 | 0.000 | 0.0000 | 0.0000 | PASS |
| r2_D_s123 | close_val | fp32 | 1.00000 | 0 | 0.00e+00 | 0.00e+00 | 1.00000 | 0.000 | 0.0000 | 0.0000 | PASS |
| r2_D_s123 | close_val | amp_fp16 | 1.00000 | 0 | 0.00e+00 | 0.00e+00 | 1.00000 | 0.000 | 0.0000 | 0.0000 | PASS |
| r2_D_s123 | close_val | amp_bf16 | 1.00000 | 0 | 3.52e-02 | 1.50e-04 | 0.99935 | 0.154 | 0.0000 | 0.0000 | PASS |
| r2_D_s123 | close_val | fp16_deploy | 1.00000 | 0 | 0.00e+00 | 0.00e+00 | 1.00000 | 0.000 | 0.0000 | 0.0000 | PASS |
| deploy_P0_E_fp32_s123 | close_val | fp32 | 1.00000 | 0 | 0.00e+00 | 0.00e+00 | 1.00000 | 0.000 | 0.0000 | 0.0000 | PASS |
| deploy_P0_E_fp32_s123 | close_val | amp_fp16 | 1.00000 | 0 | 0.00e+00 | 0.00e+00 | 1.00000 | 0.001 | 0.0000 | 0.0000 | PASS |
| deploy_P0_E_fp32_s123 | close_val | amp_bf16 | 0.99935 | 1 | 1.63e-02 | 1.95e-04 | 0.99804 | 0.173 | 0.0000 | 0.0000 | PASS |
| deploy_P0_E_fp32_s123 | close_val | fp16_deploy | 1.00000 | 0 | 0.00e+00 | 0.00e+00 | 1.00000 | 0.000 | 0.0000 | 0.0000 | PASS |

## 3. RhinoViT inference benchmark (forward only, median latency, same protocol)

Model E

| precision | batch | RTX 5080 Laptop ms | RTX 5080 Laptop ms | ratio | RTX 5080 Laptop img/s | RTX 5080 Laptop img/s | RTX 5080 Laptop peak MB | RTX 5080 Laptop peak MB | RTX 5080 Laptop W |
|---|---|---|---|---|---|---|---|---|---|
| fp32 | 1 | 3.20 | 3.16 | 0.99x | 312 | 316 | 201 | 201 | 108.7 |
| fp32 | 64 | 70.33 | 69.48 | 0.99x | 910 | 921 | 437 | 437 | 111.5 |
| amp_fp16 | 1 | 3.88 | 4.00 | 1.03x | 258 | 250 | 201 | 201 | 78.8 |
| amp_fp16 | 64 | 21.96 | 22.09 | 1.01x | 2914 | 2897 | 471 | 471 | 106.1 |
| amp_bf16 | 1 | 3.81 | 3.50 | 0.92x | 263 | 286 | 201 | 201 | 69.3 |
| amp_bf16 | 64 | 21.66 | 21.84 | 1.01x | 2954 | 2931 | 471 | 471 | 102.8 |
| fp16_deploy | 1 | 2.59 | 2.42 | 0.93x | 386 | 413 | 200 | 200 | 79.7 |
| fp16_deploy | 64 | 19.02 | 19.62 | 1.03x | 3364 | 3262 | 358 | 358 | 107.6 |
| fp32_tf32 | 1 | 2.44 | 2.25 | 0.92x | 409 | 444 | 202 | 202 | 89.7 |
| fp32_tf32 | 64 | 39.25 | 38.81 | 0.99x | 1631 | 1649 | 480 | 480 | 112.3 |

Model D

| precision | batch | RTX 5080 Laptop ms | RTX 5080 Laptop ms | ratio | RTX 5080 Laptop img/s | RTX 5080 Laptop img/s | RTX 5080 Laptop peak MB | RTX 5080 Laptop peak MB | RTX 5080 Laptop W |
|---|---|---|---|---|---|---|---|---|---|
| fp32 | 1 | 3.22 | 3.18 | 0.99x | 311 | 314 | 200 | 200 | 107.9 |
| fp32 | 64 | 70.44 | 68.92 | 0.98x | 909 | 929 | 436 | 436 | 114.5 |
| amp_fp16 | 1 | 3.93 | 3.64 | 0.93x | 254 | 275 | 200 | 200 | 80.2 |
| amp_fp16 | 64 | 22.05 | 21.47 | 0.97x | 2902 | 2980 | 469 | 469 | 106.4 |
| amp_bf16 | 1 | 3.89 | 3.45 | 0.89x | 257 | 290 | 200 | 200 | 74.0 |
| amp_bf16 | 64 | 21.91 | 21.53 | 0.98x | 2922 | 2972 | 469 | 469 | 107.6 |
| fp16_deploy | 1 | 2.95 | 2.45 | 0.83x | 339 | 408 | 199 | 199 | 82.7 |
| fp16_deploy | 64 | 19.17 | 19.81 | 1.03x | 3338 | 3231 | 357 | 357 | 107.0 |
| fp32_tf32 | 1 | 2.46 | 2.28 | 0.93x | 407 | 438 | 201 | 201 | 95.7 |
| fp32_tf32 | 64 | 39.54 | 39.22 | 0.99x | 1619 | 1632 | 479 | 479 | 114.3 |

## 4. End-to-end pipeline speed (median per 1080p frame)

| config | RTX 5080 Laptop FPS | RTX 5080 Laptop FPS | ratio | OWL CPU pre ms (RTX 5080 Laptop / RTX 5080 Laptop) | OWL GPU ms | depth ms | RhinoViT ms | OWL share (RTX 5080 Laptop) | peak alloc MB (RTX 5080 Laptop / RTX 5080 Laptop) | peak reserved MB | J/frame (RTX 5080 Laptop) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C0_all_fp32 | 2.30 | 2.31 | 1.01x | 146 / 146 | 137 / 135 | 116 / 116 | 8.0 / 8.3 | 65% | 4581 / 4579 | 6460 / 6470 | 36.1 |
| C1_rhinovit_amp_fp16 | 2.27 | 2.36 | 1.04x | 149 / 145 | 137 / 137 | 115 / 108 | 9.3 / 8.7 | 67% | 4582 / 4580 | 6474 / 6460 | 34.6 |
| C2_detector_amp_fp16 | 2.49 | 2.55 | 1.02x | 148 / 145 | 103 / 103 | 112 / 110 | 8.1 / 7.7 | 64% | 4584 / 4580 | 5574 / 6146 | 30.5 |
| C3_depth_amp_fp16 | 2.80 | 2.84 | 1.01x | 149 / 145 | 138 / 139 | 31 / 31 | 8.5 / 8.2 | 81% | 2650 / 2646 | 3324 / 3310 | 25.7 |
| C4_full_mixed_fp16 | 3.11 | 3.18 | 1.02x | 147 / 148 | 104 / 102 | 31 / 30 | 9.1 / 9.1 | 79% | 2350 / 2345 | 3016 / 3002 | 18.8 |
| C5_round2_reference | 3.15 | 3.20 | 1.02x | 148 / 146 | 103 / 102 | 28 / 29 | 8.9 / 9.1 | 80% | 2323 / 2320 | 2938 / 2358 | 19.2 |
| C6_fp16_deployment | 3.07 | 3.21 | 1.05x | 155 / 146 | 104 / 101 | 29 / 27 | 8.3 / 7.8 | 80% | 2285 / 2274 | 2346 / 2342 | 18.2 |

## 5. End-to-end pipeline accuracy (192 frames, 700 GT boxes)

| config | class-agnostic mAP50 (RTX 5080 Laptop / RTX 5080 Laptop) | mAP50-95 | Rhino AP50 | Rhino AP50-95 | mean species AP50 |
|---|---|---|---|---|---|
| C0_all_fp32 | - / 0.9331 | - / 0.7108 | - / 0.9855 | - / 0.8352 | - / 0.9492 |
| C1_rhinovit_amp_fp16 | - / 0.9331 | - / 0.7108 | - / 0.9853 | - / 0.8351 | - / 0.9491 |
| C2_detector_amp_fp16 | - / 0.9338 | - / 0.7117 | - / 0.9863 | - / 0.8356 | - / 0.9506 |
| C3_depth_amp_fp16 | - / 0.9331 | - / 0.7108 | - / 0.9857 | - / 0.8353 | - / 0.9493 |
| C4_full_mixed_fp16 | - / 0.9338 | - / 0.7117 | - / 0.9862 | - / 0.8355 | - / 0.9506 |
| C5_round2_reference | - / 0.9338 | - / 0.7117 | - / 0.9863 | - / 0.8354 | - / 0.9504 |
| C6_fp16_deployment | - / 0.9338 | - / 0.7117 | - / 0.9862 | - / 0.8354 | - / 0.9505 |

## 6. Deployment demo video (profile `deploy`)

12 frames of `rhin2/DJI_20250218175311_0031_D/seg1`, 61 detections, 3.22 FPS (median, rendering excluded), peak 2320 MB allocated / 2354 MB reserved. Outputs: `{"video": "results/mixed_precision/hw_quicktest/rtx_5080_laptop_gpu/demo_video/annotated.mp4", "json": "results/mixed_precision/hw_quicktest/rtx_5080_laptop_gpu/demo_video/predictions.json", "csv": "results/mixed_precision/hw_quicktest/rtx_5080_laptop_gpu/demo_video/predictions.csv"}`.

## 7. Reading the comparison

- Latencies are medians of interleaved rounds; laptop GPUs change clocks with temperature and power limits, and Windows + Docker adds tail outliers.
- CPU-side stages (OWLv2 preprocessing, crop preparation, JPEG decode) depend on the laptop CPU, not on the GPU.
- Power is read with nvidia-smi polling (approximate); batch <= 8 energy values are not reliable.
- Different GPU architectures do not give bit-identical floating-point results; the parity gate above was fixed before any result of this GPU existed.
