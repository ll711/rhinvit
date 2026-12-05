# FPS and latency benchmark

The platform used NVIDIA GeForce RTX 5080 Laptop GPU, AMD Ryzen 9 9955HX3D 16-Core Processor and the existing `rhino-vit:cu128 (existing local image)` environment. See [benchmark environment](../benchmarks/benchmark_environment.json) for the actual driver, CUDA, PyTorch, cuDNN, physical memory and library versions. The host sampler uses GPU driver sensor readings and Windows system counters.

## Workload definitions

- The primary detector comparison uses 384 × 224 real WildBox frames, batch size one, with distinct FP32, FP16 and BF16 runs. These are single-factor sweeps. The resolution axis uses BF16 and batch one, including separate image end-to-end sweeps for D, E, V3 and CvT. The batch axis uses 224 × 224 and BF16. All rows in a comparison use the same inputs, precision and batch policy.
- GPU forward timing uses CUDA events and synchronization. The selective proposal NMS inside the V3 forward remains in the actual computation. Its separately timed contribution is subtracted from GPU-forward latency. Final box NMS, disk I/O, CPU preprocessing and data transfer are outside the GPU-forward measurement. The full timing before subtractions and the internal NMS interval are preserved per iteration.
- Image end-to-end FPS includes file read, decode, letterbox, normalisation, upload, forward, box decoding, NMS, species inference, clipping to original coordinates and materialised outputs. Outputs are materialised in host memory. Each image is read and decoded during the timed iteration.
- At standard resolutions the successful configurations use 50 warm-ups followed by 300 timed iterations in each of three independent repetitions. At widths 640 and up the high-resolution sweep uses one repetition. A high-resolution qualification exceeded the budget when the median of three timed probes projected more than 150 seconds for one 50+300 repetition. The exact model, shape and precision were retained in these attempts. A failed or budget-limited probe is recorded as such and contributes no formal FPS.
- FP32 uses TF32 disabled. FP16/BF16 use CUDA autocast with inherited FP32 geometry and species operations. V1 uses its original pose path with a real cached-depth tensor. The depth-assisted CvT rows also receive real cached depth. They are listed separately because these workloads and input modalities differ from the RGB-only comparison.

## Matched RGB detector comparison

| Model | Precision | GPU FPS | GPU P50 ms | GPU P95 ms | Image FPS | Image P95 ms | GPU alloc MiB | Image GPU W | Image J/frame |
|---|---|---|---|---|---|---|---|---|---|
| A | bf16 | 61.34 | 16.13 | 17.88 | 17.01 | 77.64 | 94.2 | 46.8 | 2.749 |
| A | fp16 | 60.56 | 16.32 | 18.04 | 16.99 | 76.20 | 94.2 | 47.2 | 2.776 |
| A | fp32 | 13.04 | 76.57 | 78.37 | 9.01 | 129.90 | 130.3 | 92.0 | 10.221 |
| B | bf16 | 56.43 | 17.58 | 19.68 | 16.83 | 77.57 | 94.4 | 49.3 | 2.931 |
| B | fp16 | 57.79 | 17.18 | 18.80 | 16.90 | 77.38 | 94.4 | 50.9 | 3.015 |
| B | fp32 | 13.04 | 76.63 | 78.07 | 8.94 | 130.79 | 130.7 | 91.5 | 10.234 |
| C | bf16 | 56.63 | 17.48 | 19.46 | 16.88 | 77.32 | 94.5 | 49.1 | 2.909 |
| C | fp16 | 55.90 | 17.72 | 19.39 | 16.81 | 77.15 | 94.5 | 48.6 | 2.891 |
| C | fp32 | 12.97 | 76.96 | 78.41 | 8.97 | 130.92 | 130.7 | 92.4 | 10.302 |
| D | bf16 | 59.67 | 16.67 | 18.03 | 16.79 | 77.31 | 99.5 | 48.3 | 2.875 |
| D | fp16 | 56.81 | 17.38 | 19.18 | 16.75 | 77.73 | 99.5 | 47.7 | 2.845 |
| D | fp32 | 13.03 | 76.67 | 77.83 | 8.95 | 130.06 | 130.5 | 94.3 | 10.533 |
| E | bf16 | 57.23 | 17.32 | 19.03 | 16.71 | 77.91 | 94.5 | 48.5 | 2.902 |
| E | fp16 | 56.01 | 17.67 | 19.48 | 16.86 | 77.17 | 94.5 | 47.6 | 2.822 |
| E | fp32 | 12.99 | 76.90 | 78.16 | 8.97 | 130.13 | 130.7 | 92.5 | 10.321 |
| SingleConv | bf16 | 60.29 | 16.40 | 18.05 | 16.25 | 80.23 | 105.0 | 47.6 | 2.931 |
| SingleConv | fp16 | 59.31 | 16.68 | 18.29 | 16.36 | 80.21 | 105.0 | 46.0 | 2.813 |
| SingleConv | fp32 | 12.78 | 78.18 | 79.61 | 8.61 | 136.24 | 141.1 | 90.1 | 10.463 |
| V3 | bf16 | 76.28 | 12.83 | 15.72 | 17.33 | 76.91 | 134.5 | 30.8 | 1.777 |
| V3 | fp16 | 70.46 | 13.79 | 17.16 | 16.96 | 78.02 | 134.5 | 29.8 | 1.758 |
| V3 | fp32 | 78.27 | 12.24 | 15.57 | 17.62 | 79.05 | 173.9 | 41.5 | 2.356 |
| CvT | bf16 | 51.57 | 18.99 | 23.24 | 16.14 | 80.60 | 127.5 | 32.7 | 2.023 |
| CvT | fp16 | 53.21 | 18.46 | 21.89 | 16.11 | 80.63 | 127.5 | 32.5 | 2.019 |
| CvT | fp32 | 67.64 | 14.26 | 17.77 | 16.90 | 80.17 | 166.6 | 41.5 | 2.458 |

## Cached-depth and pose-only workloads

| Model | Mode | Precision | Batch | Status | FPS | P95 ms |
|---|---|---|---|---|---|---|
| CvT-depth-attn | gpu_detection_cached_depth | bf16 | 1 | ok | 42.63 | 26.65 |
| CvT-depth-input | gpu_detection_cached_depth | bf16 | 1 | ok | 51.77 | 22.68 |
| V1 | gpu_pose_cached_depth | bf16 | 1 | ok | 281.19 | 4.10 |
| V1 | gpu_pose_cached_depth | bf16 | 16 | ok | 2594.50 | 6.55 |
| V1 | gpu_pose_cached_depth | bf16 | 2 | ok | 547.95 | 4.45 |
| V1 | gpu_pose_cached_depth | bf16 | 4 | ok | 1038.38 | 4.70 |
| V1 | gpu_pose_cached_depth | bf16 | 8 | ok | 1923.03 | 4.74 |
| V1 | gpu_pose_cached_depth | fp16 | 1 | ok | 262.12 | 4.41 |
| V1 | gpu_pose_cached_depth | fp32 | 1 | ok | 308.33 | 3.81 |
| V1 | image_pose_cached_depth | bf16 | 1 | ok | 19.28 | 67.71 |

A cached-depth pose input includes the original depth preprocessing where applicable. The cached-depth timing excludes running a depth estimator on the image.

## Unsupported or budget-limited attempts

| Model | Mode | Exact canvas | Precision | Batch | Status | Projected s | Measured issue |
|---|---|---|---|---|---|---|---|
| A | gpu_detection | 1280 × 720 | bf16 | 1 | runtime_budget | 310.3 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| A | gpu_detection | 1920 × 1080 | bf16 | 1 | runtime_budget | 1558.6 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| B | gpu_detection | 1280 × 720 | bf16 | 1 | runtime_budget | 309.9 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| B | gpu_detection | 1920 × 1080 | bf16 | 1 | runtime_budget | 1556.7 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| C | gpu_detection | 1280 × 720 | bf16 | 1 | runtime_budget | 311.5 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| C | gpu_detection | 1920 × 1080 | bf16 | 1 | runtime_budget | 1569.3 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| CvT | gpu_detection | 1920 × 1080 | bf16 | 1 | incompatible | — | CvT stage-3 grid 8160 != (67, 120) |
| CvT | image_detection | 1920 × 1080 | bf16 | 1 | incompatible | — | CvT stage-3 grid 8160 != (67, 120) |
| D | gpu_detection | 1280 × 720 | bf16 | 1 | runtime_budget | 311.5 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| D | gpu_detection | 1920 × 1080 | bf16 | 1 | runtime_budget | 1551.5 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| D | image_detection | 1280 × 720 | bf16 | 1 | runtime_budget | 326.1 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| D | image_detection | 1920 × 1080 | bf16 | 1 | runtime_budget | 1595.7 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| E | gpu_detection | 1280 × 720 | bf16 | 1 | runtime_budget | 310.6 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| E | gpu_detection | 1920 × 1080 | bf16 | 1 | runtime_budget | 1556.6 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| E | image_detection | 1280 × 720 | bf16 | 1 | runtime_budget | 325.0 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| E | image_detection | 1920 × 1080 | bf16 | 1 | runtime_budget | 1589.7 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| SingleConv | gpu_detection | 1280 × 720 | bf16 | 1 | runtime_budget | 312.7 | Exact input exceeded the predeclared high-resolution per-config runtime cap |
| SingleConv | gpu_detection | 1920 × 1080 | bf16 | 1 | incompatible | — | The original stride-16 task grid requires dimensions divisible by 16 |

![Resolution, accuracy and compute](../figures/resolution_accuracy_efficiency.png)

![Resolution and image FPS](../figures/resolution_image_fps.png)

![Batch scaling](../figures/batch_scaling.png)

[Raw FPS](../benchmarks/fps_raw.csv) · [Summary](../benchmarks/fps_summary.csv) · [Latency distribution](../benchmarks/latency_distribution.csv) · [Resolution](../benchmarks/resolution_benchmark.csv) · [Batch](../benchmarks/batch_size_benchmark.csv)
