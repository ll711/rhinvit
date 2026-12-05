# Computational efficiency report

## Matched operating point

All detector rows below use 384 × 224 RGB, BF16 and batch size one. GMACs and GFLOPs are covered arithmetic estimates from profiler-observed convolution and matrix operations with fused SDPA products counted from the executed tensor dimensions. They quantify computation and are separate from measured FPS. Sensor-based energy uses measured image FPS and board power over its measurement windows. RAM refers to the container process resident memory in the image benchmark. Windows system memory is available in telemetry.

| Model | Parameters | Encoder | Trainable | GMACs | GFLOPs | GPU mean ms | Image mean ms | Allocated MiB | Reserved MiB | RSS MiB | Image J/frame |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 10268468 | 135360 | 10268468 | 128.86 | 257.71 | 16.30 | 58.79 | 94.2 | 132.0 | 2995.0 | 2.749 |
| B | 10288861 | 155753 | 10288861 | 128.87 | 257.74 | 17.72 | 59.40 | 94.4 | 132.0 | 2996.0 | 2.931 |
| C | 10296094 | 162986 | 10296094 | 128.97 | 257.94 | 17.66 | 59.26 | 94.5 | 132.0 | 3000.0 | 2.909 |
| D | 10296094 | 162986 | 10296094 | 129.03 | 258.05 | 16.76 | 59.56 | 99.5 | 132.0 | 2397.0 | 2.875 |
| E | 10296094 | 162986 | 10296094 | 128.97 | 257.94 | 17.47 | 59.85 | 94.5 | 132.0 | 2989.0 | 2.902 |
| SingleConv | 10285556 | 152448 | 10285556 | 129.10 | 258.21 | 16.59 | 61.55 | 105.0 | 144.0 | 3001.1 | 2.931 |
| V3 | 29171939 | 21665664 | 29171939 | 16.50 | 32.99 | 13.11 | 57.70 | 134.5 | 156.0 | 3037.1 | 1.777 |
| CvT | 27117987 | 19611712 | 27117987 | 16.98 | 33.97 | 19.39 | 61.94 | 127.5 | 156.0 | 3033.3 | 2.023 |

## Absolute latency and relative throughput changes

| Model | Reference | Path | Latency delta (ms) | FPS change |
|---|---|---|---|---|
| B | A | gpu_detection | 1.416 | -7.99% |
| B | A | image_detection | 0.613 | -1.03% |
| C | A | gpu_detection | 1.355 | -7.67% |
| C | A | image_detection | 0.463 | -0.78% |
| D | A | gpu_detection | 0.454 | -2.71% |
| D | A | image_detection | 0.772 | -1.30% |
| E | A | gpu_detection | 1.171 | -6.70% |
| E | A | image_detection | 1.063 | -1.78% |
| D | E | gpu_detection | -0.717 | 4.28% |
| D | E | image_detection | -0.290 | 0.49% |
| D | V3 | gpu_detection | 3.648 | -21.77% |
| D | V3 | image_detection | 1.860 | -3.12% |
| D | CvT | gpu_detection | -2.635 | 15.73% |
| D | CvT | image_detection | -2.380 | 4.00% |

The full model adds five rows to the joint sequence. D and E both retain global attention over the full spatial lattice. The additional interaction count from those five rows is small relative to the spatial attention count at long input sequences. Dynamic explicit fusion uses five structured predictions at each site. A measured difference between D and E includes dispatch and GPU timing variation.

## Stage timing on the real complete pipeline


### Model D

| Module | Frames with calls | CUDA mean ms | CUDA P95 ms | Host dispatch mean ms |
|---|---|---|---|---|
| Transformer Encoder | 900 | 9.797 | 10.764 | 1.338 |
| Detection Head | 900 | 7.620 | 8.536 | 14.216 |
| Image Preprocessing / Transfer | 900 | 1.455 | 1.660 | 1.431 |
| Five Semantic Feature Extractors | 900 | 1.112 | 1.504 | 1.098 |
| Predicted Box Crop / Transfer | 705 | 0.877 | 1.320 | 0.866 |
| Dynamic Semantic Fusion | 900 | 0.726 | 0.978 | 0.720 |
| Species Head | 900 | 0.704 | 0.871 | 0.699 |
| Pose Post-processing | 705 | 0.638 | 0.971 | 2.759 |
| RGB–CNN Gate | 900 | 0.618 | 0.870 | 0.585 |
| Post-processing | 900 | 0.515 | 0.737 | 0.515 |
| Semantic Output Transfer | 900 | 0.264 | 0.356 | 0.266 |
| CNN | 900 | 0.228 | 0.331 | 0.245 |
| Pose Head | 705 | 0.203 | 0.247 | 0.370 |
| RGB Projection | 900 | 0.199 | 0.297 | 0.197 |
| Box Decode | 900 | 0.162 | 0.237 | 0.218 |

### Model E

| Module | Frames with calls | CUDA mean ms | CUDA P95 ms | Host dispatch mean ms |
|---|---|---|---|---|
| Transformer Encoder | 900 | 10.018 | 12.676 | 1.421 |
| Detection Head | 900 | 7.488 | 8.494 | 14.038 |
| Image Preprocessing / Transfer | 900 | 1.410 | 1.589 | 1.386 |
| Five Semantic Feature Extractors | 900 | 1.117 | 1.466 | 1.110 |
| Predicted Box Crop / Transfer | 759 | 0.879 | 1.408 | 0.867 |
| Dynamic Semantic Fusion | 900 | 0.740 | 0.996 | 0.735 |
| Species Head | 900 | 0.687 | 0.872 | 0.681 |
| Pose Post-processing | 759 | 0.637 | 1.001 | 2.810 |
| RGB–CNN Gate | 900 | 0.633 | 0.871 | 0.593 |
| Post-processing | 900 | 0.514 | 0.719 | 0.514 |
| Semantic Output Transfer | 900 | 0.258 | 0.351 | 0.258 |
| CNN | 900 | 0.224 | 0.322 | 0.236 |
| RGB Projection | 900 | 0.199 | 0.304 | 0.197 |
| Pose Head | 759 | 0.199 | 0.234 | 0.352 |
| Box Decode | 900 | 0.157 | 0.240 | 0.221 |

### Model A

| Module | Frames with calls | CUDA mean ms | CUDA P95 ms | Host dispatch mean ms |
|---|---|---|---|---|
| Transformer Encoder | 900 | 9.731 | 12.769 | 1.461 |
| Detection Head | 900 | 7.819 | 9.468 | 14.346 |
| Image Preprocessing / Transfer | 900 | 1.497 | 1.756 | 1.484 |
| Predicted Box Crop / Transfer | 633 | 0.968 | 1.547 | 0.953 |
| Species Head | 900 | 0.741 | 0.966 | 0.736 |
| RGB–CNN Gate | 900 | 0.627 | 0.936 | 0.597 |
| Post-processing | 900 | 0.519 | 0.796 | 0.520 |
| Pose Post-processing | 633 | 0.378 | 0.572 | 2.534 |
| CNN | 900 | 0.234 | 0.364 | 0.257 |
| RGB Projection | 900 | 0.205 | 0.344 | 0.205 |
| Pose Head | 633 | 0.203 | 0.255 | 0.392 |
| Box Decode | 900 | 0.170 | 0.264 | 0.229 |
| Semantic Output Transfer | 900 | 0.006 | 0.014 | 0.011 |

Instrumentation runs separately from the uninstrumented video FPS. A single frame can call the encoder once for detection and multiple times for pose crops. The timings aggregate calls within each frame. Profile-stage wall and CUDA intervals can overlap or include host dispatch gaps.

[Module latency](../benchmarks/module_latency.csv) · [Power and energy](../benchmarks/config_telemetry_energy.csv)
