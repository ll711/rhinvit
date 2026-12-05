# Real-time video inference benchmark

The main video tests process the two original 640 × 360 Nestler rhinoceros MP4 clips in source frame order at batch size one. The detector input canvas is 384 × 224. The shared pose encoder uses 224 × 224 crops extracted from actual score-filtered model detections after NMS. The detector receives RGB alone. The clip's playback FPS and achieved processing FPS are separate quantities. Each sequence repeat decodes 50 warm-up frames and then 300 timed frames. No playback pacing is imposed.

The six D modes select which outputs are processed or rendered. D always executes its semantic predictors and fusion internally. The semantic-output stages materialise those outputs on the host. Visualization additionally draws boxes, poses and feature readouts and encodes annotated video to a sink. The measurements include decoding and preprocessing. Display-compositor time is outside this offline rendering test. Model A serves as the separate architecture without semantic extraction or fusion. The AP-10K validation score cutoff is applied to the close camera views. The annotated aerial sequence uses the WildBox validation cutoff.

Where present, the WildBox annotated sequence encodes the real ordered held-out frames at their manifest's 1-Hz sampling cadence. This is reported as a reconstructed sequence apart from the original video files. Reference animal counts for that sequence are used to stratify latency after inference and are excluded from model inputs. Source videos without reference counts use the measured detection count for stratification. Correlation between counts and latency can also reflect other changes in scene content.

## Per-mode sequence throughput

| Source | D mode | Repeats | Frames | FPS | Repeat min–max | Pose crops/frame | GPU W | J/frame |
|---|---|---|---|---|---|---|---|---|
| nestler_1 | complete_pipeline | 3 | 900 | 23.52 | 22.37–25.11 | 3.26 | 101.1 | 4.298 |
| nestler_2 | complete_pipeline | 3 | 900 | 36.57 | 36.37–36.84 | 0.82 | 103.0 | 2.817 |
| wildbox_annotated | complete_pipeline | 3 | 900 | 27.20 | 26.95–27.71 | 2.20 | 95.0 | 3.491 |
| nestler_1 | complete_with_visualisation | 3 | 900 | 24.80 | 24.38–25.27 | 3.26 | 101.8 | 4.103 |
| nestler_2 | complete_with_visualisation | 3 | 900 | 35.04 | 33.51–36.25 | 0.82 | 98.5 | 2.810 |
| nestler_1 | detection_only | 3 | 900 | 49.82 | 48.65–52.32 | 0.00 | 99.2 | 1.991 |
| nestler_2 | detection_only | 3 | 900 | 46.98 | 46.36–47.74 | 0.00 | 100.9 | 2.147 |
| nestler_1 | detection_species | 3 | 900 | 47.69 | 47.17–48.05 | 0.00 | 99.2 | 2.080 |
| nestler_2 | detection_species | 3 | 900 | 45.37 | 44.59–46.64 | 0.00 | 100.3 | 2.210 |
| nestler_1 | detection_species_pose | 3 | 900 | 23.90 | 22.82–25.40 | 3.26 | 97.8 | 4.092 |
| nestler_2 | detection_species_pose | 3 | 900 | 37.53 | 37.16–37.85 | 0.82 | 103.8 | 2.766 |
| nestler_1 | detection_species_semantics | 3 | 900 | 42.17 | 36.14–46.24 | 0.00 | 93.6 | 2.219 |
| nestler_2 | detection_species_semantics | 3 | 900 | 44.89 | 41.70–46.77 | 0.00 | 99.9 | 2.225 |

## Instance counts on the annotated sequence

| Reference animals | Timed frames | FPS | P95 ms |
|---|---|---|---|
| 1 | 9 | 31.12 | 40.66 |
| 2 | 264 | 28.50 | 44.41 |
| 3 | 627 | 26.87 | 44.69 |

## Sustained full perception

The D full workload at the close-view cutoff ran continuously for 610.0 seconds, processing 22200 frames. The source clip was reopened at its end while keeping the same model, output policy and measurement window. The highest measured pose workload was 12 crops per frame. Pose ran on 18789 frames (84.64%).

| Quantity | Measured value |
|---|---|
| Average FPS | 36.39 |
| Median per-frame FPS | 36.78 |
| 1% low FPS | 20.84 |
| 0.1% low FPS | 14.10 |
| P50 / P95 / P99 latency (ms) | 27.19 / 32.81 / 38.09 |
| Mean / peak GPU temperature (°C) | 75.2 / 78.0 |
| Mean / peak GPU power (W) | 107.8 / 112.8 |
| Mean GPU and host CPU utilisation (%) | 51.9 / 12.8 |
| Mean / peak driver VRAM (MiB) | 711.9 / 718.0 |
| Peak allocated / reserved (MiB) | 171.9 / 232.0 |
| Mean / peak host RAM used (MiB) | 31211.4 / 32271.8 |
| Estimated GPU energy per output frame (J) | 2.962 |

| Target FPS | Average and 1% low threshold |
|---|---|
| 15 | Met |
| 30 | Below criterion |
| 60 | Below criterion |

The separately retained initial run applied the aerial validation cutoff of 0.35 to the same original clip. It measured 46.25 FPS over 610.0 seconds, with pose in 1722 of 28212 frames. The threshold comparison illustrates dependence on the number of predicted instances.

The first and last 60 seconds reached 37.05 and 36.50 FPS. Their mean SM clocks were 2610 and 2595 MHz, with mean temperatures of 73.8 and 75.7 °C. Mean driver VRAM was 689.2 and 714.0 MiB. Mean host RAM used was 31258.4 and 30758.1 MiB. Of 609 driver event-reason samples, hardware thermal slowdown was active in 0, software thermal slowdown in 0, and the software power cap in 169. Sampling can miss short events between readings. See the [driver reason trace](../benchmarks/thermal_reasons.csv).

![Sustained video telemetry](../figures/sustained_video.png)

The low FPS statistics are reciprocals of the mean of the slowest 1% and 0.1% of measured frame intervals. Board energy estimates use time-aligned sample power and measured throughput.

![Video mode rates](../figures/video_modes.png)

[Video cases](../benchmarks/video_benchmark.csv) · [Instance counts and latency](../benchmarks/video_instance_scaling.csv) · [GPU and host telemetry](../benchmarks/gpu_telemetry.csv)
