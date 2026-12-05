# Semantic Feature Fusion RhinoViT

Five variants started from the same compatible tensors of the archived single-convolution RhinoViT. This run kept the original AP-10K and WildBox label sources and V3 detection/species heads. It used the earlier 384 × 224 training canvas, two epochs per variant, the same two draws from each detector training split, and the AP-10K rhino pose crops. Seed, weights, data manifests and experiment receipts are retained with the results.

## Architecture and research design

The encoder forms 64-channel CNN tokens with one 3 × 3 stride-two convolution and aligns them with a linear projection of sampled RGB. An input-dependent gate fuses the branches and the image lattice receives two-dimensional position encoding. Five learned queries read a pooled image memory. The prediction heads emit three head landmark pairs, a continuous nose-to-neck vertical displacement, fourteen body landmark pairs, a background RGB descriptor and a central-box RGB descriptor. A dynamic fusion path maps the five predicted vectors to feature embeddings $E$. At each spatial position the fused representation uses

$$X'_i = X_i + \gamma \operatorname{softmax}(W_g X_i \operatorname{LN}(E)^T / \sqrt{64})E.$$

Model D appends the five conditioned feature tokens, carrying the explicit embeddings, to the image sequence. Model E retains explicit fusion and semantic supervision with only the spatial tokens in the global encoder. Average pooling and a linear readout after the joint encoder provide the inherited stride-16 task-head grid. At 1920 × 1080 the new architecture retains the complete stride-two sequence in attention. The fixed readout pools its complete stride-16 cells. Historical checkpoints use their original input constraints.

| Model | Structured heads | Proxy loss | Explicit fusion | Joint feature rows | Updates | Best epoch | DA-val AP |
|---|---|---|---|---|---|---|---|
| A | — | — | — | — | 384 | 2 | 9.83% |
| B | Yes | Yes | — | — | 384 | 1 | 10.08% |
| C | Yes | — | Yes | — | 384 | 2 | 9.94% |
| D | Yes | Yes | Yes | Yes | 384 | 2 | 9.44% |
| E | Yes | Yes | Yes | — | 384 | 2 | 9.83% |

The auxiliary loss is visibility-masked Smooth L1 averaged within each target group. B, D and E add the sum of those losses with weight 0.5 on both the detector's labelled AP images and rhino pose crops. The archived V3 and CvT comparisons use compatible released checkpoints with different historical training schedules. They are efficiency references and are outside the causal A–E contrast.

A short stopped pilot exposed a degenerate binary head-lowering proxy with test support {'1': 50}. The ablation series restarted from the shared checkpoint with continuous geometry. [Pilot evidence](../experiments/pilot_binary_feature/semantic_audit.json) is separate from the reported runs.

## Research questions and measured answers

1. **End-to-end image throughput.** D achieved **16.79 FPS** in BF16 at 384 × 224 and batch one. Its mean image latency was 59.56 ms. Its GPU forward was 59.67 FPS under the separate NMS-excluded timing scope.
2. **Cost of the full feature path.** D minus A changed mean end-to-end latency by **0.772 ms** at the matched input and precision. This end-to-end delta includes deployment overhead and the learned model differences. The per-module recordings isolate the executed layers. Reported layer timings are collected on a separate instrumented workload.
3. **Dropping the joint feature rows.** At the same canvas, D/E GPU mean latencies were 16.757/17.475 ms, and their image mean latencies were 59.564/59.855 ms. The retained geometry-proxy PCK values for D and E were 20.95% and 20.81%. Their head-drop and RGB-proxy errors are listed separately. This is one seed and one short adaptation schedule.
4. **Resolution.** The resolution sweep measures the same weights on the exact canvases. The accompanying fixed held-out panel links box AP and Rhino AP50 to the tested resolution, rather than comparing scores from different subsets or counting resized source frames as larger model inputs.
5. **Sustained targets.** The full video path averaged **36.39 FPS**, with a **20.84 FPS** 1% low. The targets met by both mean and 1% low were **15**. The first and last minutes and the aligned sensor data are in the video report.
6. **Full video perception.** D's complete pipeline integrates score-filtered detected boxes, species outputs, the five structured feature readouts and pose from the predicted boxes. The two unpaced original videos gave nestler_1 23.52 FPS, nestler_2 36.57 FPS. The annotated overlay sink has its own measured rate.
7. **Accuracy–efficiency references.** The table below places D/E and the historical RGB detectors at the matched input, precision and batch. The Pareto report also shows the entire A–E panel, pose and proxy metrics. The performance trade-off depends on which metric and operating point is chosen.

| Model | GPU FPS | Image FPS | DA-test Box AP | DA-test Rhino AP50 | CUDA allocated MiB | CUDA reserved MiB | Image driver VRAM peak MiB | Image host RAM peak MiB |
|---|---|---|---|---|---|---|---|---|
| A | 61.34 | 17.01 | 7.27% | 40.31% | 94.2 | 132.0 | 785.0 | 30259.2 |
| B | 56.43 | 16.83 | 7.00% | 45.66% | 94.4 | 132.0 | 825.0 | 30319.8 |
| C | 56.63 | 16.88 | 7.19% | 42.94% | 94.5 | 132.0 | 785.0 | 30002.0 |
| D | 59.67 | 16.79 | 6.78% | 38.92% | 99.5 | 132.0 | 784.0 | 29319.3 |
| E | 57.23 | 16.71 | 6.89% | 38.03% | 94.5 | 132.0 | 785.0 | 29588.4 |
| SingleConv | 60.29 | 16.25 | 6.80% | 45.34% | 105.0 | 144.0 | 797.0 | 30464.9 |
| V3 | 76.28 | 17.33 | 13.41% | 74.88% | 134.5 | 156.0 | 809.0 | 32105.8 |
| CvT | 51.57 | 16.14 | 21.79% | 96.34% | 127.5 | 156.0 | 809.0 | 28347.8 |

Relative to V3, D measured 0.969× the end-to-end image throughput, -6.63 percentage points of box AP, and -35.96 points of Rhino AP50. V3 had higher throughput and higher accuracy on both matched detection metrics.

Relative to CvT, D measured 1.040× the end-to-end image throughput, -15.01 percentage points of box AP, and -57.42 points of Rhino AP50.

PyTorch peaks in the table come from the GPU forward run. Driver VRAM and Windows RAM peaks are sampled system totals during the image measurements. They include occupancy outside the model. [Per-configuration memory and FPS](../benchmarks/memory_summary.csv)

During the 610-second complete video run, PyTorch peaked at 171.9 MiB allocated and 232.0 MiB reserved. Driver VRAM peaked at 718.0 MiB. Windows RAM peaked at 32271.8 MiB. [Sustained memory and throughput](../benchmarks/sustained_summary.json)

The largest separately timed D substage was **Transformer Encoder**, averaging 9.797 ms per profiled frame with calls to that stage. The FPS report distinguishes image processing, pure GPU forward and full video throughput.

## Species confusion matrices

Rows represent annotated species, plus a Background row for unmatched detections. Columns include Unknown for abstentions and Missed for unmatched annotations. Matching is one-to-one at IoU ≥ 0.50, with the score and species abstention thresholds fixed on validation data. The cells show counts and colour encodes the percentage of the reference row. V1 provides pose outputs and has no species matrix. [All count and row-normalised CSVs](../results/confusion/index.json)

### Model D on WildBox DA-test

Of 1,924 annotated rhinos, 387 were identified as rhinos, 354 were assigned Unknown, 52 were assigned another species, and 1,131 were missed. The matrix totals agree with the localisation evaluation of 2,474 matches, 2,496 unmatched detections and 9,328 unmatched annotations. [Count matrix](../results/confusion/D_wb_counts.csv)

![Model D species confusion on WildBox DA-test](../figures/confusion_D_wb.png)

### Model D on AP-10K split-1 test

Of 57 annotated rhinos, 1 were identified as rhinos, 2 were assigned Unknown, 23 were assigned another species, and 31 were missed. The matrix totals agree with the localisation evaluation of 1,283 matches, 973 unmatched detections and 1,351 unmatched annotations. [Count matrix](../results/confusion/D_ap_counts.csv)

![Model D species confusion on AP-10K split-1 test](../figures/confusion_D_ap.png)

[Rhino outcomes across models](../figures/confusion_rhino_outcomes.png)

## Evidence scope

The AP-10K anatomy supervision supports the measured landmark tasks. The nose–neck signal describes vertical geometry, and the two mean RGB descriptors use documented pixel regions. These proxies have no independent behaviour, habitat or body-material label in the evaluated data. Single-seed adaptation and the original official test protocols define the scope of the conclusions. The archived V3 audit flags possible near duplicates within the source AP-10K official protocol. Exact split identity overlap is checked in this run. Pose accuracy uses reference boxes, while every pose crop timed on video comes from a model detection.

- [FPS and latency](FPS_AND_LATENCY_BENCHMARK_REPORT.md)
- [Real-time video inference](REAL_TIME_VIDEO_INFERENCE_REPORT.md)
- [Computational efficiency](COMPUTATIONAL_EFFICIENCY_REPORT.md)
- [Accuracy and FPS Pareto report](ACCURACY_FPS_PARETO_REPORT.md)
- [Raw data and reproducibility guide](../README.md)
