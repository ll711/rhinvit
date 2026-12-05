# Accuracy and FPS Pareto benchmark

Detection numbers use the full original WildBox DA-test and AP-10K split-1 test lists at the matched 384 × 224 canvas. Species-aware mAP uses the inherited V3 label space. Standalone Rhino AP50 uses objectness times rhino probability for ranking on the original test frames with all non-rhino frames retained. AP-10K rhino keypoint OKS uses reference boxes. It is a distinct accuracy protocol from the detected-box video speed test.

The box and Rhino frontiers pair held-out WildBox accuracy with measured image end-to-end FPS. The pose and landmark-proxy frontiers pair crop accuracy with observed RGB crop GPU FPS. V1 can be compared within its cached-depth pose path. Its throughput is outside the RGB crop frontier because its input modality differs. Frontiers are descriptive at these tested operating points.

| Model | WB images | WB Rhino AP50 | WB box AP | WB species mAP | AP-10K box AP | Pose OKS AP | Proxy geometry PCK | Image FPS | RGB crop FPS |
|---|---|---|---|---|---|---|---|---|---|
| A | 2766 | 40.31% | 7.27% | 4.30% | 15.35% | 13.32% | — | 17.01 | 251.92 |
| B | 2766 | 45.66% | 7.00% | 4.47% | 14.80% | 12.51% | 21.10% | 16.83 | 228.33 |
| C | 2766 | 42.94% | 7.19% | 4.49% | 15.23% | 13.11% | 6.21% | 16.88 | 210.94 |
| D | 2766 | 38.92% | 6.78% | 3.81% | 15.38% | 13.45% | 20.95% | 16.79 | 210.22 |
| E | 2766 | 38.03% | 6.89% | 4.01% | 15.40% | 13.82% | 20.81% | 16.71 | 207.03 |
| SingleConv | 2766 | 45.34% | 6.80% | 4.58% | 14.64% | 12.70% | — | 16.25 | 237.15 |
| V3 | 2766 | 74.88% | 13.41% | 17.16% | 36.38% | — | — | 17.33 | — |
| CvT | 2766 | 96.34% | 21.79% | 25.00% | 43.27% | — | — | 16.14 | — |
| V1 | — | — | — | — | — | 66.49% | — | — | — |

![Accuracy and FPS frontiers](../figures/accuracy_fps_pareto.png)

| Frontier | Observed non-dominated models |
|---|---|
| rhino | CvT, V3 |
| box | CvT, V3 |
| pose | E, D, A |
| semantic | B |

## Semantic proxy results

| Model | Head PCK | Body PCK | Head drop MAE (box heights) | Context RGB MAE (8-bit levels) | Appearance RGB MAE (8-bit levels) |
|---|---|---|---|---|---|
| B | 13.21% | 22.53% | 0.126 | 19.76 | 26.09 |
| C | 1.89% | 7.00% | 0.899 | 45.37 | 32.65 |
| D | 11.32% | 22.70% | 0.130 | 20.04 | 24.93 |
| E | 10.38% | 22.70% | 0.130 | 19.97 | 24.98 |

Landmark PCK uses a distance of 0.10 of the crop side and a visibility mask. C produces feature values used by fusion and was trained with task supervision for the detector and pose only. The available AP-10K labels directly support geometry. Context and appearance RGB are box-based image descriptors. Head drop is a geometric proxy. Eating, habitat class and material semantics need corresponding labels.

## Fixed held-out resolution panel

| Model | Exact canvas | WB images | WB box AP | WB Rhino AP50 | AP-10K images | AP-10K box AP |
|---|---|---|---|---|---|---|
| A | 224 × 224 | 144 | 5.27% | 34.23% | 90 | 14.23% |
| A | 384 × 224 | 144 | 9.68% | 48.08% | 90 | 15.10% |
| A | 640 × 384 | 144 | 4.11% | 17.28% | 90 | 3.79% |
| A | 960 × 544 | 144 | 2.18% | 1.42% | 90 | 0.10% |
| B | 224 × 224 | 144 | 5.31% | 38.02% | 90 | 13.98% |
| B | 384 × 224 | 144 | 9.83% | 51.61% | 90 | 13.55% |
| B | 640 × 384 | 144 | 4.17% | 19.77% | 90 | 2.05% |
| B | 960 × 544 | 144 | 2.43% | 6.33% | 90 | 0.06% |
| C | 224 × 224 | 144 | 5.42% | 35.47% | 90 | 13.80% |
| C | 384 × 224 | 144 | 9.81% | 48.93% | 90 | 15.14% |
| C | 640 × 384 | 144 | 4.54% | 19.58% | 90 | 3.81% |
| C | 960 × 544 | 144 | 2.23% | 3.18% | 90 | 0.11% |
| CvT | 1280 × 720 | 144 | 50.11% | 93.05% | 90 | 33.90% |
| CvT | 224 × 224 | 144 | 10.45% | 63.37% | 90 | 45.16% |
| CvT | 384 × 224 | 144 | 27.39% | 96.95% | 90 | 47.79% |
| CvT | 640 × 384 | 144 | 46.88% | 96.49% | 90 | 56.26% |
| CvT | 960 × 544 | 144 | 51.53% | 96.74% | 90 | 51.34% |
| D | 224 × 224 | 144 | 5.28% | 34.40% | 90 | 13.43% |
| D | 384 × 224 | 144 | 9.15% | 46.09% | 90 | 15.22% |
| D | 640 × 384 | 144 | 4.02% | 18.50% | 90 | 4.15% |
| D | 960 × 544 | 144 | 2.02% | 3.07% | 90 | 0.13% |
| E | 224 × 224 | 144 | 5.13% | 34.79% | 90 | 13.74% |
| E | 384 × 224 | 144 | 9.36% | 45.16% | 90 | 14.27% |
| E | 640 × 384 | 144 | 3.79% | 17.48% | 90 | 3.59% |
| E | 960 × 544 | 144 | 2.05% | 1.54% | 90 | 0.08% |
| SingleConv | 224 × 224 | 144 | 4.83% | 36.71% | 90 | 13.10% |
| SingleConv | 384 × 224 | 144 | 9.45% | 52.85% | 90 | 14.34% |
| SingleConv | 640 × 384 | 144 | 3.91% | 22.31% | 90 | 3.29% |
| SingleConv | 960 × 544 | 144 | 1.99% | 6.10% | 90 | 0.09% |
| V3 | 1280 × 720 | 144 | 35.83% | 90.79% | 90 | 39.40% |
| V3 | 1920 × 1080 | 144 | 31.45% | 89.52% | 90 | 11.03% |
| V3 | 224 × 224 | 144 | 7.19% | 40.81% | 90 | 41.70% |
| V3 | 384 × 224 | 144 | 18.22% | 72.49% | 90 | 43.65% |
| V3 | 640 × 384 | 144 | 34.50% | 86.97% | 90 | 49.04% |
| V3 | 960 × 544 | 144 | 37.97% | 90.94% | 90 | 50.08% |

The deterministic panel keeps the same test images across resolutions. Its AP is reported separately from full-test AP. Resolution changes reuse frozen weights. Shapes with failed forward or budget qualifications do not have full accuracy panel comparisons.

![FPS and VRAM](../figures/fps_vram.png) · [Panel file list](../results/accuracy/resolution_panel_files.json)
