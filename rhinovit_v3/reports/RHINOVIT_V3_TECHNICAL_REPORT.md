# RhinoViT V3 - end-to-end detection architecture: technical report

Generated 2026-11-27T13:32:11 by `rhinovit_v3/rhinovit_v3.py --mode report` from the result files in `rhinovit_v3/` (all numbers measured).

## 0. Scope of this round

Run set of this round (decided by the user on 2026-11-26 to limit compute): V0 baseline + V5 (V3 architecture with RhinoViT initialisation, 960x544 input) + V5_r1280 (the same model at 1280x720 input), 12 epochs each. Only the input resolution differs between V5 and V5_r1280. V1-V4, V3_r1280 and V5_depth are implemented and passed the smoke test but were not trained, so the questions that need them (region-aware attention V1->V2, multi-scale V2->V3, depth fusion, DINO vs RhinoViT initialisation) are not answered by this round.

## 1. Data and protocol

- Training: WildBox DA-train (drone, 1080p) + AP-10K split-1 train (close range); per epoch 4,500 drone frames + 1,500 AP-10K images sampled.
- Model selection: DA-val class-agnostic AP50:95. Operating threshold: max F1 on the validation set of the same domain. Unknown threshold: validation.
- Test: DA-test (every 5th annotated frame, 1 frame/s; flight days never used for training or validation) and AP-10K split-1 test.
- The 23 unfamiliar videos are frozen and were not used anywhere. See `DATASET_AUDIT.md` and `SPLIT_CONTAMINATION_AUDIT.md`.

| set | images | boxes |
|---|---|---|
| wb_train | 15760 | 50295 |
| wb_val | 693 | 1748 |
| wb_test | 2766 | 11802 |
| ap_train | 7023 | 9122 |
| ap_val | 995 | 1272 |
| ap_test | 1997 | 2634 |

## 2. Variants and training

| exp | role | init / reused modules | params | best epoch | DA-val AP50:95 | thr (DA / AP-10K) | Unknown tau | img/s | peak alloc MB | skipped FP16 steps |
|---|---|---|---|---|---|---|---|---|---|---|
| V5 | V3 + RhinoViT-compatible initialisation (backbone + species head of the deployed RhinoViT E) | backbone <- RhinoViT deployment deployments/rhinovit_amp/rhinovit_fp32.pth spatial.backbone.* (150 tensors); species head <- RhinoViT species_head.* (6 tensors; attn + LayerNorm + Linear) | 29.2 M | 10 | 0.5460 | 0.375 / 0.325 | 0.588 | 13.1 | 5212 | 7 |
| V5_r1280 | resolution ablation: V5 at 1280x720 input instead of 960x544 | backbone <- RhinoViT deployment deployments/rhinovit_amp/rhinovit_fp32.pth spatial.backbone.* (150 tensors); species head <- RhinoViT species_head.* (6 tensors; attn + LayerNorm + Linear) | 29.2 M | 11 | 0.5958 | 0.450 / 0.375 | 0.728 | 8.1 | 8725 | 8 |

## 3. Ablation on the test sets

DA-test (drone, class-agnostic COCO metrics; operating point = threshold chosen on DA-val)

| exp | AP50:95 | AP50 | AP75 | AR@100 | Precision | Recall | F1 | mean IoU (TP) | count MAE/frame | species mAP50 | Rhino AP50 | Rhino recall | AP-10K AP50:95 | AP-10K AP50 | e2e FPS | e2e ms | model ms | GFLOPs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V0a_zero_shot | 0.6955 | 0.8996 | 0.8056 | 0.8247 | 0.8128 | 0.8927 | 0.8509 | 0.893 | 0.91 | 0.8423 | 0.9796 | 0.8425 | 0.3950 | 0.6334 | 2.30 | 435.7 | - | - |
| V0b_domain_adapted | 0.6955 | 0.8996 | 0.8056 | 0.8247 | 0.8128 | 0.8927 | 0.8509 | 0.893 | 0.91 | 0.7252 | 0.9860 | 0.8586 | 0.3950 | 0.6334 | 2.30 | 435.7 | - | - |
| V5 | 0.3335 | 0.6584 | 0.3179 | 0.5373 | 0.7495 | 0.5267 | 0.6186 | 0.771 | 1.74 | 0.6244 | 0.8418 | 0.7453 | 0.4799 | 0.8511 | 7.66 | 130.6 | 43.3 | 221 |
| V5_r1280 | 0.3132 | 0.6336 | 0.2833 | 0.5355 | 0.7878 | 0.4582 | 0.5794 | 0.774 | 2.01 | 0.6270 | 0.8937 | 0.8134 | 0.4640 | 0.8518 | 7.29 | 137.2 | 41.5 | 492 |

Recall by ground-truth size on DA-test (sqrt(area) in 1080p pixels)

| exp | 0-32 | 32-64 | 64-128 | 128-256 | 256-inf |
|---|---|---|---|---|---|
| V0a_zero_shot | 0.317 (n=104) | 0.866 (n=711) | 0.967 (n=3800) | 0.882 (n=4914) | 0.826 (n=2273) |
| V0b_domain_adapted | 0.317 (n=104) | 0.866 (n=711) | 0.967 (n=3800) | 0.882 (n=4914) | 0.826 (n=2273) |
| V5 | 0.000 (n=104) | 0.068 (n=711) | 0.326 (n=3800) | 0.660 (n=4914) | 0.744 (n=2273) |
| V5_r1280 | 0.000 (n=104) | 0.017 (n=711) | 0.209 (n=3800) | 0.597 (n=4914) | 0.734 (n=2273) |

V5: DA-test recall by truncation `{"0": {"recall": 0.5266903914590747, "n": 11802}}`; species top-1 on TP 0.6437, Unknown rate on TP 0.4505; per-class AP50 `{"Rhinoceros": 0.8418, "Elephant": 0.6623, "Zebra": 0.3957, "Giraffe": 0.99, "Antelope": 0.2323}`

V5_r1280: DA-test recall by truncation `{"0": {"recall": 0.4582274190815116, "n": 11802}}`; species top-1 on TP 0.7093, Unknown rate on TP 0.4848; per-class AP50 `{"Rhinoceros": 0.8937, "Elephant": 0.6482, "Zebra": 0.388, "Giraffe": 0.9493, "Antelope": 0.2558}`

## 4. Efficiency (RTX 5080 Laptop; model only vs full pipeline)

model-only: batch 1, one fixed preprocessed DA-test frame resident on the GPU, 30 warm-up + 200 timed calls (forward + post-processing + species), each synchronised; end-to-end: 100 DA-test 1080p frames, decode -> letterbox -> H2D -> [depth] -> model -> post-processing -> boxes in frame coordinates; FP16 AMP for V1-V5; V0 = OWLv2 FP16 AMP + Depth Anything V2 FP16 + RhinoViT FP32 (deployed profile)

| exp | model median / p95 / p99 ms | e2e median / p95 / p99 ms | e2e FPS | stages (median ms) | peak alloc MB | peak reserved MB | device used MB | GFLOPs | uses OWLv2 |
|---|---|---|---|---|---|---|---|---|---|
| V5 | 43.29 / 84.38 / 92.53 | 130.6 / 176.2 / 183.1 | 7.66 | {"decode": 39.4, "preprocess": 54.0, "depth": 0.1, "model_and_postprocess": 36.2, "total": 130.6} | 826 | 868 | 2188 | 221 | False |
| V5_r1280 | 41.48 / 45.30 / 47.63 | 137.2 / 166.4 / 169.8 | 7.29 | {"decode": 37.6, "preprocess": 57.9, "depth": 0.1, "model_and_postprocess": 41.8, "total": 137.2} | 896 | 972 | 2294 | 492 | False |
| V0 | - / - / - | 435.7 / 947.0 / 1145.6 | 2.30 | {"decode": 41.4, "owlv2": 326.1, "depth": 37.8, "rhinovit_crops_and_model": 27.1, "total": 435.7} | 2369 | 2980 | 4302 | - | True |

OWLv2-independence check (fresh interpreter, V3 inference path): `{"exit_code": 0, "loaded_detector_modules": "[]", "stderr_tail": ""}`

## Figures

![fig1_architecture.png](../figures/fig1_architecture.png)
![fig2_training_curves.png](../figures/fig2_training_curves.png)
![fig3_loss_components.png](../figures/fig3_loss_components.png)
![fig4_ablation.png](../figures/fig4_ablation.png)
![fig5_recall_by_size.png](../figures/fig5_recall_by_size.png)

Success / failure cases (left: best V3 variant, right: V0a):

- `figures/cases/failure_V5_r1280_vs_V0a_DJI_20240624151828_0003_V_frame_000241_f1_0.00.jpg`
- `figures/cases/failure_V5_r1280_vs_V0a_DJI_20240624151828_0003_V_frame_000316_f1_0.00.jpg`
- `figures/cases/failure_V5_r1280_vs_V0a_DJI_20240624151828_0003_V_frame_000331_f1_0.00.jpg`
- `figures/cases/failure_V5_r1280_vs_V0a_DJI_20240624151828_0003_V_frame_000511_f1_0.00.jpg`
- `figures/cases/success_V5_r1280_vs_V0a_DJI_20250802120510_0002_V_frame_005106_f1_1.00.jpg`
- `figures/cases/success_V5_r1280_vs_V0a_DJI_20250802120510_0002_V_frame_005646_f1_1.00.jpg`
- `figures/cases/success_V5_r1280_vs_V0a_DJI_20250802120510_0002_V_frame_005721_f1_1.00.jpg`
- `figures/cases/success_V5_r1280_vs_V0a_DJI_20250802125512_0006_V_frame_000496_f1_1.00.jpg`