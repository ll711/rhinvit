# RhinoViT V3-CvT-D - controlled comparison report

Generated 2026-11-27T21:45:54 by `RhinoViT V3-CvT-D.py --mode analyse` from the files in `experiments/v3_cvt_depth_comparison/` (all numbers measured).
<!-- ANALYSIS START -->
## 分析结论（基于本报告实测数据；单随机种子 seed 123）

**主要目标：犀牛（DA-test，1,924 头，训练/选择从未用过的飞行日；阈值全部只在验证集上选定）**

| 系统 | 犀牛召回 | 犀牛精度 | 犀牛 F1 | 犀牛 AP50 | 误报 | 端到端 FPS | 模型延迟 |
|---|---|---|---|---|---|---|---|
| Baseline（原始 V3） | 0.731 | 0.877 | 0.797 | 0.840 | 197 | 8.48 | 22.7 ms |
| **A_CvT** | **0.950** | 0.948 | 0.949 | 0.950 | 101 | **8.01** | 32.7 ms |
| B_CvT_DepthInput | 0.944 | **0.965** | **0.955** | 0.952 | **66** | 6.01 | 29.7 ms + 深度 44 ms |
| C_CvT_DepthAttn | 0.943 | 0.936 | 0.940 | **0.957** | 123 | 5.69 | 40.2 ms + 深度 45 ms |
| 参考：原 RhinoViT 系统（DA 适配 E） | 0.859 | 0.975 | 0.913 | 0.986 | 42 | 2.36 | OWLv2 319 ms |

1. **CvT 带来了可量化的改善（A 对 Baseline）。** DA-test 犀牛召回 0.731 → 0.950（+21.9 点），精度 0.877 → 0.948，F1 0.797 → 0.949，AP50 0.840 → 0.950，误报 197 → 101；全物种 AP50:95 0.359 → 0.504（+40%）。框到的犀牛中被判错或判为 Unknown 的比例从 18% 降到 1%；64–128 px 犀牛召回 0.361 → 0.836。DA-val（F1 0.915 → 0.968）与 AP-10K test（犀牛 F1 0.550 → 0.731，仅 57 头）方向一致。验证集到测试集的掉落明显变小（犀牛 F1：Baseline 0.915 → 0.797，A 0.968 → 0.949）。
   - 混杂因素：A 与 Baseline 的编码器初始化不同（ImageNet 有监督 CvT-13 对 DINO ViT-S/16），本实验无法把"架构"与"预训练"的贡献分开。
   - 代价：训练显存 5.2 → 7.1 GB（+36%），训练时间 1.28 → 1.54 h，模型延迟 22.7 → 32.7 ms，GFLOPs 221 → 250；端到端 FPS 8.48 → 8.01（端到端主要由解码和预处理约 90 ms 决定）。
2. **原有相对深度输入（B）没有可证实的收益。** 与 A 相比，犀牛 F1 0.955 对 0.949、召回 0.944 对 0.950、精度 0.965 对 0.948，全物种 AP50:95 0.496 对 0.504，差异都在单种子波动范围内。推理时关闭、常数化或打乱深度，DA-test AP50:95 变化不超过 0.005，犀牛 F1 变化不超过 0.002：**模型基本没有使用深度**。代价是每帧多出 Depth Anything V2 约 44 ms（FPS 8.0 → 6.0）。
3. **Depth-Aware Attention（C）实现正确，但没有证据表明它被有效利用或带来收益。**
   - 实现层面全部通过：λ=0、常数深度、无效深度时与普通注意力数值等价；梯度有效；Q/K 与深度逐 token 对齐；FP16/BF16 稳定；不触发注意力后端回退；第 1 阶段只多 13.6 MB（显式 N×N 偏置需要 508 MB）。
   - 训练后 13 层的 |λ| 都不超过 0.12；在 |ΔD| ≤ 0.5 范围内，单个头附加到注意力 logit 的最大变化幅度只有 0.23，其中 6 层小于 0.05。
   - 推理消融（λ×0、常数深度、打乱深度）使 DA-test AP50:95 变化不超过 0.0007，犀牛 F1 变化不超过 0.0011。因此**不能宣称模型有效利用了深度信息**。
   - C 的犀牛 F1 为 0.940（A 为 0.949，误报 123 对 101），差异在波动范围内；但它的代价最高：模型延迟 40.2 ms（比 A +23%），291 GFLOPs，训练 1.77 h，显存 7.6 GB，含深度后端到端只有 5.7 FPS。
4. **与原 RhinoViT 系统（OWLv2 + 深度 + RhinoViT E）相比**，A 的犀牛召回更高（0.950 对 0.859 / 0.843），F1 更高（0.949 对 0.913 / 0.899），速度约 3.4 倍（8.0 对 2.36 FPS），且不依赖 OWLv2；但原系统的犀牛精度（0.975）、框出率（0.988）和框的紧密度（犀牛 AP50:95 0.886 对 0.683）仍然更高。WildBox 真值框由 SAM3 自动生成，AP50:95 这类框紧密度指标部分反映了与 SAM3 框形状的一致性。
5. **负面结果**（如实记录）：
   - CvT 组的训练显存增加 36–46%，训练时间增加 20–38%，模型延迟增加 31–77%。
   - 所有组在无人机测试集上都几乎无法识别大象和羚羊（羚羊在无人机训练集中不存在，大多判为 Unknown），但几乎不误判为犀牛。
   - 边长 < 64 px 的犀牛（DA-test 只有 5 头）所有系统都没有找到。
   - C 的犀牛误报（123）多于 A（101）和 B（66）。
6. **建议**：以犀牛监测为目标，A_CvT（只用 RGB）是当前最优的折中：犀牛准确率与 B、C 持平，不需要深度模型，速度最快的 CvT 版本。后续建议：
   - 用 3 个随机种子重复 Baseline、A、B、C，确认 A 对 B/C 的差异；
   - 设计能区分"架构"与"预训练"的对照；
   - 在获得单独授权后，再到 RTX 4060 陌生视频盲测集上做独立泛化测试。
7. **证据不足或限制**：只有单一随机种子；初始化存在混杂；DA-test 只有 9 段飞行；AP-10K 只有 57 头犀牛；模型选择与阈值按原 V3 规则（全部物种）确定，没有为犀牛单独优化；尚未在 RTX 4060 盲测集上测试（按要求保持冻结）。
<!-- ANALYSIS END -->


## 0. Rhinoceros - primary target

Found = detection above the validation-chosen threshold matches the rhino (IoU >= 0.5) and is labelled Rhinoceros (not Unknown). Precision = share of 'Rhinoceros' outputs that are real rhinos. Rows marked ref are the original RhinoViT system (OWLv2 + Depth Anything V2 + RhinoViT E crop classifier) evaluated last night on the same manifests (rhinovit_v3/results/V0, read only).

**DA-test (drone; flight days never used for training or selection)**

| system | rhino GT | box found | recall | precision | F1 | miss rate | false 'rhino' outputs | AP50 | AP50:95 |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 1924 | 0.890 | **0.731** | **0.877** | **0.797** | 0.269 | 197 | 0.840 | 0.538 |
| A_CvT | 1924 | 0.959 | **0.950** | **0.948** | **0.949** | 0.050 | 101 | 0.950 | 0.683 |
| B_CvT_DepthInput | 1924 | 0.949 | **0.944** | **0.965** | **0.955** | 0.056 | 66 | 0.952 | 0.674 |
| C_CvT_DepthAttn | 1924 | 0.956 | **0.943** | **0.936** | **0.940** | 0.057 | 123 | 0.957 | 0.685 |
| ref: original RhinoViT system (deployed E) | 1924 | 0.988 | **0.843** | **0.964** | **0.899** | 0.157 | 60 | 0.980 | 0.882 |
| ref: original RhinoViT system (DA-adapted E) | 1924 | 0.988 | **0.859** | **0.975** | **0.913** | 0.141 | 42 | 0.986 | 0.886 |

**DA-val (drone; selection set)**

| system | rhino GT | box found | recall | precision | F1 | miss rate | false 'rhino' outputs | AP50 | AP50:95 |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 1069 | 0.934 | **0.893** | **0.937** | **0.915** | 0.107 | 64 | 0.981 | 0.543 |
| A_CvT | 1069 | 0.993 | **0.952** | **0.984** | **0.968** | 0.048 | 17 | 0.999 | 0.660 |
| B_CvT_DepthInput | 1069 | 0.995 | **0.914** | **0.989** | **0.950** | 0.086 | 11 | 0.999 | 0.663 |
| C_CvT_DepthAttn | 1069 | 0.993 | **0.929** | **0.982** | **0.955** | 0.071 | 18 | 0.995 | 0.679 |
| ref: original RhinoViT system (deployed E) | 1069 | 1.000 | **0.683** | **0.997** | **0.811** | 0.317 | 2 | 0.997 | 0.844 |
| ref: original RhinoViT system (DA-adapted E) | 1069 | 1.000 | **0.902** | **0.989** | **0.943** | 0.098 | 11 | 1.000 | 0.845 |

**AP-10K test (close range)**

| system | rhino GT | box found | recall | precision | F1 | miss rate | false 'rhino' outputs | AP50 | AP50:95 |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 57 | 0.825 | **0.386** | **0.957** | **0.550** | 0.614 | 1 | 0.767 | 0.461 |
| A_CvT | 57 | 0.825 | **0.596** | **0.944** | **0.731** | 0.404 | 2 | 0.890 | 0.580 |
| B_CvT_DepthInput | 57 | 0.825 | **0.649** | **0.949** | **0.771** | 0.351 | 2 | 0.896 | 0.584 |
| C_CvT_DepthAttn | 57 | 0.807 | **0.632** | **0.973** | **0.766** | 0.368 | 1 | 0.929 | 0.585 |
| ref: original RhinoViT system (deployed E) | 57 | 0.579 | **0.526** | **0.732** | **0.612** | 0.474 | 11 | 0.763 | 0.499 |
| ref: original RhinoViT system (DA-adapted E) | 57 | 0.579 | **0.404** | **0.793** | **0.535** | 0.596 | 6 | 0.674 | 0.439 |

Change versus Baseline (original V3) on DA-test

| group | recall | precision | F1 | AP50 |
|---|---|---|---|---|
| A_CvT | +0.2188 (+29.9%) | +0.0705 (+8.0%) | +0.1513 (+19.0%) | +0.1100 (+13.1%) |
| B_CvT_DepthInput | +0.2136 (+29.2%) | +0.0878 (+10.0%) | +0.1573 (+19.7%) | +0.1112 (+13.2%) |
| C_CvT_DepthAttn | +0.2121 (+29.0%) | +0.0594 (+6.8%) | +0.1424 (+17.9%) | +0.1164 (+13.8%) |

Where the DA-test rhinos went, and what the false 'rhino' outputs were

| system | labelled rhino | Unknown | other species | missed | false 'rhino' from |
|---|---|---|---|---|---|
| Baseline | 0.731 | 0.135 | 0.024 | 0.110 | `{"Elephant": 71, "Background": 126}` |
| A_CvT | 0.950 | 0.010 | 0.000 | 0.041 | `{"Background": 83, "Zebra": 18}` |
| B_CvT_DepthInput | 0.944 | 0.005 | 0.000 | 0.051 | `{"Background": 53, "Zebra": 13}` |
| C_CvT_DepthAttn | 0.943 | 0.014 | 0.000 | 0.044 | `{"Background": 91, "Zebra": 32}` |
| ref: original RhinoViT system (deployed E) | 0.843 | 0.134 | 0.011 | 0.012 | `{"Elephant": 31, "Background": 29}` |
| ref: original RhinoViT system (DA-adapted E) | 0.859 | 0.129 | 0.000 | 0.012 | `{"Elephant": 12, "Background": 30}` |

DA-test rhino recall by size (sqrt(area), original 1080p frame)

| system | <64 (n=5) | 64-128 (n=61) | 128-256 (n=973) | >=256 (n=885) |
|---|---|---|---|---|
| Baseline | 0.000 | 0.361 | 0.616 | 0.887 |
| A_CvT | 0.000 | 0.836 | 0.948 | 0.965 |
| B_CvT_DepthInput | 0.000 | 0.852 | 0.942 | 0.958 |
| C_CvT_DepthAttn | 0.000 | 0.803 | 0.935 | 0.966 |
| ref: original RhinoViT system (deployed E) | 0.000 | 0.787 | 0.785 | 0.914 |
| ref: original RhinoViT system (DA-adapted E) | 0.000 | 0.869 | 0.815 | 0.911 |

DA-test rhino recall by flight

| system | 4155903_0001_D (n=567) | 8114837_0003_D (n=80) | 3174548_0001_D (n=134) | 4161638_0001_D (n=396) | 4161940_0002_D (n=429) | 4162356_0004_D (n=42) | 5152334_0023_D (n=72) | 5152636_0024_D (n=110) | 2171212_0026_D (n=94) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0.829 | 1.000 | 1.000 | 0.894 | 0.310 | 0.762 | 0.361 | 0.764 | 0.989 |
| A_CvT | 0.915 | 1.000 | 0.955 | 0.980 | 0.986 | 1.000 | 0.903 | 0.809 | 0.989 |
| B_CvT_DepthInput | 0.901 | 1.000 | 0.978 | 0.970 | 0.986 | 0.952 | 0.958 | 0.782 | 0.989 |
| C_CvT_DepthAttn | 0.901 | 1.000 | 1.000 | 0.972 | 0.977 | 1.000 | 0.875 | 0.782 | 1.000 |
| ref: original RhinoViT system (deployed E) | 0.852 | 0.700 | 0.993 | 0.907 | 0.888 | 0.786 | 0.306 | 0.655 | 0.872 |
| ref: original RhinoViT system (DA-adapted E) | 0.915 | 0.863 | 0.993 | 0.869 | 0.795 | 0.762 | 0.694 | 0.745 | 0.872 |

Training loss (mean over each epoch, augmented training images; total = dense_obj + 2 dense_giou + 2 obj + 5 bbox_l1 + 2 giou + cls, decoder terms summed over 3 layers; cls uses label smoothing 0.1, whose minimum for 11 classes is about 0.51) and validation

| group | loss ep1 | ep3 | ep6 | ep9 | ep12 | final dense_obj / dense_giou / obj / bbox_l1 / giou / cls | best DA-val AP50:95 (epoch) |
|---|---|---|---|---|---|---|---|
| Baseline | 6.657 | 3.974 | 3.116 | 2.474 | 2.208 | 0.099 / 0.122 / 0.070 / 0.094 / 0.363 / 0.531 | 0.5631 (11) |
| A_CvT | 7.109 | 3.319 | 2.663 | 2.249 | 2.124 | 0.088 / 0.113 / 0.057 / 0.096 / 0.347 / 0.524 | 0.6644 (11) |
| B_CvT_DepthInput | 7.122 | 3.328 | 2.659 | 2.237 | 2.123 | 0.088 / 0.113 / 0.058 / 0.096 / 0.346 / 0.524 | 0.6654 (11) |
| C_CvT_DepthAttn | 7.116 | 3.328 | 2.657 | 2.236 | 2.115 | 0.087 / 0.112 / 0.060 / 0.094 / 0.344 / 0.524 | 0.6713 (11) |

Model selection and thresholds follow the original V3 rule (all species, validation only); the rhino numbers above are read off those choices.

## 1. Groups and architecture

| group | role | encoder | position encoding | depth path | params (total) | encoder params | GFLOPs / frame (960x544) |
|---|---|---|---|---|---|---|---|
| Baseline | original RhinoViT V3 (ViT-S/16 + 2D PE, DINO init), retrained under identical conditions | ViT-S/16 | 2D learned (interpolated) | none | 29.17 M | 21.67 M | 221 |
| A_CvT | V3 + CvT-13 encoder, no explicit position encoding, RGB only | CvT-13 | none (conv token embedding / conv projection) | none | 27.12 M | 19.61 M | 250 |
| B_CvT_DepthInput | A + original relative-depth input (RelativeDepthEncoding added to each stage's tokens) | CvT-13 | none (conv token embedding / conv projection) | input | 27.31 M | 19.61 M | 251 |
| C_CvT_DepthAttn | A + depth-aware attention softmax(QK^T s + lambda B_D)V, B_D = f_theta(D_i - D_j) per head | CvT-13 | none (conv token embedding / conv projection) | attn | 27.12 M | 19.61 M | 291 |

Identical in all groups: V3 feature pyramid (strides 8/16/32 from the stride-16 encoder map), dense head, 3-layer region-aware decoder with Hungarian matching, RhinoViT-compatible species head, losses and weights, data, 960x544 letterbox, augmentation, batch 8, 12 x 750 steps, AdamW (encoder 5e-5, rest 2e-4, wd 0.05), 500-step warm-up + cosine, clip 1.0, seed 123, FP16 AMP (GradScaler), selection on DA-val AP50:95, thresholds on validation.
Differences that cannot be held equal: encoder initialisation (Baseline DINO ViT-S/16 self-supervised ImageNet-1k, as in V3; CvT groups supervised ImageNet-1k CvT-13); CvT attention scale dim^-0.5 (original CvT); CvT-13 stochastic depth disabled (V3 uses none); depth parameters (B, C) are new modules and use the head learning rate as V3's depth encoder did.

## 2. Data source and isolation

Audit PASS - see `reports/DATA_ISOLATION_AUDIT.md`: manifests byte-identical to V3, 29234 image files hashed, no split overlap, no data outside WildBox DA split / AP-10K split 1, RTX 4060 blind test set never accessed.

## 3. Checks before training

| check | result | pass |
|---|---|---|
| CvT implementation vs transformers CvtModel (FP32) | rel. error tokens 1.92e-05, CLS 4.03e-06 | True |
| lambda = 0 vs plain attention (FP32) | rel. error 1.31e-05 | True |
| constant depth vs plain (lambda = 1) | rel. error 1.30e-05 | True |
| all depth invalid vs plain (lambda = 1) | rel. error 1.31e-05 | True |
| bias changes the output when depth varies | rel. change 0.144 | True |
| gradients of lambda / a / b / omega | `{"0.0": {"lam": [141.512197, 13], ".a": [0.0, 0], ".b": [0.0, 0], "log_omega": [0.0, 0]}, "0.5": {"lam": [151.420221, 13], ".a": [179.32093, 13], ".b": [34.300605, 13], "log_omega": [67.659318, 13]}}` | True |
| query / key depth alignment (ramp test vs loop) | max error 9.9e-08; grids `[{"depth_grid": [16, 24], "token_grid": [16, 24], "key_depth_grid": [8, 12], "key_token_grid": [8, 12]}, {"depth_grid": [8, 12], "token_grid": [8, 12], "key_depth_grid": [4, 6], "key_token_grid": [4, 6]}, {"depth_grid": [4, 6], "token_grid": [4, 6], "key_depth_grid": [2, 3], "key_token_grid": [2, 3]}]` | True |
| FP16 / BF16 vs FP32 (lambda = 1) | rel. error 8.78e-04 / 6.42e-03, finite | True |
| SDPA backends at stage-1 size (32,640 x 8,160) | `{"flash_plain": true, "flash_depth_aug": true, "efficient_plain": true, "efficient_depth_aug": true}` | True |
| extra memory of the depth bias at stage 1 | 13.6 MB (a materialised bias would need 508 MB) | True |
| forward/backward + over-fit Baseline | train AP50 0.994, grads finite True | True |
| forward/backward + over-fit A_CvT | train AP50 0.979, grads finite True | True |
| forward/backward + over-fit B_CvT_DepthInput | train AP50 0.983, grads finite True | True |
| forward/backward + over-fit C_CvT_DepthAttn | train AP50 1.000, grads finite True | True |

Pre-training estimate (phase 4): total 8.5 h, storage 3.2 GB; per group train h `{"Baseline": 1.67, "A_CvT": 1.87, "B_CvT_DepthInput": 1.98, "C_CvT_DepthAttn": 2.12}`.

## 4. Training

| group | best epoch | DA-val AP50:95 | total train h | s / step | img / s | peak alloc MB | peak reserved MB | skipped FP16 steps | weights MB |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 11 | 0.5631 | 1.28 | 0.471 | 17.6 | 5208 | 5354 | 8 | 111 |
| A_CvT | 11 | 0.6644 | 1.54 | 0.568 | 14.1 | 7082 | 7452 | 7 | 104 |
| B_CvT_DepthInput | 11 | 0.6654 | 1.62 | 0.599 | 13.4 | 7316 | 7438 | 8 | 105 |
| C_CvT_DepthAttn | 11 | 0.6713 | 1.77 | 0.652 | 12.3 | 7617 | 8050 | 8 | 104 |

## 5. Recognition - DA-test (drone, flight days never used for training or selection)

Detection (class-agnostic COCO) and operating point (threshold chosen on validation)

| group | AP50:95 | AP50 | AP75 | AR@100 | Precision | Recall | F1 | FNR | FP / image | species mAP50 | species mAP50:95 | species accuracy (located) | macro F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0.3591 | 0.6885 | 0.3440 | 0.5526 | 0.8294 | 0.5025 | 0.6259 | 0.4975 | 0.441 | 0.5726 | 0.2495 | 0.4652 | 0.4413 |
| A_CvT | 0.5038 | 0.8476 | 0.5451 | 0.6239 | 0.8637 | 0.7802 | 0.8198 | 0.2198 | 0.525 | 0.7444 | 0.3912 | 0.4107 | 0.4313 |
| B_CvT_DepthInput | 0.4963 | 0.8348 | 0.5446 | 0.6232 | 0.8747 | 0.7189 | 0.7892 | 0.2811 | 0.439 | 0.7870 | 0.4319 | 0.4509 | 0.4827 |
| C_CvT_DepthAttn | 0.5023 | 0.8581 | 0.5345 | 0.6256 | 0.8921 | 0.7578 | 0.8194 | 0.2422 | 0.391 | 0.7178 | 0.3966 | 0.4368 | 0.3437 |

Rhinoceros (species-aware: located with IoU >= 0.5 and labelled Rhinoceros, not Unknown)

| group | Precision | Recall | F1 | FNR | TP | FP | FN | AP50 | AP50:95 |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0.8771 | 0.7308 | 0.7973 | 0.2692 | 1406 | 197 | 518 | 0.8405 | 0.5375 |
| A_CvT | 0.9476 | 0.9496 | 0.9486 | 0.0504 | 1827 | 101 | 97 | 0.9505 | 0.6826 |
| B_CvT_DepthInput | 0.9649 | 0.9444 | 0.9546 | 0.0556 | 1817 | 66 | 107 | 0.9517 | 0.6736 |
| C_CvT_DepthAttn | 0.9365 | 0.9428 | 0.9397 | 0.0572 | 1814 | 123 | 110 | 0.9569 | 0.6845 |

Change versus Baseline (absolute, relative)

| group | AP50:95 | AP50 | Recall | Precision | F1 | Rhino recall | Rhino precision | Rhino F1 |
|---|---|---|---|---|---|---|---|---|
| A_CvT | +0.1448 (+40.3%) | +0.1592 (+23.1%) | +0.2777 (+55.3%) | +0.0343 (+4.1%) | +0.1940 (+31.0%) | +0.2188 (+29.9%) | +0.0705 (+8.0%) | +0.1513 (+19.0%) |
| B_CvT_DepthInput | +0.1372 (+38.2%) | +0.1463 (+21.2%) | +0.2164 (+43.1%) | +0.0453 (+5.5%) | +0.1634 (+26.1%) | +0.2136 (+29.2%) | +0.0878 (+10.0%) | +0.1573 (+19.7%) |
| C_CvT_DepthAttn | +0.1432 (+39.9%) | +0.1696 (+24.6%) | +0.2552 (+50.8%) | +0.0627 (+7.6%) | +0.1936 (+30.9%) | +0.2121 (+29.0%) | +0.0594 (+6.8%) | +0.1424 (+17.9%) |

Per-class Precision / Recall / F1

| class | Baseline | A_CvT | B_CvT_DepthInput | C_CvT_DepthAttn |
|---|---|---|---|---|
| Rhinoceros | 0.877 / 0.731 / 0.797 | 0.948 / 0.950 / 0.949 | 0.965 / 0.944 / 0.955 | 0.936 / 0.943 / 0.940 |
| Elephant | 1.000 / 0.014 / 0.028 | 0.980 / 0.029 / 0.057 | 0.969 / 0.018 / 0.036 | 0.990 / 0.030 / 0.058 |
| Zebra | 0.712 / 0.400 / 0.512 | 0.789 / 0.574 / 0.665 | 0.811 / 0.598 / 0.689 | 0.861 / 0.619 / 0.720 |
| Giraffe | 0.833 / 0.909 / 0.870 | 0.600 / 0.409 / 0.486 | 0.579 / 1.000 / 0.733 | 0.000 / 0.000 / 0.000 |
| Antelope | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.001 | 1.000 / 0.000 / 0.001 |

Recall by object size (sqrt(area) px, original frame)

| group | 0-32 | 32-64 | 64-128 | 128-256 | 256-inf |
|---|---|---|---|---|---|
| Baseline | 0.000 (n=104) | 0.087 (n=711) | 0.324 (n=3800) | 0.614 (n=4914) | 0.714 (n=2273) |
| A_CvT | 0.000 (n=104) | 0.186 (n=711) | 0.682 (n=3800) | 0.892 (n=4914) | 0.924 (n=2273) |
| B_CvT_DepthInput | 0.000 (n=104) | 0.103 (n=711) | 0.587 (n=3800) | 0.846 (n=4914) | 0.890 (n=2273) |
| C_CvT_DepthAttn | 0.000 (n=104) | 0.166 (n=711) | 0.679 (n=3800) | 0.859 (n=4914) | 0.890 (n=2273) |

## 5. Recognition - AP-10K split-1 test

Detection (class-agnostic COCO) and operating point (threshold chosen on validation)

| group | AP50:95 | AP50 | AP75 | AR@100 | Precision | Recall | F1 | FNR | FP / image | species mAP50 | species mAP50:95 | species accuracy (located) | macro F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0.4754 | 0.8566 | 0.4861 | 0.6510 | 0.8797 | 0.7692 | 0.8207 | 0.2308 | 0.139 | 0.6841 | 0.3920 | 0.8500 | 0.5196 |
| A_CvT | 0.4916 | 0.8936 | 0.4925 | 0.6659 | 0.9145 | 0.8083 | 0.8581 | 0.1917 | 0.100 | 0.8129 | 0.4643 | 0.9056 | 0.7048 |
| B_CvT_DepthInput | 0.4837 | 0.8944 | 0.4719 | 0.6572 | 0.9309 | 0.7927 | 0.8563 | 0.2073 | 0.078 | 0.8241 | 0.4624 | 0.9320 | 0.7241 |
| C_CvT_DepthAttn | 0.4949 | 0.9007 | 0.4884 | 0.6621 | 0.9224 | 0.8033 | 0.8588 | 0.1967 | 0.089 | 0.8283 | 0.4694 | 0.9211 | 0.7244 |

Rhinoceros (species-aware: located with IoU >= 0.5 and labelled Rhinoceros, not Unknown)

| group | Precision | Recall | F1 | FNR | TP | FP | FN | AP50 | AP50:95 |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0.9565 | 0.3860 | 0.5500 | 0.6140 | 22 | 1 | 35 | 0.7668 | 0.4612 |
| A_CvT | 0.9444 | 0.5965 | 0.7312 | 0.4035 | 34 | 2 | 23 | 0.8899 | 0.5803 |
| B_CvT_DepthInput | 0.9487 | 0.6491 | 0.7708 | 0.3509 | 37 | 2 | 20 | 0.8961 | 0.5844 |
| C_CvT_DepthAttn | 0.9730 | 0.6316 | 0.7660 | 0.3684 | 36 | 1 | 21 | 0.9293 | 0.5847 |

Change versus Baseline (absolute, relative)

| group | AP50:95 | AP50 | Recall | Precision | F1 | Rhino recall | Rhino precision | Rhino F1 |
|---|---|---|---|---|---|---|---|---|
| A_CvT | +0.0162 (+3.4%) | +0.0370 (+4.3%) | +0.0391 (+5.1%) | +0.0348 (+4.0%) | +0.0374 (+4.6%) | +0.2105 (+54.5%) | -0.0121 (-1.3%) | +0.1812 (+32.9%) |
| B_CvT_DepthInput | +0.0083 (+1.8%) | +0.0378 (+4.4%) | +0.0235 (+3.1%) | +0.0512 (+5.8%) | +0.0355 (+4.3%) | +0.2632 (+68.2%) | -0.0078 (-0.8%) | +0.2208 (+40.2%) |
| C_CvT_DepthAttn | +0.0195 (+4.1%) | +0.0441 (+5.1%) | +0.0342 (+4.4%) | +0.0427 (+4.9%) | +0.0380 (+4.6%) | +0.2456 (+63.6%) | +0.0165 (+1.7%) | +0.2160 (+39.3%) |

Per-class Precision / Recall / F1

| class | Baseline | A_CvT | B_CvT_DepthInput | C_CvT_DepthAttn |
|---|---|---|---|---|
| Rhinoceros | 0.957 / 0.386 / 0.550 | 0.944 / 0.596 / 0.731 | 0.949 / 0.649 / 0.771 | 0.973 / 0.632 / 0.766 |
| Elephant | 0.935 / 0.453 / 0.611 | 0.891 / 0.641 / 0.745 | 0.953 / 0.641 / 0.766 | 0.976 / 0.641 / 0.774 |
| Hippopotamus | 0.704 / 0.302 / 0.422 | 0.833 / 0.397 / 0.538 | 0.871 / 0.429 / 0.574 | 0.861 / 0.492 / 0.626 |
| Buffalo | 0.750 / 0.284 / 0.412 | 0.880 / 0.595 / 0.710 | 0.868 / 0.622 / 0.724 | 0.898 / 0.595 / 0.715 |
| Zebra | 0.828 / 0.608 / 0.701 | 0.879 / 0.646 / 0.745 | 0.912 / 0.658 / 0.765 | 0.926 / 0.633 / 0.752 |
| Giraffe | 0.872 / 0.569 / 0.689 | 0.857 / 0.583 / 0.694 | 0.851 / 0.556 / 0.672 | 0.875 / 0.583 / 0.700 |
| Antelope | 0.696 / 0.213 / 0.327 | 0.930 / 0.533 / 0.678 | 0.862 / 0.667 / 0.752 | 0.842 / 0.640 / 0.727 |
| Horse | 0.818 / 0.305 / 0.444 | 0.973 / 0.610 / 0.750 | 1.000 / 0.542 / 0.703 | 0.892 / 0.559 / 0.687 |
| Cattle | 0.692 / 0.141 / 0.234 | 0.882 / 0.469 / 0.612 | 0.872 / 0.531 / 0.660 | 0.868 / 0.516 / 0.647 |
| Other Animal | 0.888 / 0.740 / 0.807 | 0.920 / 0.782 / 0.846 | 0.935 / 0.783 / 0.852 | 0.926 / 0.785 / 0.849 |

Recall by object size (sqrt(area) px, original frame)

| group | 32-64 | 64-128 | 128-256 | 256-inf |
|---|---|---|---|---|
| Baseline | 0.188 (n=16) | 0.414 (n=169) | 0.598 (n=520) | 0.851 (n=1929) |
| A_CvT | 0.250 (n=16) | 0.497 (n=169) | 0.685 (n=520) | 0.874 (n=1929) |
| B_CvT_DepthInput | 0.375 (n=16) | 0.456 (n=169) | 0.677 (n=520) | 0.857 (n=1929) |
| C_CvT_DepthAttn | 0.375 (n=16) | 0.479 (n=169) | 0.687 (n=520) | 0.867 (n=1929) |

## 6. Inference efficiency (RTX 5080 Laptop)

model-only: batch 1, one fixed preprocessed DA-test frame resident on the GPU, 30 warm-up + 200 timed calls (forward + post-processing + species), each synchronised; end-to-end: 100 DA-test 1080p frames, decode -> letterbox -> H2D -> [depth] -> model -> post-processing -> boxes in frame coordinates; FP16 AMP for V1-V5; V0 = OWLv2 FP16 AMP + Depth Anything V2 FP16 + RhinoViT FP32 (deployed profile)

| group | model median / p95 / p99 ms | end-to-end median / p95 / p99 ms | FPS (e2e) | stages median ms | peak alloc MB | peak reserved MB | GFLOPs |
|---|---|---|---|---|---|---|---|
| Baseline | 22.68 / 25.95 / 30.17 | 117.9 / 145.9 / 148.6 | 8.48 | {"decode": 38.5, "preprocess": 51.0, "depth": 0.1, "model_and_postprocess": 28.1, "total": 117.9} | 230 | 258 | 221 |
| A_CvT | 32.70 / 36.81 / 39.99 | 124.8 / 155.2 / 381.0 | 8.01 | {"decode": 38.9, "preprocess": 51.6, "depth": 0.1, "model_and_postprocess": 33.8, "total": 124.8} | 223 | 262 | 250 |
| B_CvT_DepthInput | 29.74 / 35.28 / 38.49 | 166.4 / 194.7 / 197.2 | 6.01 | {"decode": 38.5, "preprocess": 50.4, "depth": 44.2, "model_and_postprocess": 35.0, "total": 166.4} | 363 | 478 | 251 |
| C_CvT_DepthAttn | 40.15 / 43.16 / 43.98 | 175.7 / 330.9 / 659.5 | 5.69 | {"decode": 38.6, "preprocess": 50.5, "depth": 44.9, "model_and_postprocess": 42.5, "total": 175.7} | 366 | 484 | 291 |
| V0 | - / - / - | 423.8 / 719.1 / 1030.5 | 2.36 | {"decode": 38.5, "owlv2": 318.8, "depth": 36.9, "rhinovit_crops_and_model": 26.4, "total": 423.8} | 1755 | 2360 | - |

End-to-end for B and C includes Depth Anything V2 (stage 'depth') and, for C, the depth-bias features inside every attention call.

## 7. Depth ablation at inference (trained B and C; thresholds unchanged)

zero = depth path switched off (C: lambda x 0; B: no depth encoding); const = depth replaced by a constant; shuffle = depth map of another frame in the batch

| model / ablation | DA-val AP50:95 | DA-test AP50:95 | DA-test AP50 | DA-test recall | DA-test precision | DA-test rhino recall | DA-test rhino F1 |
|---|---|---|---|---|---|---|---|
| B_CvT_DepthInput|none | 0.6655 | 0.4962 | 0.8348 | 0.7195 | 0.8748 | 0.9449 | 0.9548 |
| B_CvT_DepthInput|zero | 0.6698 | 0.4957 | 0.8345 | 0.7223 | 0.8705 | 0.9485 | 0.9535 |
| B_CvT_DepthInput|const | 0.6689 | 0.4916 | 0.8332 | 0.7237 | 0.8693 | 0.9491 | 0.9550 |
| B_CvT_DepthInput|shuffle | 0.6657 | 0.4957 | 0.8344 | 0.7190 | 0.8749 | 0.9459 | 0.9554 |
| C_CvT_DepthAttn|none | 0.6713 | 0.5023 | 0.8581 | 0.7578 | 0.8921 | 0.9428 | 0.9397 |
| C_CvT_DepthAttn|zero | 0.6715 | 0.5016 | 0.8579 | 0.7571 | 0.8926 | 0.9428 | 0.9389 |
| C_CvT_DepthAttn|const | 0.6716 | 0.5017 | 0.8579 | 0.7567 | 0.8928 | 0.9428 | 0.9389 |
| C_CvT_DepthAttn|shuffle | 0.6710 | 0.5023 | 0.8581 | 0.7584 | 0.8918 | 0.9423 | 0.9386 |

Learned depth-aware attention (C): lambda per layer and per-head range of the added logit for |D_i - D_j| <= 0.5

| stage | layer | lambda | max / mean range over heads |
|---|---|---|---|
| 1 | 1 | +0.0734 | 0.099 / 0.099 |
| 2 | 1 | -0.0002 | 0.000 / 0.000 |
| 2 | 2 | +0.1067 | 0.201 / 0.164 |
| 3 | 1 | +0.0429 | 0.060 / 0.044 |
| 3 | 2 | +0.0921 | 0.180 / 0.107 |
| 3 | 3 | -0.1182 | 0.229 / 0.141 |
| 3 | 4 | -0.0999 | 0.153 / 0.122 |
| 3 | 5 | +0.0547 | 0.068 / 0.048 |
| 3 | 6 | +0.0050 | 0.006 / 0.005 |
| 3 | 7 | -0.0090 | 0.012 / 0.010 |
| 3 | 8 | -0.0274 | 0.035 / 0.029 |
| 3 | 9 | -0.0151 | 0.022 / 0.016 |
| 3 | 10 | +0.0377 | 0.046 / 0.041 |

## 8. Figures

![fig1_training_curves.png](../figures/fig1_training_curves.png)
![fig2_confusion_A_CvT.png](../figures/fig2_confusion_A_CvT.png)
![fig2_confusion_B_CvT_DepthInput.png](../figures/fig2_confusion_B_CvT_DepthInput.png)
![fig2_confusion_Baseline.png](../figures/fig2_confusion_Baseline.png)
![fig2_confusion_C_CvT_DepthAttn.png](../figures/fig2_confusion_C_CvT_DepthAttn.png)
![fig3_per_class_f1.png](../figures/fig3_per_class_f1.png)
![fig4_learned_depth_bias.png](../figures/fig4_learned_depth_bias.png)

## 9. Reproduce

```bash
# inside the project's Docker Compose service `vit`, working directory = project root
python "RhinoViT V3-CvT-D.py" --mode all          # verify -> smoke -> estimate -> depth cache -> train -> eval -> ablate -> bench -> analyse
python "RhinoViT V3-CvT-D.py" --mode train --exp C_CvT_DepthAttn
python "RhinoViT V3-CvT-D.py" --mode eval --exp C_CvT_DepthAttn
python "RhinoViT V3-CvT-D.py" --mode analyse
```
