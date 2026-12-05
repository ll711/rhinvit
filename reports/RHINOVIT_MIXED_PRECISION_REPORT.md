# RhinoViT — Mixed Precision Training and Inference Deployment

Generated 2026-11-24T20:45:08 by `run_mixed_precision.py --mode report` from the result files under `results/mixed_precision/` (all numbers measured; none edited).
<!-- ANALYSIS START -->
## 结论摘要（RTX 5080 Laptop 16 GB，本轮全部为实测）

- **精度不变**：FP32、FP16 AMP、BF16 AMP 三种训练精度下，Model E 与 Model D 的验证 F1、近距离测试、无人机零样本测试和 PCK 差异都在种子间波动范围内（每种 3 个种子）。
- **训练资源大幅下降**：AMP 训练的峰值显存从 3.50 GB 降到 2.37 GB（−32%）；纯 GPU 训练步提速 2.7×（176.5 → 64.5 ms/step，batch 64）；端到端训练吞吐提高 1.8–1.95×（受数据加载限制）；单次训练能耗从约 32.5 kJ 降到 13.1–14.3 kJ（−56% 至 −59%）。
- **数值稳定**：FP16 运行只在第 1–5 步跳过 3–4 次更新（GradScaler 从 65536 回退到 4096/8192 的正常校准），之后没有溢出，全程没有非有限 loss，也没有非有限更新。
- **推理**：同一冻结权重下，FP16（AMP 或 FP16 权重）与 FP32 的概率最大差 ≤ 0.018，BF16 为 ≤ 0.057；FP16 的偏差小 3–8 倍（平均差约小 6–7 倍）。batch ≥ 8 时 FP16 推理比 FP32 快 2.4–3.7×；batch 1 时 AMP 反而比 FP32 慢（3.9 ms vs 3.2 ms）。
- **完整流水线**：精度对端到端准确率没有影响（Rhino AP50 在 7 种配置下均为 0.976）。全 FP32 为 2.30 FPS，完整混合精度为 3.11 FPS；峰值显存从 4.6 GB 降到 2.3 GB。**OWLv2 仍然是瓶颈**（占每帧时间约 80%），其中约一半是 CPU 端的 HF 预处理（约 147 ms/帧），而不是 GPU 计算。
- **部署**：预先登记的规则选出 `P0_E_fp32_s123`；它的 FP16 权重没有通过预先登记的一致性门槛（在 1527 个验证样本中有 2 个 Unknown 判定在阈值附近翻转，一致率 0.99869 < 0.999）。按规则，FP16 权重不作为推荐部署模型发布，部署目录推荐使用 FP32 权重。

## FP32 Baseline
P0（E）和 P3（D）是真正的 FP32 基线：所有模式都关闭 TF32（matmul 与 cuDNN），`float32_matmul_precision = highest`。协议与第二轮完全一致（同一数据划分、V1 初始化、cross-view 增强、AdamW、学习率、batch 64、2+10 epoch、按验证集 F1 选模型、姿态损失权重 100）。三个种子的均值：E 的验证 F1 为 0.9176 ± 0.0056，D 为 0.9513 ± 0.0057；每次训练耗时 397 s（E）和 367 s（D）。基准测试中另外列出了 TF32 一行，它不属于四种必测模式，只作参考。

## FP16 Mixed Precision Training
P1（E）和 P4（D）：FP32 主权重 + `torch.autocast(float16)` + `torch.amp.GradScaler`，顺序为 scale → backward → `unscale_` → `clip_grad_norm_(1.0)` → `scaler.step` → `update`；优化器状态保持 FP32。没有把整个模型转换成 FP16。LayerNorm、softmax 和 loss 沿用 AMP 默认策略（自动在 FP32 中计算），没有手动修改模型。数值敏感的部分本来就在 FP32 中运行：model.py 的深度池化与归一化、物种注意力池化的 softmax（`.float()`）、CE loss 与姿态 MSE（`.float()`）、细类到粗类的概率聚合（FP32 softmax 后在 NumPy 中求和）。梯度存放在 FP32 主权重上，所以裁剪时的梯度范数也在 FP32 中计算。验证 F1：E 为 0.9175 ± 0.0041，D 为 0.9543 ± 0.0061。

## BF16 Mixed Precision Training
P2（E）和 P5（D）：FP32 主权重 + `torch.autocast(bfloat16)`，不使用 scaler，即第二轮原有的训练方式。验证 F1：E 为 0.9171 ± 0.0054，D 为 0.9514 ± 0.0067。用本脚本按同样方式重跑后，6 个运行与第二轮原始 BF16 运行的验证 F1 差异全部在 ±0.005 以内（最大为 D seed 2026：0.9498 → 0.9455），见第 1 节的对照表。结果不是逐位相同，原因是 cuDNN benchmark 的算法选择不确定，且本轮关闭了 cuDNN TF32。

## Training Loss Comparison
图 1 和图 2 显示：在同一种子下，三种精度的训练损失、验证损失和验证 F1 曲线几乎重合。FP16 只在前几步略高，因为前 3–4 步被 scaler 跳过。最佳 epoch：P0/P1/P2 为 10.0/10.0/10.3，P3/P4/P5 为 9.3/8.0/8.0。完整的逐步日志（loss、分类损失、姿态损失、梯度范数、loss scale、是否跳过、学习率）在 `runs/mixed_precision/<run>/steps.csv`。

## Recognition Performance Comparison
（第 2 节为 3 个种子的均值 ± 标准差，每个 checkpoint 都用其训练精度推理。）
- Model E（P0 / P1 / P2）：近距离测试粗类平衡准确率 0.972 / 0.976 / 0.972，细类 F1 0.921 / 0.922 / 0.921，PCK@0.1 均为 0.588；无人机零样本粗类平衡准确率 0.949 / 0.948 / 0.948，犀牛召回 0.881 / 0.881 / 0.877，犀牛精确率 0.986 / 0.986 / 0.987，Unknown 拒识率 0.146 / 0.147 / 0.149，把 Unknown 计为漏检后的犀牛召回 0.772 / 0.772 / 0.764。三种精度没有可辨别的差异。
- Model D（P3 / P4 / P5）：近距离测试几乎相同（粗类平衡准确率 0.982 / 0.983 / 0.982，PCK@0.1 0.667 / 0.664 / 0.662）。无人机犀牛召回为 0.575 ± 0.026 / 0.621 ± 0.029 / 0.585 ± 0.005，P4 在 3 个种子上都高于 P3（+0.05、+0.03、+0.06）。**这一差异不解释为 FP16 提升了跨视角泛化**：只有 3 个种子；无人机测试集不参与任何选择；Model D 的无人机召回本来就对训练轨迹敏感（第二轮为 0.580 ± 0.008）；FP16 的舍入改变了优化轨迹，但效应方向缺乏机理支持。
- 跨视角泛化：Model E 的无人机零样本优势在每种训练精度下都保持不变（召回 0.88 vs D 的 0.58–0.62）。

## Numerical Stability
- 预先登记的稳定性门槛（权重有限、没有非有限更新、跳过步 ≤ 1%、验证 F1 比同模型同种子的 FP32 下降不超过 0.02）：seed 123 的 6 个配置全部通过，之后才运行 seed 42 和 2026。
- FP16：18 个训练中的 6 个 FP16 运行各有 3–4 次跳过，全部发生在第 1–5 步（初始 scale 65536 → 4096/8192），占 1500 步的 ≤ 0.27%；最小 loss scale 为 4096。之后没有溢出（growth interval 2000 大于 1500 步，所以 scale 没有再回升）。全部 18 个运行都没有非有限 loss；FP32 和 BF16 运行没有跳过步。
- 推理（冻结的 r2_E_s123 / r2_D_s123，阈值固定）：FP16 AMP 与 FP16 权重相对 FP32 的逻辑值最大误差 ≤ 0.046，概率平均差 4×10⁻⁵–1.1×10⁻⁴，概率最大差 ≤ 0.018；近距离测试没有 top-1 翻转；无人机 12,278 个样本中 4–7 个翻转，全部是参考 margin ≤ 0.05 的近似平局；关键点平均偏差 0.04–0.08 px。BF16 的偏差明显更大：逻辑值最大误差 0.09–0.15，概率平均差 2.6×10⁻⁴–6.5×10⁻⁴，概率最大差 0.023–0.057，无人机 24–44 个翻转，关键点 0.26–0.59 px。各项指标在小数点后 3 位基本一致。
- **运行间可重复性**（部署包自检：在同一块 RTX 5080 上，用解压后的部署包重跑同一冻结权重的 close_val 推理）：FP32、FP16 AMP、FP16 权重的结果与参考**逐位相同**（max |Δp| = 0）。BF16 AMP 不可重复：两次运行之间 max |Δp| 为 0.014–0.035，Unknown 一致率 0.997–0.999。Smoke Test 中 BF16 重新评估与第二轮保存的概率相差 0.014 / 0.035，数量级相同，说明那个差异来自 BF16 推理本身在运行间不确定，而不是设置不同。这也是推理优先用 FP16 的又一个理由。
- FP16 权重的 dtype 检查：全部 22,878,494 个参数都是 float16；buffer `f2c` 保持 int64；`frequencies` 是 float16，但在 model.py 中会转回 FP32 参与计算；深度输入保持 FP32。没有出现 NaN/Inf，也没有修改模型代码。

## GPU Memory Reduction
- 训练（实际运行峰值，3 个种子均值）：已分配 3496 → 2369 MB（FP16）/ 2370 MB（BF16），−32%；保留 4166 → 2839 / 2962 MB。纯训练步基准：E 为 3586 → 2383 / 2385 MB。
- 推理（只有 RhinoViT）：batch 64 时 FP32 为 437 MB，AMP 为 471 MB（AMP 保留 FP32 权重并额外缓存 FP16 副本，所以略高），FP16 权重为 358 MB；batch 1 时都约为 200 MB。FP16 权重在 GPU 上占 43.6 MB，FP32 为 87.3 MB。
- 完整流水线：峰值已分配从 4581 MB（全 FP32）降到 2350 MB（完整混合精度）/ 2285 MB（FP16 部署）。主要来自 Depth Anything V2 的 FP16：仅深度用 FP16（C3）就降到 2650 MB。所有配置都远低于 RTX 4060 的 8 GB。

## Training Speed Comparison
- 端到端训练（含数据加载，3 种子均值）：E 为 308 → 551（FP16）/ 581（BF16）img/s，每次训练 397 → 255 / 239 s；D 为 317 → 594 / 617 img/s，367 → 231 / 227 s。18 个训练共用 1.43 h。
- 只计 GPU 的训练步（batch 64，中位数）：FP32 176.5 ms，FP16 64.5 ms，BF16 64.8 ms（E），即 2.7×；D 为 177.3 / 64.2 / 60.4 ms。
- 端到端加速（约 1.9×）低于纯 GPU 加速（约 2.7×）：用 AMP 后，8 个 DataLoader worker 的 JPEG 解码和增强成为瓶颈。
- 能耗：每次训练的 GPU 能耗为 32.6 → 14.3 / 13.5 kJ（E），平均功率 104.5 → 79.5 / 80.1 W（nvidia-smi 采样，见局限）。

## Inference Speed Comparison
RhinoViT 前向（Model E，中位延迟，5 轮交错测量；Model D 结构相同，结果一致）：

| batch | FP32 | FP16 AMP | BF16 AMP | FP16 权重 | (TF32) |
|---|---|---|---|---|---|
| 1 | 3.20 ms (312 img/s) | 3.88 ms (258) | 3.81 ms (263) | **2.59 ms (386)** | 2.44 ms (409) |
| 8 | 10.12 ms (790) | 4.22 ms (1896) | 4.36 ms (1834) | **3.58 ms (2237)** | 5.85 ms (1369) |
| 16 | 17.75 ms (901) | 6.73 ms (2376) | 6.39 ms (2505) | **5.57 ms (2870)** | 9.67 ms (1655) |
| 32 | 34.32 ms (932) | 11.25 ms (2845) | 11.25 ms (2844) | **9.44 ms (3389)** | 19.35 ms (1654) |
| 64 | 70.33 ms (910) | 21.96 ms (2914) | 21.66 ms (2954) | **19.02 ms (3364)** | 39.25 ms (1631) |

- batch ≥ 8：FP16/BF16 AMP 比 FP32 快 2.3–3.3×，FP16 权重快 2.8–3.7×；FP16 与 BF16 的速度相同。
- batch 1：AMP 比 FP32 **更慢**（每次调用都要做权重转换，GPU 负载极低，开销以 kernel launch 为主）；FP16 权重和 TF32 最快。这说明混合精度不一定比 FP32 快。
- 模型规模：22.88 M 参数，每张图 9.99 GFLOPs（物种头 + 姿态头）。p95 延迟和轮间 CV 有少数离群值，来自笔记本和容器的系统干扰，因此结论基于中位数。

## Model File Size
- 只含权重：FP32 state_dict 87.3 MiB；FP16 43.7 MiB（−50%）。部署文件 `rhinovit_fp32.pth` 为 91,581,195 B（含元数据）。
- 训练 checkpoint：`best.pth` = FP32 主权重 + 元数据（不含优化器）91.6 MB；`last.pth` = 权重 + AdamW 状态（只有可训练的后 4 个 block 和各个头）+ 调度器 + GradScaler + RNG，158.2 MB。混合精度训练出的 checkpoint 同样保存 FP32 主权重，大小与 FP32 训练相同。

## End-to-end Pipeline Performance
- 准确率（1673 帧，5981 个 GT 框；第二轮原报告使用 1365 帧，帧集不同，不能直接比较）：OWLv2 FP16 AMP 与 FP32 的类别无关 mAP50 分别为 0.921 / 0.921，mAP50-95 0.723 / 0.723，0.2 阈值下 P / R 为 0.922 / 0.811 与 0.923 / 0.809。在 0.2 阈值上有 5234 个框互相匹配（平均 IoU 0.992），只出现在 FP32 的 8 个，只出现在 FP16 的 24 个。深度图 FP16 与 FP32 的平均绝对差为 0.00023（归一化深度）。7 种配置的 Rhino AP50 都是 0.976（AP50-95 为 0.824），平均物种 AP50 为 0.891–0.892。**端到端准确率不受精度影响。**
- 速度（60 帧连续 1080p 帧，中位数）：全 FP32 2.30 FPS（435 ms/帧）→ 只把 RhinoViT 换成 FP16：2.27 FPS（没有收益，RhinoViT 每帧只要 8–9 ms）→ 检测器 FP16：2.49 → 深度 FP16：2.80 → 完整混合精度 3.11 FPS（322 ms）；第二轮原配置 3.14 FPS，FP16 部署配置 3.07 FPS。
- **OWLv2 仍然是瓶颈**：全 FP32 时占每帧 65%，混合精度时占 79–80%。其中 HF `Owlv2Processor` 在 CPU 上做 resize/pad 约 146–155 ms，比 GPU 前向（FP32 137 ms，FP16 104 ms）还长，而且不受精度影响。Depth Anything V2 从 116 ms（FP32）降到 29–31 ms（FP16，约 3.7–4.0×），是精度收益最大的模块。
- 每帧能耗（第二遍测量，同一组帧）：36.5 J（全 FP32）→ 20.1 J（完整混合精度）→ 19.7 J（FP16 部署）。

## Deployment Recommendations
1. **训练**：在 5080（以及支持 BF16/FP16 的 Ada 架构 4060）上使用 AMP。BF16 不需要 scaler，速度与 FP16 相同；FP16 需要 GradScaler（只有开头 3–4 步被跳过）。二者精度与 FP32 无差异，显存减少 32%，能耗减少约 57%。要获得完整的 2.7× 加速，需要同时改善数据加载（增加 worker 或预解码缓存），这一项本轮没有改动。
2. **RhinoViT 推理**：batch ≥ 8 用 FP16（AMP 或 FP16 权重）；batch 1 时 AMP 没有收益。推理优先选 FP16 而不是 BF16，因为 FP16 与 FP32 的偏差小 3–8 倍，而且 FP16 在同一 GPU 上运行间逐位可重复，BF16 不可重复。
3. **本轮冻结的部署**：`deployments/rhinovit_amp/` 按预先登记的规则使用 `P0_E_fp32_s123` 的 **FP32 权重**（自检 PASS）。它的 FP16 权重以 2 个近阈值 Unknown 翻转未通过门槛，因此没有发布；FP32 仍是高精度参考和回退方案。不能事后改用其他通过门槛的 checkpoint，因为门槛用到了测试集。若下一阶段需要 FP16 权重，应先预先登记门槛的统计口径（例如按非平局样本计算翻转），再单独运行。
4. **流水线**：深度模型用 FP16（约 3.7–4× 加速，节省约 1.9 GB 峰值显存），OWLv2 用 FP16 AMP（GPU 前向 −24%）。下一步的速度瓶颈在 OWLv2 的 CPU 预处理（可改为在 GPU 上 resize/pad），而不在精度。完整混合精度流水线峰值显存约 2.3 GB（保留 3.0 GB），可以放进 RTX 4060 Laptop 8 GB。

## Limitations
- 测试集在前几轮已经使用过；本轮属于精度与部署复测，不是新的独立泛化验证。每种配置只有 3 个种子，小于种子间波动的差异不作解释。
- 容器内没有 NVML，功率和能耗通过 `nvidia-smi` 轮询估算（平均功率 × 时间），只是近似。batch ≤ 8 的短测试受轮询进程干扰，那里的 W 与 mJ/图不可靠；训练能耗也包含数据加载时 GPU 的空闲功耗。
- 笔记本 GPU 的频率和功耗是动态的（强制功耗上限 112 W），运行在 Windows + Docker 上，延迟尾部（p95）和均值受系统干扰影响，所以结论使用中位数。第一次推理基准（在计时过程中同时做功率采样）不可靠，已作废，文件保留在 `results/mixed_precision/benchmark/superseded/`，不用于结论。
- 流水线速度只测了一次 60 帧；不同配置之间相差约 0.1 FPS 时不可区分。流水线中各模型权重显存的增量，只有第一个配置的值有效（见第 6 节）。
- CPU 内存：主进程 RSS 约 8.7 GB（数据集缓存在内存中）；“包含 worker”的值是 RSS 简单相加，重复计算了共享页，偏高。
- 重新创建的容器缺少 `pycocotools`，脚本按 `requirements.txt` 中声明的版本（2.0.11）重新安装，没有改动其他环境。第一次流水线准确率测试因此中断，已完整重跑。
- FP16 部署门槛按全部样本计算 0.999 的一致率，在 1527 个验证样本上 2 次翻转就不通过；18 个新 checkpoint 中有 4 个不通过，原因都是近阈值或近平局的翻转。门槛是预先固定的，本轮没有放宽。
- 没有进行 INT8 量化、知识蒸馏、TensorRT 或 ONNX 转换，没有引入 LNN 或 Temporal Transformer，也没有在 RTX 4060 上测试。
<!-- ANALYSIS END -->


## 0. Environment

| Item | Value |
|---|---|
| gpu | `NVIDIA GeForce RTX 5080 Laptop GPU` |
| gpu_capability | `12.0` |
| gpu_total_memory_MB | `16275.4375` |
| torch | `2.11.0+cu128` |
| cuda_runtime | `12.8` |
| cudnn | `91900` |
| python | `3.12.3` |
| tf32 | `{"matmul.allow_tf32": false, "cudnn.allow_tf32": false}` |
| float32_matmul_precision | `highest` |
| sdpa_enabled_flags | `{"flash": true, "mem_efficient": true, "math": true, "cudnn": true}` |
| sdpa_usable_backends_for_model_shape | `{"fp32": ["EFFICIENT_ATTENTION", "MATH"], "fp16": ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"], "bf16": ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"]}` |
| nvidia_smi | `{"name": "NVIDIA GeForce RTX 5080 Laptop GPU", "driver_version": "617.42", "power.limit": "[N/A]", "power.default_limit": "80.00 W", "power.max_limit": "175.00 W", "enforced.power.limit": "115.00 W", "clocks.max.sm": "3090 MHz", "clocks.max.mem": "14001 MHz", "pstate": "P2"}` |
| power_backend | `nvidia-smi` |

## 1. Training runs (FP32 baseline, FP16 AMP, BF16 AMP)

Round-2 protocol for every run; every run starts from the same V1 weights; model selection and the Unknown threshold use VALIDATION in the run's own precision.

| Run | val F1 (best) | best ep | τ | skipped steps | min loss scale | time (s) | img/s | peak alloc (MB) | peak reserved (MB) | CPU RSS incl. workers (MB) | GPU W | energy (kJ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0_E_fp32_s123 | 0.9228 | 11 | 0.6257 | 0 | - | 425 | 298 | 3496 | 4182 | 40399 | 102.3 | 33.1 |
| P0_E_fp32_s2026 | 0.9116 | 10 | 0.6314 | 0 | - | 380 | 316 | 3496 | 4192 | 40407 | 105.4 | 32.1 |
| P0_E_fp32_s42 | 0.9184 | 9 | 0.6063 | 0 | - | 387 | 311 | 3496 | 4124 | 40405 | 105.7 | 32.7 |
| P1_E_amp_fp16_s123 | 0.9211 | 11 | 0.6354 | 4 | 4096 | 229 | 637 | 2369 | 2814 | 40402 | 85.0 | 13.0 |
| P1_E_amp_fp16_s2026 | 0.9131 | 10 | 0.6290 | 3 | 8192 | 254 | 544 | 2368 | 2848 | 40407 | 80.2 | 14.6 |
| P1_E_amp_fp16_s42 | 0.9184 | 9 | 0.6043 | 3 | 8192 | 283 | 471 | 2369 | 2856 | 40426 | 73.3 | 15.2 |
| P2_E_amp_bf16_s123 | 0.9218 | 11 | 0.6314 | 0 | - | 228 | 585 | 2371 | 2948 | 40463 | 79.8 | 13.4 |
| P2_E_amp_bf16_s2026 | 0.9112 | 11 | 0.6332 | 0 | - | 243 | 549 | 2369 | 2972 | 40429 | 78.7 | 13.9 |
| P2_E_amp_bf16_s42 | 0.9184 | 9 | 0.6050 | 0 | - | 244 | 610 | 2370 | 2966 | 40406 | 81.7 | 13.2 |
| P3_D_fp32_s123 | 0.9574 | 10 | 0.8197 | 0 | - | 365 | 319 | 3495 | 4116 | 40373 | 107.3 | 32.3 |
| P3_D_fp32_s2026 | 0.9462 | 8 | 0.8201 | 0 | - | 364 | 319 | 3497 | 4126 | 40379 | 106.0 | 31.9 |
| P3_D_fp32_s42 | 0.9502 | 10 | 0.8256 | 0 | - | 374 | 312 | 3495 | 4208 | 40376 | 104.7 | 32.3 |
| P4_D_amp_fp16_s123 | 0.9613 | 9 | 0.8062 | 4 | 4096 | 240 | 555 | 2368 | 2840 | 40415 | 79.3 | 13.9 |
| P4_D_amp_fp16_s2026 | 0.9498 | 8 | 0.8109 | 3 | 8192 | 215 | 643 | 2367 | 2836 | 40419 | 88.1 | 13.3 |
| P4_D_amp_fp16_s42 | 0.9518 | 7 | 0.7856 | 4 | 4096 | 237 | 584 | 2367 | 2834 | 40437 | 82.5 | 13.8 |
| P5_D_amp_bf16_s123 | 0.9587 | 7 | 0.7824 | 0 | - | 228 | 651 | 2371 | 2942 | 40394 | 84.0 | 12.6 |
| P5_D_amp_bf16_s2026 | 0.9455 | 8 | 0.8146 | 0 | - | 208 | 641 | 2371 | 2964 | 40379 | 85.5 | 12.9 |
| P5_D_amp_bf16_s42 | 0.9500 | 9 | 0.8193 | 0 | - | 244 | 559 | 2368 | 2958 | 40417 | 79.1 | 13.9 |

Round-2 originals (scripts/crossview/train_species.py, BF16 autocast) for comparison with P2 / P5 (same protocol re-run here):

| Round-2 run | val F1 (best) | τ | new run, same model / seed, BF16 | val F1 | τ |
|---|---|---|---|---|---|
| r2_E_s123 | 0.9213 | 0.6168 | P2_E_amp_bf16_s123 | 0.9218 | 0.6314 |
| r2_E_s42 | 0.9186 | 0.6061 | P2_E_amp_bf16_s42 | 0.9184 | 0.6050 |
| r2_E_s2026 | 0.9097 | 0.6315 | P2_E_amp_bf16_s2026 | 0.9112 | 0.6332 |
| r2_D_s123 | 0.9587 | 0.7787 | P5_D_amp_bf16_s123 | 0.9587 | 0.7824 |
| r2_D_s42 | 0.9503 | 0.8183 | P5_D_amp_bf16_s42 | 0.9500 | 0.8193 |
| r2_D_s2026 | 0.9498 | 0.8182 | P5_D_amp_bf16_s2026 | 0.9455 | 0.8146 |

Numerical-stability gate after seed 123 (pre-registered; seeds 42 / 2026 were run only for configurations that passed):

| Exp | run | checks | pass |
|---|---|---|---|
| P0 | P0_E_fp32_s123 | `{"best_weights_finite": true, "no_nonfinite_update": true, "skipped_fraction_ok": true, "val_f1_within_tolerance_of_fp32": true}` | True |
| P1 | P1_E_amp_fp16_s123 | `{"best_weights_finite": true, "no_nonfinite_update": true, "skipped_fraction_ok": true, "val_f1_within_tolerance_of_fp32": true}` | True |
| P2 | P2_E_amp_bf16_s123 | `{"best_weights_finite": true, "no_nonfinite_update": true, "skipped_fraction_ok": true, "val_f1_within_tolerance_of_fp32": true}` | True |
| P3 | P3_D_fp32_s123 | `{"best_weights_finite": true, "no_nonfinite_update": true, "skipped_fraction_ok": true, "val_f1_within_tolerance_of_fp32": true}` | True |
| P4 | P4_D_amp_fp16_s123 | `{"best_weights_finite": true, "no_nonfinite_update": true, "skipped_fraction_ok": true, "val_f1_within_tolerance_of_fp32": true}` | True |
| P5 | P5_D_amp_bf16_s123 | `{"best_weights_finite": true, "no_nonfinite_update": true, "skipped_fraction_ok": true, "val_f1_within_tolerance_of_fp32": true}` | True |

## 2. Recognition by training precision (mean ± sd over seeds; each checkpoint evaluated in its own training precision)

| Exp | model | precision | n | val F1 | close coarse bal.acc | close fine F1 | close PCK@0.1 | drone coarse bal.acc | drone rhino recall | drone rhino precision | drone Unknown rate | drone rhino recall (Unknown = miss) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | E | fp32 | 3 | 0.9176 ± 0.0056 | 0.9719 ± 0.0123 | 0.9208 ± 0.0066 | 0.5880 ± 0.0029 | 0.9485 ± 0.0155 | 0.8807 ± 0.0409 | 0.9855 ± 0.0019 | 0.1463 ± 0.0175 | 0.7720 ± 0.0467 |
| P1 | E | amp_fp16 | 3 | 0.9175 ± 0.0041 | 0.9764 ± 0.0029 | 0.9219 ± 0.0076 | 0.5879 ± 0.0010 | 0.9484 ± 0.0156 | 0.8808 ± 0.0410 | 0.9859 ± 0.0022 | 0.1473 ± 0.0206 | 0.7721 ± 0.0513 |
| P2 | E | amp_bf16 | 3 | 0.9171 ± 0.0054 | 0.9722 ± 0.0075 | 0.9209 ± 0.0055 | 0.5878 ± 0.0028 | 0.9475 ± 0.0145 | 0.8769 ± 0.0373 | 0.9866 ± 0.0019 | 0.1492 ± 0.0155 | 0.7639 ± 0.0359 |
| P3 | D | fp32 | 3 | 0.9513 ± 0.0057 | 0.9823 ± 0.0033 | 0.9556 ± 0.0055 | 0.6665 ± 0.0017 | 0.8458 ± 0.0082 | 0.5750 ± 0.0263 | 1.0000 ± 0.0000 | 0.4050 ± 0.0353 | 0.2699 ± 0.0402 |
| P4 | D | amp_fp16 | 3 | 0.9543 ± 0.0061 | 0.9832 ± 0.0029 | 0.9522 ± 0.0036 | 0.6637 ± 0.0064 | 0.8596 ± 0.0097 | 0.6211 ± 0.0289 | 0.9997 ± 0.0000 | 0.3707 ± 0.0173 | 0.3211 ± 0.0107 |
| P5 | D | amp_bf16 | 3 | 0.9514 ± 0.0067 | 0.9822 ± 0.0021 | 0.9563 ± 0.0049 | 0.6622 ± 0.0047 | 0.8495 ± 0.0010 | 0.5851 ± 0.0054 | 0.9998 ± 0.0002 | 0.3904 ± 0.0366 | 0.2945 ± 0.0593 |

## 3. Inference precision on the same frozen checkpoint

### r2_E_s123 (τ = 0.6168, fixed)

| split | precision | coarse bal.acc | fine F1 | rhino recall | rhino precision | Unknown rate | rhino recall (Unknown = miss) | PCK@0.1 | top-1 agree vs FP32 | max abs logit err | mean / max abs dp | Unknown agree | kp err px (mean / p95) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| close_val | fp32 | 0.9913 | 0.9213 | 1.0000 | 0.9630 | 0.0675 | 0.9615 | 0.5707 | - | - | - / - | - | - / - |
| close_val | amp_fp16 | 0.9913 | 0.9213 | 1.0000 | 0.9630 | 0.0675 | 0.9615 | 0.5709 | 1.00000 | 0.0141 | 0.000050 / 0.0034 | 1.00000 | 0.106 / 0.000 |
| close_val | amp_bf16 | 0.9913 | 0.9213 | 1.0000 | 0.9630 | 0.0681 | 0.9615 | 0.5704 | 1.00000 | 0.0941 | 0.000340 / 0.0357 | 0.99673 | 0.586 / 2.000 |
| close_val | fp16_deploy | 0.9913 | 0.9213 | 1.0000 | 0.9630 | 0.0675 | 0.9615 | 0.5703 | 1.00000 | 0.0129 | 0.000052 / 0.0030 | 1.00000 | 0.118 / 0.000 |
| close_test | fp32 | 0.9786 | 0.9177 | 0.9825 | 0.9492 | 0.0714 | 0.9298 | 0.5858 | - | - | - / - | - | - / - |
| close_test | amp_fp16 | 0.9786 | 0.9177 | 0.9825 | 0.9492 | 0.0714 | 0.9298 | 0.5859 | 1.00000 | 0.0239 | 0.000053 / 0.0092 | 1.00000 | 0.071 / 0.000 |
| close_test | amp_bf16 | 0.9786 | 0.9181 | 0.9825 | 0.9492 | 0.0717 | 0.9298 | 0.5862 | 0.99967 | 0.0985 | 0.000337 / 0.0359 | 0.99902 | 0.589 / 2.000 |
| close_test | fp16_deploy | 0.9786 | 0.9177 | 0.9825 | 0.9492 | 0.0714 | 0.9298 | 0.5858 | 1.00000 | 0.0239 | 0.000054 / 0.0093 | 1.00000 | 0.075 / 0.000 |
| drone_test | fp32 | 0.9568 | 0.9596 | 0.9051 | 0.9861 | 0.1406 | 0.8094 | - | - | - | - / - | - | - / - |
| drone_test | amp_fp16 | 0.9568 | 0.9595 | 0.9051 | 0.9861 | 0.1409 | 0.8087 | - | 0.99967 | 0.0228 | 0.000090 / 0.0056 | 0.99935 | 0.036 / 0.000 |
| drone_test | amp_bf16 | 0.9569 | 0.9594 | 0.9058 | 0.9859 | 0.1395 | 0.8128 | - | 0.99805 | 0.1367 | 0.000535 / 0.0312 | 0.99633 | 0.264 / 2.000 |
| drone_test | fp16_deploy | 0.9566 | 0.9596 | 0.9047 | 0.9861 | 0.1409 | 0.8085 | - | 0.99959 | 0.0252 | 0.000093 / 0.0058 | 0.99919 | 0.039 / 0.000 |

FP16 deployment gate: **PASS** `{"close_val": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}, "close_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true, "pck0.1_drop": true}, "drone_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}}`

### r2_D_s123 (τ = 0.7787, fixed)

| split | precision | coarse bal.acc | fine F1 | rhino recall | rhino precision | Unknown rate | rhino recall (Unknown = miss) | PCK@0.1 | top-1 agree vs FP32 | max abs logit err | mean / max abs dp | Unknown agree | kp err px (mean / p95) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| close_val | fp32 | 0.9742 | 0.9587 | 0.9615 | 1.0000 | 0.0629 | 0.9231 | 0.6516 | - | - | - / - | - | - / - |
| close_val | amp_fp16 | 0.9742 | 0.9587 | 0.9615 | 1.0000 | 0.0629 | 0.9231 | 0.6515 | 1.00000 | 0.0284 | 0.000037 / 0.0089 | 1.00000 | 0.060 / 0.000 |
| close_val | amp_bf16 | 0.9742 | 0.9587 | 0.9615 | 1.0000 | 0.0616 | 0.9231 | 0.6516 | 1.00000 | 0.1236 | 0.000262 / 0.0234 | 0.99869 | 0.518 / 2.000 |
| close_val | fp16_deploy | 0.9742 | 0.9587 | 0.9615 | 1.0000 | 0.0629 | 0.9231 | 0.6513 | 1.00000 | 0.0227 | 0.000037 / 0.0063 | 1.00000 | 0.087 / 0.000 |
| close_test | fp32 | 0.9832 | 0.9546 | 0.9825 | 0.9825 | 0.0707 | 0.8421 | 0.6567 | - | - | - / - | - | - / - |
| close_test | amp_fp16 | 0.9832 | 0.9546 | 0.9825 | 0.9825 | 0.0707 | 0.8421 | 0.6566 | 1.00000 | 0.0182 | 0.000037 / 0.0045 | 1.00000 | 0.076 / 0.000 |
| close_test | amp_bf16 | 0.9823 | 0.9553 | 0.9825 | 0.9825 | 0.0704 | 0.8596 | 0.6575 | 0.99967 | 0.0905 | 0.000275 / 0.0341 | 0.99902 | 0.524 / 2.000 |
| close_test | fp16_deploy | 0.9832 | 0.9546 | 0.9825 | 0.9825 | 0.0707 | 0.8421 | 0.6566 | 1.00000 | 0.0245 | 0.000038 / 0.0048 | 1.00000 | 0.074 / 0.000 |
| drone_test | fp32 | 0.8510 | 0.8908 | 0.5888 | 0.9996 | 0.3765 | 0.3403 | - | - | - | - / - | - | - / - |
| drone_test | amp_fp16 | 0.8510 | 0.8909 | 0.5888 | 0.9996 | 0.3764 | 0.3410 | - | 0.99943 | 0.0459 | 0.000102 / 0.0172 | 0.99967 | 0.044 / 0.000 |
| drone_test | amp_bf16 | 0.8511 | 0.8903 | 0.5893 | 0.9996 | 0.3760 | 0.3419 | - | 0.99642 | 0.1511 | 0.000652 / 0.0574 | 0.99723 | 0.277 / 2.000 |
| drone_test | fp16_deploy | 0.8512 | 0.8909 | 0.5893 | 0.9996 | 0.3762 | 0.3414 | - | 0.99959 | 0.0420 | 0.000107 / 0.0152 | 0.99935 | 0.043 / 0.000 |

FP16 deployment gate: **PASS** `{"close_val": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}, "close_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true, "pck0.1_drop": true}, "drone_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}}`

### P0_E_fp32_s123 (τ = 0.6257, fixed)

| split | precision | coarse bal.acc | fine F1 | rhino recall | rhino precision | Unknown rate | rhino recall (Unknown = miss) | PCK@0.1 | top-1 agree vs FP32 | max abs logit err | mean / max abs dp | Unknown agree | kp err px (mean / p95) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| close_val | fp32 | 0.9898 | 0.9228 | 1.0000 | 0.9630 | 0.0707 | 0.9615 | 0.5709 | - | - | - / - | - | - / - |
| close_val | amp_fp16 | 0.9898 | 0.9228 | 1.0000 | 0.9630 | 0.0714 | 0.9615 | 0.5707 | 1.00000 | 0.0158 | 0.000047 / 0.0033 | 0.99935 | 0.086 / 0.000 |
| close_val | amp_bf16 | 0.9898 | 0.9228 | 1.0000 | 0.9630 | 0.0714 | 0.9615 | 0.5696 | 1.00000 | 0.0806 | 0.000330 / 0.0250 | 0.99935 | 0.613 / 2.000 |
| close_val | fp16_deploy | 0.9898 | 0.9228 | 1.0000 | 0.9630 | 0.0707 | 0.9615 | 0.5702 | 1.00000 | 0.0173 | 0.000049 / 0.0033 | 0.99869 | 0.103 / 0.000 |
| close_test | fp32 | 0.9786 | 0.9240 | 0.9825 | 0.9492 | 0.0727 | 0.9123 | 0.5866 | - | - | - / - | - | - / - |
| close_test | amp_fp16 | 0.9786 | 0.9240 | 0.9825 | 0.9492 | 0.0723 | 0.9123 | 0.5868 | 1.00000 | 0.0223 | 0.000050 / 0.0088 | 0.99967 | 0.079 / 0.000 |
| close_test | amp_bf16 | 0.9786 | 0.9237 | 0.9825 | 0.9492 | 0.0730 | 0.9123 | 0.5862 | 0.99935 | 0.1065 | 0.000336 / 0.0242 | 0.99836 | 0.611 / 2.000 |
| close_test | fp16_deploy | 0.9786 | 0.9240 | 0.9825 | 0.9492 | 0.0723 | 0.9123 | 0.5867 | 1.00000 | 0.0211 | 0.000051 / 0.0081 | 0.99967 | 0.095 / 0.000 |
| drone_test | fp32 | 0.9512 | 0.9597 | 0.8856 | 0.9877 | 0.1535 | 0.7667 | - | - | - | - / - | - | - / - |
| drone_test | amp_fp16 | 0.9509 | 0.9597 | 0.8850 | 0.9879 | 0.1540 | 0.7656 | - | 0.99943 | 0.0236 | 0.000090 / 0.0057 | 0.99951 | 0.035 / 0.000 |
| drone_test | amp_bf16 | 0.9515 | 0.9600 | 0.8873 | 0.9875 | 0.1526 | 0.7706 | - | 0.99805 | 0.1435 | 0.000538 / 0.0386 | 0.99682 | 0.268 / 2.000 |
| drone_test | fp16_deploy | 0.9508 | 0.9598 | 0.8850 | 0.9879 | 0.1541 | 0.7652 | - | 0.99943 | 0.0299 | 0.000094 / 0.0053 | 0.99943 | 0.037 / 0.000 |

FP16 deployment gate: **FAIL** `{"close_val": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": false, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}, "close_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true, "pck0.1_drop": true}, "drone_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}}`

### P1_E_amp_fp16_s123 (τ = 0.6354, fixed)

| split | precision | coarse bal.acc | fine F1 | rhino recall | rhino precision | Unknown rate | rhino recall (Unknown = miss) | PCK@0.1 | top-1 agree vs FP32 | max abs logit err | mean / max abs dp | Unknown agree | kp err px (mean / p95) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| close_val | fp32 | 0.9898 | 0.9211 | 1.0000 | 0.9630 | 0.0727 | 0.9615 | 0.5679 | - | - | - / - | - | - / - |
| close_val | amp_fp16 | 0.9898 | 0.9211 | 1.0000 | 0.9630 | 0.0727 | 0.9615 | 0.5676 | 1.00000 | 0.0180 | 0.000047 / 0.0051 | 1.00000 | 0.093 / 0.000 |
| close_val | amp_bf16 | 0.9898 | 0.9211 | 1.0000 | 0.9630 | 0.0727 | 0.9615 | 0.5684 | 1.00000 | 0.1084 | 0.000328 / 0.0210 | 0.99869 | 0.702 / 2.000 |
| close_val | fp16_deploy | 0.9898 | 0.9211 | 1.0000 | 0.9630 | 0.0727 | 0.9615 | 0.5682 | 1.00000 | 0.0148 | 0.000049 / 0.0040 | 1.00000 | 0.100 / 0.000 |
| close_test | fp32 | 0.9736 | 0.9246 | 0.9649 | 0.9483 | 0.0759 | 0.9298 | 0.5874 | - | - | - / - | - | - / - |
| close_test | amp_fp16 | 0.9736 | 0.9246 | 0.9649 | 0.9483 | 0.0759 | 0.9298 | 0.5876 | 1.00000 | 0.0224 | 0.000051 / 0.0065 | 1.00000 | 0.081 / 0.000 |
| close_test | amp_bf16 | 0.9736 | 0.9238 | 0.9649 | 0.9483 | 0.0769 | 0.9298 | 0.5869 | 0.99935 | 0.1169 | 0.000332 / 0.0187 | 0.99836 | 0.603 / 2.000 |
| close_test | fp16_deploy | 0.9736 | 0.9246 | 0.9649 | 0.9483 | 0.0759 | 0.9298 | 0.5875 | 1.00000 | 0.0204 | 0.000052 / 0.0082 | 1.00000 | 0.075 / 0.000 |
| drone_test | fp32 | 0.9511 | 0.9601 | 0.8865 | 0.9875 | 0.1592 | 0.7589 | - | - | - | - / - | - | - / - |
| drone_test | amp_fp16 | 0.9509 | 0.9601 | 0.8854 | 0.9879 | 0.1594 | 0.7582 | - | 0.99967 | 0.0306 | 0.000090 / 0.0050 | 0.99919 | 0.040 / 0.000 |
| drone_test | amp_bf16 | 0.9518 | 0.9602 | 0.8886 | 0.9872 | 0.1584 | 0.7643 | - | 0.99821 | 0.1045 | 0.000546 / 0.0333 | 0.99544 | 0.264 / 2.000 |
| drone_test | fp16_deploy | 0.9510 | 0.9601 | 0.8856 | 0.9882 | 0.1596 | 0.7580 | - | 0.99967 | 0.0301 | 0.000092 / 0.0053 | 0.99910 | 0.040 / 0.000 |

FP16 deployment gate: **PASS** `{"close_val": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}, "close_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true, "pck0.1_drop": true}, "drone_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}}`

### P2_E_amp_bf16_s123 (τ = 0.6314, fixed)

| split | precision | coarse bal.acc | fine F1 | rhino recall | rhino precision | Unknown rate | rhino recall (Unknown = miss) | PCK@0.1 | top-1 agree vs FP32 | max abs logit err | mean / max abs dp | Unknown agree | kp err px (mean / p95) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| close_val | fp32 | 0.9913 | 0.9248 | 1.0000 | 0.9630 | 0.0714 | 0.9615 | 0.5712 | - | - | - / - | - | - / - |
| close_val | amp_fp16 | 0.9913 | 0.9248 | 1.0000 | 0.9630 | 0.0714 | 0.9615 | 0.5710 | 1.00000 | 0.0140 | 0.000047 / 0.0034 | 1.00000 | 0.100 / 0.000 |
| close_val | amp_bf16 | 0.9898 | 0.9218 | 1.0000 | 0.9630 | 0.0720 | 0.9615 | 0.5719 | 0.99935 | 0.0772 | 0.000330 / 0.0254 | 0.99935 | 0.644 / 2.000 |
| close_val | fp16_deploy | 0.9913 | 0.9248 | 1.0000 | 0.9630 | 0.0714 | 0.9615 | 0.5712 | 1.00000 | 0.0150 | 0.000050 / 0.0031 | 1.00000 | 0.110 / 0.000 |
| close_test | fp32 | 0.9786 | 0.9226 | 0.9825 | 0.9492 | 0.0720 | 0.9123 | 0.5872 | - | - | - / - | - | - / - |
| close_test | amp_fp16 | 0.9786 | 0.9211 | 0.9825 | 0.9492 | 0.0717 | 0.9123 | 0.5873 | 0.99967 | 0.0140 | 0.000049 / 0.0056 | 0.99967 | 0.076 / 0.000 |
| close_test | amp_bf16 | 0.9728 | 0.9243 | 0.9649 | 0.9483 | 0.0727 | 0.9123 | 0.5867 | 0.99836 | 0.1464 | 0.000343 / 0.0309 | 0.99804 | 0.610 / 2.000 |
| close_test | fp16_deploy | 0.9786 | 0.9226 | 0.9825 | 0.9492 | 0.0717 | 0.9123 | 0.5873 | 1.00000 | 0.0199 | 0.000051 / 0.0087 | 0.99967 | 0.100 / 0.000 |
| drone_test | fp32 | 0.9504 | 0.9600 | 0.8821 | 0.9881 | 0.1601 | 0.7552 | - | - | - | - / - | - | - / - |
| drone_test | amp_fp16 | 0.9503 | 0.9601 | 0.8821 | 0.9881 | 0.1604 | 0.7541 | - | 0.99951 | 0.0288 | 0.000086 / 0.0058 | 0.99910 | 0.041 / 0.000 |
| drone_test | amp_bf16 | 0.9511 | 0.9602 | 0.8847 | 0.9881 | 0.1587 | 0.7587 | - | 0.99829 | 0.1528 | 0.000539 / 0.0518 | 0.99682 | 0.254 / 2.000 |
| drone_test | fp16_deploy | 0.9504 | 0.9600 | 0.8821 | 0.9883 | 0.1601 | 0.7548 | - | 0.99951 | 0.0355 | 0.000092 / 0.0065 | 0.99935 | 0.040 / 0.000 |

FP16 deployment gate: **PASS** `{"close_val": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}, "close_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true, "pck0.1_drop": true}, "drone_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}}`

### P3_D_fp32_s123 (τ = 0.8197, fixed)

| split | precision | coarse bal.acc | fine F1 | rhino recall | rhino precision | Unknown rate | rhino recall (Unknown = miss) | PCK@0.1 | top-1 agree vs FP32 | max abs logit err | mean / max abs dp | Unknown agree | kp err px (mean / p95) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| close_val | fp32 | 0.9788 | 0.9574 | 0.9615 | 1.0000 | 0.0622 | 0.8846 | 0.6613 | - | - | - / - | - | - / - |
| close_val | amp_fp16 | 0.9788 | 0.9574 | 0.9615 | 1.0000 | 0.0622 | 0.8846 | 0.6615 | 1.00000 | 0.0233 | 0.000032 / 0.0049 | 1.00000 | 0.100 / 0.000 |
| close_val | amp_bf16 | 0.9803 | 0.9572 | 0.9615 | 1.0000 | 0.0622 | 0.9231 | 0.6611 | 0.99935 | 0.0931 | 0.000253 / 0.0317 | 0.99738 | 0.541 / 2.000 |
| close_val | fp16_deploy | 0.9788 | 0.9574 | 0.9615 | 1.0000 | 0.0622 | 0.8846 | 0.6612 | 1.00000 | 0.0258 | 0.000036 / 0.0069 | 1.00000 | 0.115 / 0.000 |
| close_test | fp32 | 0.9824 | 0.9545 | 0.9825 | 0.9825 | 0.0802 | 0.7368 | 0.6685 | - | - | - / - | - | - / - |
| close_test | amp_fp16 | 0.9824 | 0.9545 | 0.9825 | 0.9825 | 0.0799 | 0.7368 | 0.6684 | 1.00000 | 0.0240 | 0.000036 / 0.0066 | 0.99967 | 0.069 / 0.000 |
| close_test | amp_bf16 | 0.9824 | 0.9547 | 0.9825 | 0.9825 | 0.0795 | 0.7368 | 0.6683 | 0.99935 | 0.1296 | 0.000265 / 0.0425 | 0.99935 | 0.541 / 2.000 |
| close_test | fp16_deploy | 0.9824 | 0.9545 | 0.9825 | 0.9825 | 0.0802 | 0.7368 | 0.6686 | 1.00000 | 0.0269 | 0.000038 / 0.0078 | 1.00000 | 0.076 / 0.000 |
| drone_test | fp32 | 0.8369 | 0.8891 | 0.5455 | 1.0000 | 0.4070 | 0.2775 | - | - | - | - / - | - | - / - |
| drone_test | amp_fp16 | 0.8367 | 0.8893 | 0.5448 | 1.0000 | 0.4072 | 0.2771 | - | 0.99927 | 0.0456 | 0.000101 / 0.0106 | 0.99959 | 0.044 / 0.000 |
| drone_test | amp_bf16 | 0.8367 | 0.8885 | 0.5448 | 1.0000 | 0.4066 | 0.2786 | - | 0.99568 | 0.2665 | 0.000681 / 0.0684 | 0.99650 | 0.278 / 2.000 |
| drone_test | fp16_deploy | 0.8370 | 0.8892 | 0.5457 | 1.0000 | 0.4072 | 0.2773 | - | 0.99927 | 0.0559 | 0.000106 / 0.0102 | 0.99967 | 0.045 / 0.000 |

FP16 deployment gate: **PASS** `{"close_val": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}, "close_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true, "pck0.1_drop": true}, "drone_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}}`

### P4_D_amp_fp16_s123 (τ = 0.8062, fixed)

| split | precision | coarse bal.acc | fine F1 | rhino recall | rhino precision | Unknown rate | rhino recall (Unknown = miss) | PCK@0.1 | top-1 agree vs FP32 | max abs logit err | mean / max abs dp | Unknown agree | kp err px (mean / p95) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| close_val | fp32 | 0.9831 | 0.9613 | 0.9615 | 1.0000 | 0.0596 | 0.9231 | 0.6586 | - | - | - / - | - | - / - |
| close_val | amp_fp16 | 0.9831 | 0.9613 | 0.9615 | 1.0000 | 0.0602 | 0.9231 | 0.6587 | 1.00000 | 0.0183 | 0.000034 / 0.0057 | 0.99935 | 0.064 / 0.000 |
| close_val | amp_bf16 | 0.9846 | 0.9613 | 0.9615 | 1.0000 | 0.0589 | 0.9231 | 0.6590 | 1.00000 | 0.1241 | 0.000244 / 0.0363 | 0.99804 | 0.529 / 2.000 |
| close_val | fp16_deploy | 0.9831 | 0.9613 | 0.9615 | 1.0000 | 0.0602 | 0.9231 | 0.6584 | 1.00000 | 0.0147 | 0.000034 / 0.0051 | 0.99935 | 0.048 / 0.000 |
| close_test | fp32 | 0.9845 | 0.9536 | 0.9825 | 0.9825 | 0.0763 | 0.8246 | 0.6695 | - | - | - / - | - | - / - |
| close_test | amp_fp16 | 0.9845 | 0.9536 | 0.9825 | 0.9825 | 0.0763 | 0.8246 | 0.6695 | 1.00000 | 0.0237 | 0.000037 / 0.0076 | 1.00000 | 0.095 / 0.000 |
| close_test | amp_bf16 | 0.9843 | 0.9521 | 0.9825 | 0.9825 | 0.0763 | 0.8246 | 0.6696 | 0.99935 | 0.1721 | 0.000266 / 0.0429 | 0.99804 | 0.497 / 2.000 |
| close_test | fp16_deploy | 0.9845 | 0.9536 | 0.9825 | 0.9825 | 0.0763 | 0.8246 | 0.6696 | 1.00000 | 0.0245 | 0.000039 / 0.0098 | 1.00000 | 0.086 / 0.000 |
| drone_test | fp32 | 0.8511 | 0.9001 | 0.5960 | 0.9996 | 0.3895 | 0.3141 | - | - | - | - / - | - | - / - |
| drone_test | amp_fp16 | 0.8511 | 0.9001 | 0.5962 | 0.9996 | 0.3897 | 0.3139 | - | 0.99951 | 0.0357 | 0.000100 / 0.0117 | 0.99927 | 0.041 / 0.000 |
| drone_test | amp_bf16 | 0.8518 | 0.9001 | 0.5986 | 0.9996 | 0.3892 | 0.3152 | - | 0.99633 | 0.1903 | 0.000654 / 0.0612 | 0.99666 | 0.290 / 2.000 |
| drone_test | fp16_deploy | 0.8511 | 0.9001 | 0.5960 | 0.9996 | 0.3895 | 0.3139 | - | 0.99943 | 0.0368 | 0.000104 / 0.0118 | 0.99919 | 0.043 / 0.000 |

FP16 deployment gate: **PASS** `{"close_val": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}, "close_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true, "pck0.1_drop": true}, "drone_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}}`

### P5_D_amp_bf16_s123 (τ = 0.7824, fixed)

| split | precision | coarse bal.acc | fine F1 | rhino recall | rhino precision | Unknown rate | rhino recall (Unknown = miss) | PCK@0.1 | top-1 agree vs FP32 | max abs logit err | mean / max abs dp | Unknown agree | kp err px (mean / p95) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| close_val | fp32 | 0.9742 | 0.9573 | 0.9615 | 1.0000 | 0.0629 | 0.9231 | 0.6520 | - | - | - / - | - | - / - |
| close_val | amp_fp16 | 0.9742 | 0.9573 | 0.9615 | 1.0000 | 0.0635 | 0.9231 | 0.6520 | 1.00000 | 0.0218 | 0.000034 / 0.0046 | 0.99935 | 0.076 / 0.000 |
| close_val | amp_bf16 | 0.9742 | 0.9587 | 0.9615 | 1.0000 | 0.0622 | 0.9231 | 0.6517 | 0.99935 | 0.1571 | 0.000259 / 0.0465 | 0.99935 | 0.541 / 2.000 |
| close_val | fp16_deploy | 0.9742 | 0.9573 | 0.9615 | 1.0000 | 0.0635 | 0.9231 | 0.6515 | 1.00000 | 0.0296 | 0.000038 / 0.0064 | 0.99935 | 0.081 / 0.000 |
| close_test | fp32 | 0.9832 | 0.9552 | 0.9825 | 0.9825 | 0.0707 | 0.8421 | 0.6562 | - | - | - / - | - | - / - |
| close_test | amp_fp16 | 0.9832 | 0.9552 | 0.9825 | 0.9825 | 0.0710 | 0.8421 | 0.6562 | 1.00000 | 0.0281 | 0.000036 / 0.0070 | 0.99967 | 0.098 / 0.000 |
| close_test | amp_bf16 | 0.9832 | 0.9561 | 0.9825 | 0.9825 | 0.0704 | 0.8421 | 0.6570 | 0.99935 | 0.1275 | 0.000268 / 0.0446 | 0.99836 | 0.545 / 2.000 |
| close_test | fp16_deploy | 0.9832 | 0.9552 | 0.9825 | 0.9825 | 0.0707 | 0.8421 | 0.6565 | 1.00000 | 0.0276 | 0.000038 / 0.0069 | 1.00000 | 0.104 / 0.000 |
| drone_test | fp32 | 0.8506 | 0.8957 | 0.5845 | 0.9996 | 0.3803 | 0.3364 | - | - | - | - / - | - | - / - |
| drone_test | amp_fp16 | 0.8506 | 0.8956 | 0.5847 | 0.9996 | 0.3802 | 0.3364 | - | 0.99919 | 0.0486 | 0.000100 / 0.0171 | 0.99927 | 0.040 / 0.000 |
| drone_test | amp_bf16 | 0.8507 | 0.8954 | 0.5854 | 0.9996 | 0.3806 | 0.3382 | - | 0.99601 | 0.2151 | 0.000651 / 0.0782 | 0.99658 | 0.275 / 2.000 |
| drone_test | fp16_deploy | 0.8507 | 0.8957 | 0.5849 | 0.9996 | 0.3802 | 0.3367 | - | 0.99894 | 0.0419 | 0.000107 / 0.0132 | 0.99927 | 0.042 / 0.000 |

FP16 deployment gate: **FAIL** `{"close_val": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}, "close_test": {"top1_agreement_fine": true, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true, "pck0.1_drop": true}, "drone_test": {"top1_agreement_fine": false, "top1_agreement_coarse": true, "unknown_agreement": true, "mean_abs_prob_diff": true, "max_abs_prob_diff": true, "finite": true}}`

## 4. GPU inference benchmark (RhinoViT forward only)

RhinoViT forward (species logits + pose heatmaps) on real close_test crops resident on the GPU; model.eval() + requires_grad_(False) + torch.inference_mode(). Every (precision, batch) configuration is first warmed up >= 1 s (memory peak recorded there), then timed in 5 rounds; within a round the configurations run in random order and each measurement has its own >= 0.5 s / >= 10-call warm-up; latency = one synchronised call (CUDA events), statistics pooled over all rounds. No sampling thread runs while timing; power / SM clock / energy come from a separate 3 s pass per configuration. Preprocessing and data loading are excluded.
Power comes from polling `nvidia-smi` (NVML is not installed in the container). In the short CPU-bound runs (batch 1-8) the polling process itself slows the loop, so W and mJ/image there are not reliable; energy comparisons use batch >= 32 and the full training runs.

Model E: 22.88 M parameters, 9.99 GFLOPs / image, state-dict size FP32 87.3 MiB, FP16 43.7 MiB

| precision | bs | mean ms | median ms | p95 ms | round CV | FPS (calls/s) | img/s (median) | alloc MB | reserved MB | CPU RSS MB | GPU W | SM MHz | mJ / image |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 1 | 3.726 | 3.203 | 6.171 | 0.26 | 268.4 | 312 | 201 | 248 | 2627 | 113.4 | 2431 | 355.176 |
| fp32 | 8 | 10.228 | 10.125 | 10.862 | 0.01 | 97.8 | 790 | 227 | 248 | 2627 | 101.2 | 2106 | 219.316 |
| fp32 | 16 | 17.895 | 17.755 | 19.566 | 0.01 | 55.9 | 901 | 257 | 360 | 2627 | 101.5 | 1275 | 145.279 |
| fp32 | 32 | 34.349 | 34.323 | 36.020 | 0.00 | 29.1 | 932 | 317 | 492 | 2627 | 101.0 | 1649 | 107.884 |
| fp32 | 64 | 70.502 | 70.334 | 75.831 | 0.00 | 14.2 | 910 | 437 | 748 | 2627 | 115.4 | 1702 | 127.265 |
| amp_fp16 | 1 | 4.163 | 3.881 | 5.764 | 0.06 | 240.2 | 258 | 201 | 248 | 2627 | 57.2 | 1868 | 1464.133 |
| amp_fp16 | 8 | 4.359 | 4.220 | 5.125 | 0.03 | 229.4 | 1896 | 231 | 262 | 2627 | 49.3 | 1671 | 174.853 |
| amp_fp16 | 16 | 12.147 | 6.735 | 42.771 | 0.90 | 82.3 | 2376 | 265 | 316 | 2627 | 105.9 | 1989 | 55.076 |
| amp_fp16 | 32 | 15.024 | 11.247 | 35.485 | 0.50 | 66.6 | 2845 | 335 | 466 | 2627 | 114.4 | 2016 | 40.353 |
| amp_fp16 | 64 | 22.095 | 21.964 | 23.878 | 0.00 | 45.3 | 2914 | 471 | 720 | 2627 | 115.1 | 2085 | 44.291 |
| amp_bf16 | 1 | 3.980 | 3.807 | 5.483 | 0.04 | 251.3 | 263 | 201 | 248 | 2627 | 37.2 | 1312 | 1331.701 |
| amp_bf16 | 8 | 5.434 | 4.362 | 10.174 | 0.24 | 184.0 | 1834 | 231 | 262 | 2627 | 77.7 | 2191 | 106.861 |
| amp_bf16 | 16 | 6.512 | 6.386 | 7.095 | 0.04 | 153.6 | 2505 | 265 | 316 | 2627 | 112.1 | 2426 | 48.277 |
| amp_bf16 | 32 | 11.555 | 11.251 | 13.422 | 0.03 | 86.5 | 2844 | 335 | 466 | 2627 | 111.2 | 2130 | 48.153 |
| amp_bf16 | 64 | 21.749 | 21.664 | 23.415 | 0.01 | 46.0 | 2954 | 471 | 720 | 2627 | 93.0 | 1324 | 49.551 |
| fp16_deploy | 1 | 2.704 | 2.591 | 3.327 | 0.04 | 369.9 | 386 | 200 | 248 | 2627 | 54.4 | 2257 | 524.933 |
| fp16_deploy | 8 | 8.903 | 3.576 | 31.735 | 0.96 | 112.3 | 2237 | 217 | 248 | 2627 | 105.6 | 2456 | 51.795 |
| fp16_deploy | 16 | 12.695 | 5.575 | 37.422 | 0.74 | 78.8 | 2870 | 237 | 268 | 2627 | 113.6 | 2066 | 44.165 |
| fp16_deploy | 32 | 11.981 | 9.441 | 29.335 | 0.42 | 83.5 | 3389 | 278 | 360 | 2627 | 60.8 | 1464 | 52.306 |
| fp16_deploy | 64 | 20.181 | 19.023 | 26.455 | 0.07 | 49.6 | 3364 | 358 | 518 | 2627 | 92.9 | 1772 | 29.839 |
| fp32_tf32 | 1 | 3.720 | 2.443 | 11.297 | 0.67 | 268.8 | 409 | 202 | 248 | 2627 | 81.9 | 2440 | 282.001 |
| fp32_tf32 | 8 | 8.810 | 5.845 | 27.911 | 0.68 | 113.5 | 1369 | 234 | 248 | 2627 | 115.0 | 2411 | 80.169 |
| fp32_tf32 | 16 | 9.857 | 9.670 | 11.534 | 0.03 | 101.5 | 1655 | 269 | 366 | 2627 | 77.3 | 1494 | 104.628 |
| fp32_tf32 | 32 | 19.626 | 19.346 | 22.244 | 0.02 | 51.0 | 1654 | 340 | 506 | 2627 | 105.6 | 1759 | 71.854 |
| fp32_tf32 | 64 | 39.527 | 39.251 | 44.035 | 0.01 | 25.3 | 1631 | 480 | 774 | 2627 | 109.4 | 1989 | 67.694 |

Model D: 22.88 M parameters, 9.99 GFLOPs / image, state-dict size FP32 87.3 MiB, FP16 43.7 MiB

| precision | bs | mean ms | median ms | p95 ms | round CV | FPS (calls/s) | img/s (median) | alloc MB | reserved MB | CPU RSS MB | GPU W | SM MHz | mJ / image |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 1 | 3.287 | 3.220 | 3.480 | 0.01 | 304.2 | 311 | 200 | 306 | 2657 | 113.1 | 2438 | 364.139 |
| fp32 | 8 | 12.011 | 10.294 | 20.925 | 0.29 | 83.3 | 777 | 226 | 306 | 2657 | 113.8 | 2006 | 146.194 |
| fp32 | 16 | 19.390 | 17.997 | 27.617 | 0.14 | 51.6 | 889 | 256 | 332 | 2657 | 110.0 | 1817 | 144.135 |
| fp32 | 32 | 35.170 | 34.709 | 38.340 | 0.03 | 28.4 | 922 | 316 | 502 | 2657 | 121.7 | 1830 | 136.564 |
| fp32 | 64 | 70.935 | 70.441 | 76.469 | 0.00 | 14.1 | 909 | 436 | 786 | 2657 | 111.4 | 1522 | 123.624 |
| amp_fp16 | 1 | 4.094 | 3.932 | 5.664 | 0.02 | 244.3 | 254 | 200 | 306 | 2657 | 77.7 | 2461 | 371.543 |
| amp_fp16 | 8 | 4.437 | 4.333 | 5.093 | 0.02 | 225.4 | 1846 | 231 | 306 | 2657 | 74.9 | 2282 | 106.691 |
| amp_fp16 | 16 | 6.728 | 6.664 | 7.281 | 0.02 | 148.6 | 2401 | 265 | 332 | 2657 | 50.2 | 2024 | 168.268 |
| amp_fp16 | 32 | 11.366 | 11.269 | 12.236 | 0.01 | 88.0 | 2840 | 334 | 458 | 2657 | 102.7 | 2071 | 39.935 |
| amp_fp16 | 64 | 22.186 | 22.052 | 23.817 | 0.00 | 45.1 | 2902 | 469 | 730 | 2657 | 114.4 | 1899 | 39.486 |
| amp_bf16 | 1 | 5.389 | 3.891 | 13.186 | 0.52 | 185.6 | 257 | 200 | 306 | 2657 | 71.6 | 2187 | 685.932 |
| amp_bf16 | 8 | 10.341 | 4.253 | 40.870 | 1.16 | 96.7 | 1881 | 231 | 306 | 2657 | 41.6 | 1465 | 181.012 |
| amp_bf16 | 16 | 6.573 | 6.428 | 6.996 | 0.03 | 152.1 | 2489 | 265 | 332 | 2657 | 73.9 | 2325 | 79.263 |
| amp_bf16 | 32 | 13.368 | 11.367 | 30.488 | 0.25 | 74.8 | 2815 | 334 | 458 | 2657 | 112.1 | 2128 | 40.360 |
| amp_bf16 | 64 | 22.036 | 21.906 | 23.779 | 0.01 | 45.4 | 2922 | 469 | 730 | 2657 | 111.0 | 1851 | 44.336 |
| fp16_deploy | 1 | 8.624 | 2.953 | 22.788 | 0.84 | 116.0 | 339 | 199 | 306 | 2657 | 44.0 | 1735 | 1092.677 |
| fp16_deploy | 8 | 8.458 | 3.335 | 35.935 | 1.21 | 118.2 | 2399 | 218 | 306 | 2657 | 55.4 | 2242 | 114.784 |
| fp16_deploy | 16 | 5.419 | 5.363 | 5.751 | 0.03 | 184.5 | 2983 | 238 | 306 | 2657 | 109.4 | 2126 | 42.655 |
| fp16_deploy | 32 | 9.614 | 9.514 | 10.151 | 0.01 | 104.0 | 3364 | 278 | 338 | 2657 | 114.0 | 1945 | 34.076 |
| fp16_deploy | 64 | 19.315 | 19.175 | 21.925 | 0.01 | 51.8 | 3338 | 357 | 542 | 2657 | 97.6 | 1794 | 38.313 |
| fp32_tf32 | 1 | 2.902 | 2.458 | 4.774 | 0.28 | 344.5 | 407 | 201 | 306 | 2657 | 43.0 | 1660 | 530.845 |
| fp32_tf32 | 8 | 8.125 | 5.847 | 20.471 | 0.56 | 123.1 | 1368 | 233 | 306 | 2657 | 104.8 | 2412 | 83.385 |
| fp32_tf32 | 16 | 9.849 | 9.704 | 11.347 | 0.03 | 101.5 | 1649 | 269 | 338 | 2657 | 110.9 | 2154 | 67.319 |
| fp32_tf32 | 32 | 19.738 | 19.462 | 22.380 | 0.01 | 50.7 | 1644 | 339 | 516 | 2657 | 111.4 | 2171 | 78.053 |
| fp32_tf32 | 64 | 39.956 | 39.542 | 45.605 | 0.01 | 25.0 | 1619 | 479 | 812 | 2657 | 109.1 | 1837 | 69.698 |

## 5. Training-step benchmark (GPU only, batch 64, unfrozen stage)

| model | precision | ms / step | img/s | peak alloc MB | peak reserved MB | GPU W | mJ / sample |
|---|---|---|---|---|---|---|---|
| E | amp_fp16 | 86.6 | 993 | 2383 | 2620 | 74.3 | 162.31 |
| E | fp32 | 177.1 | 363 | 3586 | 3790 | 114.2 | 312.61 |
| E | amp_bf16 | 75.9 | 987 | 2385 | 2684 | 114.0 | 106.20 |
| D | amp_fp16 | 66.5 | 997 | 2385 | 2678 | 112.8 | 109.21 |
| D | amp_bf16 | 60.7 | 1059 | 2382 | 2684 | 113.4 | 106.12 |
| D | fp32 | 178.2 | 361 | 3515 | 3732 | 114.7 | 315.17 |

## 6. End-to-end drone pipeline

Accuracy pass: 1673 WildBox frames, 5981 GT boxes, model r2_E_s123. identical to scripts/crossview/drone_pipeline.py --part detect (WildBox GT, detections >=0.05 up to 100 per frame, species score = detector score x class probability); only the precision of each module changes
(The Round-2 pipeline report used 1365 frames; the frame set is larger now because more WildBox videos were extracted for the domain-adaptation study, so only configurations inside this table are directly comparable.)

| config | OWLv2 | depth | RhinoViT | class-agnostic mAP50 | mAP50-95 | P@0.2 | R@0.2 | Rhino AP50 | Rhino AP50-95 | mean species AP50 |
|---|---|---|---|---|---|---|---|---|---|---|
| C0_all_fp32 | fp32 | fp32 | fp32 | 0.9208 | 0.7232 | 0.9229 | 0.8089 | 0.9760 | 0.8244 | 0.8907 |
| C1_rhinovit_amp_fp16 | fp32 | fp32 | amp_fp16 | 0.9208 | 0.7232 | 0.9229 | 0.8089 | 0.9760 | 0.8244 | 0.8907 |
| C2_detector_amp_fp16 | amp_fp16 | fp32 | fp32 | 0.9213 | 0.7229 | 0.9222 | 0.8107 | 0.9761 | 0.8236 | 0.8922 |
| C3_depth_amp_fp16 | fp32 | amp_fp16 | fp32 | 0.9208 | 0.7232 | 0.9229 | 0.8089 | 0.9760 | 0.8245 | 0.8907 |
| C4_full_mixed_fp16 | amp_fp16 | amp_fp16 | amp_fp16 | 0.9213 | 0.7229 | 0.9222 | 0.8107 | 0.9761 | 0.8236 | 0.8922 |
| C5_round2_reference | amp_fp16 | fp16_weights | amp_bf16 | 0.9213 | 0.7229 | 0.9222 | 0.8107 | 0.9762 | 0.8236 | 0.8921 |
| C6_fp16_deployment | amp_fp16 | fp16_weights | fp16_deploy | 0.9213 | 0.7229 | 0.9222 | 0.8107 | 0.9761 | 0.8236 | 0.8922 |

OWLv2 FP16 AMP vs FP32 detections (score ≥ 0.2): `{"matched_iou>=0.5": 5234, "only_fp32": 8, "only_amp_fp16": 24, "iou_mean": 0.992329974989607, "iou_min": 0.6516500825376005, "score_absdiff_mean": 0.0029277156555884932, "score_absdiff_max": 0.22951751947402954}`
Depth vs FP32 depth: `{"amp_fp16": {"mean_abs_diff": 0.00023272797021530128, "p99_abs_diff_mean": 0.0007484244395356939, "max_abs_diff": 0.0197446346282959, "units": "normalised relative inverse depth [0,1]"}, "fp16_weights": {"mean_abs_diff": 0.00023438503116418512, "p99_abs_diff_mean": 0.0007671829729435049, "max_abs_diff": 0.028656810522079468, "units": "normalised relative inverse depth [0,1]"}}`

Speed pass: 60 consecutive 1080p frames (+5 warm-up), operating threshold 0.2.

Stage times are MEDIANS per frame (the means are inflated by occasional CPU stalls of the laptop / container); FPS = 1000 / median frame time.

| config | FPS excl. decode (median) | FPS incl. decode (median) | FPS excl. decode (mean-based) | OWLv2 ms | of which CPU preprocessing ms | OWL GPU ms | depth ms | crops ms | RhinoViT ms | OWL share (median) | peak alloc MB | peak reserved MB | GPU W | J / frame | dets / frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0_all_fp32 | 2.30 | 2.12 | 2.23 | 283.7 | 145.7 | 136.6 | 116.2 | 28.4 | 8.0 | 65% | 4581 | 6460 | 76.7 | 36.5 | 5.8 |
| C1_rhinovit_amp_fp16 | 2.27 | 2.09 | 2.12 | 287.0 | 149.1 | 136.9 | 115.0 | 29.0 | 9.3 | 65% | 4582 | 6474 | 75.1 | 35.7 | 5.8 |
| C2_detector_amp_fp16 | 2.49 | 2.28 | 2.48 | 253.7 | 148.3 | 103.5 | 112.1 | 28.7 | 8.1 | 63% | 4584 | 5574 | 70.4 | 31.0 | 5.8 |
| C3_depth_amp_fp16 | 2.80 | 2.53 | 2.49 | 289.3 | 149.1 | 138.1 | 31.3 | 29.6 | 8.5 | 81% | 2650 | 3324 | 64.1 | 27.3 | 5.8 |
| C4_full_mixed_fp16 | 3.11 | 2.79 | 2.83 | 252.9 | 147.0 | 104.1 | 31.3 | 29.0 | 9.1 | 79% | 2350 | 3016 | 56.6 | 20.1 | 5.8 |
| C5_round2_reference | 3.15 | 2.82 | 3.11 | 253.3 | 148.4 | 102.5 | 28.4 | 28.7 | 8.9 | 80% | 2323 | 2938 | 56.7 | 20.1 | 5.8 |
| C6_fp16_deployment | 3.07 | 2.74 | 2.56 | 259.7 | 154.7 | 104.4 | 29.1 | 29.4 | 8.3 | 80% | 2285 | 2346 | 55.5 | 19.7 | 5.8 |

Model weights on the GPU (allocation increase when loading, first configuration of each kind): OWLv2 592 MB (FP32 weights; AMP keeps them FP32), Depth Anything V2 Small 95 MB FP32 / 65 MB FP16 weights, RhinoViT 91 MB FP32 / 49 MB FP16. (The per-configuration allocation deltas of OWLv2 after C0 are not valid - the CUDA caching allocator reused the freed blocks - and are therefore not reported.)

## 7. Model files and deployment

Deployment source: `P0_E_fp32_s123` (Model E, seed 123; training precision with the highest VALIDATION fine macro-F1 among P0/P1/P2 (tie -> fp32)); recommended precision **fp32**; FP16 gate FAIL; export self-test PASS.

| file | bytes | MiB |
|---|---|---|
| deployments/rhinovit_amp/rhinovit_fp32.pth | 91581195 | 87.34 |
| best.pth (FP32 master weights, no optimizer) | 91581787 | 87.34 |
| last.pth (weights + AdamW + scheduler + GradScaler + RNG) | 158150921 | 150.82 |

## Figures

![fig1_loss_curves_epoch.png](../results/mixed_precision/figures/fig1_loss_curves_epoch.png)
![fig2_loss_curves_step.png](../results/mixed_precision/figures/fig2_loss_curves_step.png)
![fig3_loss_scale.png](../results/mixed_precision/figures/fig3_loss_scale.png)
![fig4_training_efficiency.png](../results/mixed_precision/figures/fig4_training_efficiency.png)
![fig5_inference_benchmark.png](../results/mixed_precision/figures/fig5_inference_benchmark.png)
![fig6_pipeline_breakdown.png](../results/mixed_precision/figures/fig6_pipeline_breakdown.png)
![fig7_confusion_drone_coarse_by_training_precision.png](../results/mixed_precision/figures/fig7_confusion_drone_coarse_by_training_precision.png)
![fig8_confusion_drone_fine_modelE_seed123.png](../results/mixed_precision/figures/fig8_confusion_drone_fine_modelE_seed123.png)
![fig9_confusion_drone_fine_modelD_seed123.png](../results/mixed_precision/figures/fig9_confusion_drone_fine_modelD_seed123.png)
![fig10_confusion_drone_coarse_by_inference_precision_round2.png](../results/mixed_precision/figures/fig10_confusion_drone_coarse_by_inference_precision_round2.png)

## Files

- `results/mixed_precision/summary_training_runs.csv`, `summary_by_experiment.json`, `summary_recognition_by_inference_precision.csv`
- `results/mixed_precision/eval/<run>/metrics.json`, `consistency.json`, `pred_<split>_<precision>.npz`
- `results/mixed_precision/figures/confusion/<run>/<split>__<precision>__{coarse,fine}.png` / `.csv` (every confusion matrix; index in `INDEX.json`)
- `results/mixed_precision/benchmark/*.json`, `pipeline/*.json`, `stability_check_seed123.json`, `SHA256_REGISTRY.json`, `env.json`, `dataset_manifest.json`
- `runs/mixed_precision/<run>/epochs.csv`, `steps.csv` (complete loss / grad-norm / loss-scale logs)
- `checkpoints/mixed_precision/<run>/` and `deployments/rhinovit_amp/`
