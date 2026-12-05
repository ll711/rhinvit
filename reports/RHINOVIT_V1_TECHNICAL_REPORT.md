# RhinoViT V1 — 技术报告

日期：2026-11-23 · 实验硬件：**NVIDIA GeForce RTX 5080 Laptop GPU (16 GB)**，Docker 容器 `rhino-vit`（PyTorch 2.11.0+cu128，timm 1.0.31，transformers 4.57.6）。
本报告中的所有性能数据均在该 GPU 上实测，**不是 RTX 3500 Ada 的实测结果**。

---

## 0. 结论摘要

1. **在 AP-10K 犀牛子集（GT bbox top-down 协议）上，RhinoViT V1（Model D，2D + 可学习 α 深度编码）没有超过标准 ViT 基线。**
   Test OKS AP（3 个种子，均值 ± 标准差）：A 基线 **0.677 ± 0.012**，D RhinoViT **0.647 ± 0.041**，C 固定 α **0.668 ± 0.001**，B 仅深度编码 **0.357 ± 0.021**。
   D 在 3 个种子上均低于 A（逐种子差值 −0.016 / −0.011 / −0.063）。实例级 bootstrap 中，D 相对 A 的平均 OKS 差为 −0.008（95% CI [−0.015, −0.001]）。
2. **深度控制实验与 D 无可分辨差异**：恒定深度图 0.659 ± 0.021，空间打乱深度 0.650 ± 0.030。因此**没有证据表明 D 的性能变化来自深度的空间信息**。
3. **移除预训练 2D 位置编码（Model B）损害极大**（−0.32 AP）。深度图本身不能替代 ViT 的 2D 空间先验。
4. **α 的行为**：可学习 α 从 0 出发，最终仅为 +0.042 / +0.034 / −0.041（best checkpoint）。两个控制实验中 α 始终 ≈ 0（|α| < 0.004）。
   在 DINO 骨干上，α·E_depth 的尺度（std ≈ 0.014）与 2D 位置编码（std ≈ 0.016）相当，并不可忽略。但它没有带来测试集收益。
5. **计算代价**：HDPE 只增加 49,793 个参数（ViT 的 0.23%）和 0.17% 的 FLOPs，ViT 前向 +0.3 ms。
   真正的代价是单目深度估计：在本 GPU 上，含实时 Depth Anything V2 Small 的端到端延迟为 **27.3 ms（36.6 FPS）**，无深度的基线为 **4.35 ms（230 FPS）**。
6. 数据规模极小（val 26 实例、test 57 实例）。同配置同种子的单次运行 val AP 可相差约 ±0.03。本报告中 C/D/控制组与 A 之间 ±0.03 以内的差异均**不应被解读为方法优劣**。

> 本阶段是**姿态估计**验证任务。AP-10K 不含无人机视角、无人机干扰或警戒行为标注，因此本报告的任何结果**都不能**作为犀牛察觉无人机或进入警戒状态的证据。预测深度是**相对逆深度**，不是物理距离。

---

## 1. 工程与环境

| 项目 | 状态 |
|---|---|
| 工程目录 | `D:\Github\rhinvit` ↔ 容器 `/workspace`（bind mount，实时同步） |
| Docker | 沿用现有 `compose.yaml` 服务 `vit`，未重建镜像、未改 Dockerfile |
| PyCharm | 解释器为已配置的 `Docker Compose (vit)`；新增共享运行配置 `.idea/runConfigurations/job_runner.xml` |
| GPU 检查 | `nvidia-smi` 正常；`torch.cuda.is_available()=True`；CUDA 12.8；矩阵乘测试通过（`jobs/logs/000_env_check.log`） |
| 新增依赖 | `pycocotools>=2.0.8,<3`（OKS AP 评估），已写入 `requirements.txt`。容器内通过 pip 安装（2.0.11），与 numpy 2.2.6 兼容。重建镜像即可复现 |
| 数据集 | 未重新下载，未修改任何官方标注文件 |

**开发方式说明**：PyCharm 中通过一次点击 Run 启动 `job_runner`（在容器内运行 `tools/job_runner.py`）。之后所有训练、测试、评估都以 `jobs/queue/*.sh` 作业的形式在容器内顺序执行，原始日志保存在 `jobs/logs/`。
PyCharm 的常规运行/调试方式见 `README.md`：任意 `scripts/*.py` 都可直接配成 Docker Compose 解释器下的 Run/Debug 配置。

---

## 2. 数据集分析（`outputs/dataset/`）

| Split | Images | Rhino instances | 每图实例数分布 | 0 关键点实例 |
|---|---:|---:|---|---:|
| Train | 140 | 179 | 1:105, 2:32, 3:2, 4:1 | 0 |
| Val | 20 | 26 | 1:14, 2:6 | 0 |
| Test | 40 | 57 | 1:24, 2:15, 3:1 | 0 |

- **关键点定义**：17 个，顺序与标注文件一致（`left_eye … right_back_paw`），骨架 17 条边。左右翻转对：眼、肩、肘、前爪、髋、膝、后爪。OKS sigma 使用 AP-10K 参考配置。
  **AP-10K 没有犀角、耳朵关键点**，因此"犀角形状/耳朵朝向"在 V1 中没有任何监督。
- **可见性**：犀牛标注只出现 v=0（未标注）和 v=2（标注），**没有 v=1**。被遮挡的关键点直接未标注：train 中 1031/3043（34%）关键点槽位为 v=0，训练损失权重为 0。
- **尺寸**：按 COCO 面积分档，除 train 中 2 个 medium 外全部为 large（≥96²）。因此 APm 无意义（报 −1），AP = APl。
- **检查结果**：图像全部可读且尺寸与 JSON 一致；bbox 全部在图内；所有已标注关键点都在图内且在 bbox ±2 px 内；`num_keypoints` 与实际标注数一致。**问题数 0**。
- **数据泄漏**：train/val/test 之间 image_id 重叠 0、文件名重叠 0、MD5 相同图像 0。
- 每张图像的 GT 可视化见 `outputs/dataset/vis/<split>/`，拼图见 `montage_<split>.jpg`。数值统计见 `dataset_stats.json`、`instances.csv`、`describe_by_split.csv`。
- AP-10K 图像为地面拍摄（野外/动物园），**不包含无人机俯视/斜视图像**。

---

## 3. 模型

### 3.1 整体流程

```
RGB image ─► GT box ×1.25，补成正方形（保留环境上下文）─► 224×224 crop ─► Patch Embedding (16×16 → 196×384)
              │                                                          │
              └► 冻结 Depth Anything V2 Small（预计算缓存）─► 同一仿射变换 ─► crop 内鲁棒归一化 ─► 14×14 patch 均值 ─► MLP(1→128→384)
                                                                                                                       │
 Z_i = E_patch(I_i) + E_2D(x_i,y_i) + α·E_depth(d_i) ;  CLS = cls_token + 原始 pos_embed[0]  ◄──────────────────────────┘
 ─► 12 × 标准 Transformer Encoder（MHSA 6 heads × 64，LayerNorm，MLP，残差，可学习 QKV；timm 原实现，未修改）
 ─► patch token 恢复为 384×14×14 ─► 2 × [Deconv 4×4 s2 + BN + ReLU] (256 ch) ─► 1×1 Conv ─► 17 × 56×56 heatmap
```

- **Backbone**：ViT-S/16（embed 384，12 层，6 头，head dim 64，196 patch + CLS）。预训练权重在**验证集**上从 `augreg_in21k_ft_in1k` 和 `dino` 中选出 **`vit_small_patch16_224.dino`**（第 5 节），全部模型共用。全参数微调，drop-path 0.1。
- **HDPE**（`src/models/positional_encoding.py`）：
  - A：`2d`。
  - B：`depth`（去掉 E_2D，α=1）。
  - C：`hybrid` + 固定 α buffer。
  - D：`hybrid` + `nn.Parameter α`，初始 0。
  - CLS token 在所有模式下保持原始位置编码。
  - 深度 MLP 使用 PyTorch 默认的非零初始化，保证 α=0 时 α 能收到梯度（已测试）。
- **α=0 等价性**：在相同输入、相同预训练权重下，`hybrid(α=0)` backbone 输出与 timm 原生 `forward_features` 的最大绝对差为 **0.0**（augreg 与 dino 两种权重均如此，`tests/test_model.py`）。
- **输入分辨率**：224 固定。若改变分辨率，timm 在加载权重时会自动插值 2D 位置编码（`img_size` 参数）。

### 3.2 单目深度（`src/models/depth_estimator.py`，`scripts/generate_depth_cache.py`）

- 模型：`depth-anything/Depth-Anything-V2-Small-hf`（24.8 M 参数），冻结、FP16 推理，不做任何训练。
- **输出含义**：仿射不变的**相对逆深度**（越大越近）。全程保持此方向：归一化后 1 = crop 内最近。不换算为深度，也不解释为物理距离。
- 处理流程：
  - HF processor 把图像缩放到短边 518、14 的倍数（例如 678×1024 → 518×784）。
  - 输出以 bicubic 上采样回原图分辨率。
  - 以 FP16 `.npy` 按 `split/image_id` 缓存，元数据写入 `meta.json`（模型 id、revision、processor 配置、时间、存储）。
- **对齐**：RGB、深度、关键点使用**同一个** 2×3 仿射矩阵（缩放/旋转/翻转）。深度另外 warp 一个有效区 mask。由合成坐标图测试和 1/32 px 翻转一致性测试验证。
- **归一化**：对每个 crop 的有效区域取 2–98 百分位做 min-max，裁剪到 [0,1]。图外/无效像素填有效区中位数；有效像素不足或分布退化时整图置 0.5。NaN/Inf 被标记为无效（本数据中 0 个）。
- **缓存统计**：200 张图，0 个非有限像素，**252.7 MB**（FP16）。生成耗时：train 140 张 23.9 s（首批含 GPU 预热开销），val 1.3 s，test 2.4 s（约 0.06 s/图）。正式训练时深度模型不加载到 GPU。

### 3.3 关键点头、损失、解码

- 2 层反卷积头（2.63 M 参数），输出 56×56 heatmap，Gaussian σ=2，亚像素中心。
- 损失：0.5·MSE，按关键点加权（v=0 或增强后出 crop 的关键点权重为 0）。
- 解码：argmax + 1/4 像素偏移，经逆仿射恢复到原图坐标。实例得分为置信度 >0.2 的关键点均值。
- 多实例：每个 GT 实例单独裁剪、单独预测。

---

## 4. 训练与评估协议

- 优化器 AdamW（weight decay 0.01，α 不衰减）；3 epoch 线性 warm-up + cosine；最多 100 epoch；早停 patience 15（按 val AP）；batch 16；bf16 autocast；梯度裁剪 1.0。
- 学习率：backbone **5e-5**，新模块 **5e-4**（均由验证集选出）；α **1e-3**（预先设定，未调）。
- 数据增强（仅训练集）：
  - 水平翻转 0.5，并交换左右关键点。
  - 尺度 [0.75, 1.25]。
  - 旋转 ±15°（概率 0.6）。
  - 亮度/对比度 ±0.2，饱和度 ±0.1。
  - **不做色相变换**，以保留犀牛真实颜色分布。
- 种子 42 / 123 / 2026。每个运行按 **val OKS AP** 保存 `best.pth`。
- 评估：pycocotools `COCOeval(iouType='keypoints')` + AP-10K sigmas，**使用 GT bbox**，无 flip-test。
- **测试集使用**：
  - 超参数搜索、Model C 的 α 选择、checkpoint 选择都只用验证集。
  - 全部 18 个模型训练完成后写入 `outputs/EXPERIMENT_CONFIG_FROZEN.json`（配置文件 SHA-256 + checkpoint 列表），然后**只运行一次** test 评估。`evaluate.py` 在没有冻结文件时拒绝评估 test。

---

## 5. 超参数选择（仅验证集，Model A，3 种子）

| backbone / lr_backbone / lr_new | val AP |
|---|---|
| augreg / 1e-5 / 1e-4（任务书初始建议） | 0.654 ± 0.013 |
| augreg / 5e-5 / 1e-4 | 0.690 ± 0.016 |
| dino / 1e-5 / 1e-4 | 0.685 ± 0.011 |
| dino / 5e-5 / 1e-3 | 0.727 ± 0.014 |
| dino / 1e-4 / 5e-4 | 0.715 ± 0.030 |
| **dino / 5e-5 / 5e-4（选定）** | **0.734 ± 0.017** |

完整 11 组结果见 `outputs/report/hparam_search.csv`。第一轮最优点落在网格角上，因此扩展了一圈；扩展后确认它是内部最优。

- **公平性说明**：超参数只在基线 A 上调。这对 RhinoViT 不利，是保守选择，避免高估 D。
- **Model C 的固定 α**（val，3 种子）：0.1 → 0.736，0.5 → 0.729，**1.0 → 0.741**（选定，三者差异在噪声范围内）。

---

## 6. 消融结果

### 6.1 主表（`outputs/report/ablation_table.csv`；原始数据 `outputs/eval/{val,test}/metrics_per_run.csv`）

| Model | val AP | test AP | test AP50 | test AP75 | test AR | α（best ckpt，seed 123/2026/42） |
|---|---|---|---|---|---|---|
| A 2D PE（基线） | 0.724 ± 0.011 | **0.677 ± 0.012** | 0.952 ± 0.029 | 0.748 ± 0.020 | **0.725 ± 0.003** | – |
| B 仅深度 PE | 0.459 ± 0.040 | 0.357 ± 0.021 | 0.774 ± 0.029 | 0.284 ± 0.058 | 0.418 ± 0.021 | 1（固定） |
| C 2D + 固定 α 深度 | **0.742 ± 0.030** | 0.668 ± 0.001 | **0.957 ± 0.003** | 0.748 ± 0.033 | 0.719 ± 0.003 | 1.0（固定） |
| **D RhinoViT V1** | 0.708 ± 0.041 | 0.647 ± 0.041 | 0.927 ± 0.013 | **0.764 ± 0.021** | 0.702 ± 0.037 | 0.042 / 0.034 / −0.041 |
| D-控制：恒定深度 | 0.729 ± 0.013 | 0.659 ± 0.021 | 0.928 ± 0.029 | 0.725 ± 0.014 | 0.717 ± 0.014 | −0.001 / −0.001 / −0.000 |
| D-控制：打乱深度 | 0.716 ± 0.013 | 0.650 ± 0.030 | 0.927 ± 0.026 | 0.755 ± 0.012 | 0.704 ± 0.027 | −0.001 / −0.004 / 0.001 |

逐种子 test AP：

| Model | seed 42 | seed 123 | seed 2026 |
|---|---:|---:|---:|
| A | 0.663 | 0.684 | 0.684 |
| D | **0.600** | 0.668 | 0.673 |
| C | 0.667 | 0.669 | 0.667 |

D 的 seed 42 在第 17 个 epoch 就达到 val 最佳并早停，此时 α 已朝负方向偏移，是明显的离群点。去掉该种子后 D ≈ 0.670，仍不高于 A。

### 6.2 显著性（`paired_diff_vs_A_test.csv`，`bootstrap_oks_vs_A_test.csv`）

| vs A | AP 逐种子差 | 优于 A 的种子 | 实例平均 OKS 差 [95% bootstrap CI] | 实例 优/劣 |
|---|---|---|---|---|
| B | −0.30 / −0.35 / −0.31 | 0/3 | −0.172 [−0.210, −0.137] | 5 / 52 |
| C | −0.014 / −0.017 / +0.005 | 1/3 | −0.002 [−0.013, +0.010] | 29 / 28 |
| D | −0.016 / −0.011 / −0.063 | 0/3 | −0.008 [−0.015, −0.001] | 19 / 38 |
| 恒定深度 | −0.025 / −0.004 / −0.025 | 0/3 | −0.002 [−0.009, +0.006] | 27 / 30 |
| 打乱深度 | −0.066 / −0.028 / +0.012 | 1/3 | −0.007 [−0.014, −0.000] | 23 / 34 |

（逐种子差的顺序为 seed 123 / 2026 / 42。Bootstrap 是在 57 个测试实例上、对 3 个种子取平均 OKS 后重采样，**没有**覆盖训练随机性，因此只能作为辅助证据。）

### 6.3 解读

- **B**：去掉预训练的 2D 位置编码后，模型失去 DINO 预训练的空间先验。仅靠 14×14 的标量深度无法区分"左/右、上/下"位置（同一深度可能出现在 crop 任意位置），性能大幅下降，下降集中在 AP75 和四肢。这符合任务书对 Model B 局限性的预期。
- **C vs A**：AP 基本持平（−0.009），AP50 略高，且 3 个种子方差极小。没有证据表明固定 α=1 的深度编码有益或有害。
- **D vs A**：D 均值更低，主要被 seed 42 拉低；AP75 略高（+0.016，2/3 种子）。D 和两个控制组彼此之间无法区分。所以就算 D 有任何差异，也不能归因于"深度空间结构"。
- **α 动力学**（`outputs/figures/curve_alpha.png`）：
  - α 的梯度在 α=0 时非零（约 2–5×10⁻⁶），之后升到约 5×10⁻⁵。深度编码模块在 α 离开 0 后才获得梯度。这与设计一致，已由测试和训练日志验证。
  - 真实深度时，|α| 增长到约 0.04；恒定或打乱深度时 α 保持在 ±0.004 以内。也就是说，**优化器确实"利用"了真实深度的空间结构来降低训练损失，但这种利用没有转化为验证/测试泛化收益**。在 140 张训练图像的规模下，这更像是对训练集的额外拟合自由度。
- **特征尺度**（`feature_scale.png`，D）：patch embedding std ≈ 0.40，DINO 2D 位置编码 std ≈ 0.016，α·E_depth 从 0 增至约 0.014。DINO 的位置编码本身很小，所以 α≈0.04 时深度项已经与 2D 位置项同量级。
- **按关键点组**（test PCK@0.1，种子平均）：
  - 头部：A 0.969 / C 0.970 / D 0.975。
  - 颈/尾：0.956 / 0.953 / 0.956。
  - 前肢：0.840 / 0.853 / 0.840。
  - 后肢：0.879 / 0.876 / 0.860。
  - 爪部最难，例如 left_front_paw 只有 0.68–0.74。差异都很小，不足以支持"深度改善头部结构/四肢"之类的结论。
- **按可见关键点数**：≤10 个标注关键点的实例平均 OKS 约 0.73，14–17 个约 0.88，各模型趋势一致。遮挡或截断是主要难点，深度编码没有改变这一点（`outputs/eval/test/subgroup_oks.csv`）。

---

## 7. 计算性能（`outputs/benchmark/benchmark.json`）

测试条件：RTX 5080 Laptop GPU，batch=1，warm-up 30 次，重复 200 次（深度估计相关项 100 次），每段前后 `torch.cuda.synchronize()`。图像来自 val（678×1024），深度模型输入 518×784。

### 7.1 参数与 FLOPs

| 模块 | 参数 | GFLOPs | GMACs |
|---|---:|---:|---:|
| Model A（ViT-S + 头） | 24,292,497（全部可训练） | 11.485 | 5.743 |
| Model D（+ HDPE） | 24,342,290（全部可训练） | 11.504 | 5.752 |
| 其中 深度 MLP + α | 49,792 + 1（ViT 的 0.23%） | 0.019 | 0.010 |
| 其中 关键点头 | 2,626,833 | 2.288 | 1.144 |
| Depth Anything V2 Small（冻结） | 24,785,089 | 201.2 | 100.6 |

**统计方法**：使用 `torch.utils.flop_counter.FlopCounterMode`，只计 matmul / conv / attention 算子，1 MAC = 2 FLOPs，因此 MACs = FLOPs / 2。逐元素算子（GELU、LayerNorm、softmax、加法）不计入。

### 7.2 分阶段延迟（ms）

| 阶段 | mean | median | P95 |
|---|---:|---:|---:|
| 1 RGB 预处理（CPU 仿射裁剪 + 归一化 + H2D） | 0.96 | 0.91 | 1.06 |
| 2 单目深度估计 DA-V2-S（CPU processor + FP16 前向 + 上采样） | 20.16 | 20.03 | 21.36 |
| 2b 深度裁剪与归一化（CPU） | 1.80 | 1.80 | 1.90 |
| 2c 读取 FP16 深度缓存（bind mount 上的 `np.load`） | 9.18 | 9.11 | 9.85 |
| 3 Depth Patch Encoding | 0.11 | 0.10 | 0.18 |
| 4 ViT 前向，A（bf16） | 2.94 | 2.89 | 3.34 |
| 4 ViT 前向，D（含 HDPE，bf16） | 3.23 | 3.23 | 3.61 |
| 5 关键点头（bf16） | 0.28 | 0.25 | 0.38 |
| 6 后处理（解码 + 逆仿射，CPU） | 0.13 | 0.12 | 0.18 |

### 7.3 端到端（不含目标检测；使用 GT bbox）

| 流水线 | mean | median | P95 | FPS | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| A：无深度 | 4.35 | 4.34 | 4.79 | 229.8 | 302 MB |
| D：预计算深度缓存（**离线评估路径，不代表机载实时**） | 17.35 | 16.88 | 20.08 | 57.6 | 302 MB |
| **D：实时深度估计（机载真实路径）** | **27.29** | **27.00** | **29.68** | **36.6** | 379 MB |

仅模型前向（GPU）：

| 模型 | fp32 | bf16 |
|---|---:|---:|
| A | 2.84 ms | 3.38 ms |
| D | 3.02 ms | 3.31 ms |

batch=1 时 bf16 并不比 fp32 快（类型转换开销占主导）。

说明：

- 预计算缓存路径慢于预期，因为每帧从 Windows bind mount 读取 1.3 MB 的 `.npy`（9.2 ms）。这是存储 I/O，与模型无关。
- **实时深度估计占 D 端到端延迟的约 74%**。
- 上述数据是 RTX 5080 Laptop 的结果。在 RTX 3500 Ada 或机载设备上需要重新测量；`scripts/benchmark.py` 可直接复用。

### 7.4 训练与存储

| 项目 | 数值 |
|---|---|
| 训练前反向时间 | 约 0.5–0.6 s/epoch（不含验证与 checkpoint） |
| 训练峰值显存 | ≤ 1.07 GB |
| 非有限梯度步 | 全部 18 个运行中为 0 |
| `best.pth` | 92.7 MB × 18 = 1.67 GB |
| 深度缓存 | 252.7 MB |

主表中"每运行训练时间"列包含验证和 checkpoint I/O。A 的前两次运行在修复 checkpoint 写入频率（`ckpt_every: 10`，见 §9）之前完成，因此耗时偏高。

---

## 8. 深度估计器评估（`outputs/depth_analysis/`）

没有真实深度，因此只能做合理性检查（只用 train+val）：

- **前景分离**：91.2% 的犀牛实例中，框内中位逆深度高于外围环带（中位差 +0.28，归一化单位），即犀牛被估计为比周围更近。
- **地面趋势**：88.1% 的图像中，行中位逆深度与行号正相关（Spearman 中位数 0.72），符合地面斜视场景"下方更近"的规律。
- **定性观察**（`outputs/figures/depth_maps_val.jpg`）：犀牛轮廓、角、遮挡关系清晰。框外填充的中位值会在 crop 边缘形成人工平台；水面反光和栅栏区域有伪影。

**无人机视角风险**（尚未验证，AP-10K 无此类图像）：

- 正俯视时，场景近似平面，相对逆深度几乎只编码地形起伏和动物高度，动态范围很小。逐 crop 归一化会放大噪声。
- 高空小目标（犀牛只占几十像素）时，14×14 的 patch 均值深度基本失去体内结构。
- 运动模糊、强阴影、热浪会影响 DA-V2。
- 机载算力上，DA-V2-S 每帧约 100 GMACs，是姿态模型的约 17 倍。

需要用 Meru 无人机实拍数据（最好带 LiDAR/摄影测量真值）专门评估。

---

## 9. 测试与验证

`python -m pytest` → **33 passed**（`outputs/test_report.txt`）。覆盖内容：

- Docker 环境、PyTorch CUDA。
- 数据集加载（三个 split 的计数）、split 无泄漏、关键点标注。
- RGB/Depth/关键点对齐（4 种增强组合，合成坐标图读回误差 ≤ 1 crop 像素）、增强后 RGB 对齐。
- 水平翻转映射（索引交换、对合性、镜像坐标误差 ≤ 1/32 px）。
- 深度归一化鲁棒性（NaN、常数图）。
- Patch embedding / 位置编码 / 深度编码 / patch 顺序 / MHSA（6×64，12 层）/ 解码头 形状。
- 三种模式的前向与反向传播；深度融合梯度（α=0 时 α 有梯度，α≠0 后深度 MLP 有梯度）。
- **α=0 等价性（最大差 0.0，两种预训练权重）**；固定 α 不可训练；两种深度控制。
- bf16 混合精度；checkpoint 保存与加载（输出完全一致）。
- heatmap 亚像素解码、heatmap→原图坐标往返、评估指标（GT 作预测时 AP=1.0）、推理 benchmark。

调试中修复的问题（均为修正实现，没有放宽测试标准）：

1. 翻转测试最初要求逐像素完全相等，实际失败。排查发现 OpenCV 的定点双线性插值（INTER_BITS=5）会造成 1/32 px 的采样偏差。测试因此改为检查采样坐标一致到 1/32 px（这是更严格、更正确的几何检查）。
2. YAML 1.1 把 `1e-05` 解析为字符串，导致学习率错误。已修复命令行覆盖参数的解析。
3. `FlopCounterMode` 在 `torch.no_grad()` 下报错。改为在 grad 模式下只做前向计数。
4. 每个 epoch 写 270 MB 的续训 checkpoint，使训练变慢约 4 倍。改为每 10 epoch 写一次（`best.pth` 仍在每次 val 提升时保存）。这不影响训练轨迹。
5. 报告汇总脚本中 pathlib 会去掉 glob 的尾部 `/`，导致搜索表为空。已修复。

**可复现性说明**：cuDNN autotune 和非确定性 kernel 使同种子运行不能逐位复现。例如 A 在 seed 42 下，搜索阶段 val AP 为 0.748，正式运行为 0.713。

---

## 10. 可视化与失败案例（`outputs/figures/`）

| 文件 | 内容 |
|---|---|
| `depth_maps_val.jpg` | 原图 / 全图深度 / 带 14×14 网格的 crop / crop 深度 / Depth Patch Grid |
| `curve_train_loss.png`，`curve_val_loss.png`，`curve_val_ap.png` | 训练/验证损失、val AP 曲线 |
| `curve_alpha.png`，`feature_scale.png` | α 与 \|∂L/∂α\| 曲线、特征尺度 |
| `ablation_val.png`，`ablation_test.png` | 消融对比（均值 ± 标准差，点为各种子） |
| `test_predictions_sorted_00…04.jpg` | **全部 57 个测试实例**按 D 的 OKS 从差到好排序：GT / A / D 骨架、D heatmap、crop 深度。不做挑选 |
| `failure_cases_worst8.jpg` | 最差 8 例 |
| `attention_A_vs_D.jpg` | 12 例：CLS attention rollout 与最后一层"鼻子 patch"查询注意力，A vs D |
| `attention_heads_last_layer_D.jpg` | 最后一层 6 个注意力头各自的 CLS 注意力 |

**主要失败模式**（seed 42，D 与 A 相同）：

1. **多头犀牛重叠**：关键点"跳到"相邻个体上（GT 框 crop 中包含另一头犀牛的身体）。
2. **极端特写/截断**：头部特写、只露出局部的 crop，模型把所有 17 个点都预测在可见区域内，骨架交叉。
3. **低头觅食 + 植被/岩石遮挡**：前爪、后爪误差最大。
4. **侧卧个体**：四肢方向异常。

A 和 D 的注意力图几乎一致，与 α 很小相符。注意力图只作为辅助分析，**不能**作为模型学会"头部结构/环境关系"的证据。

---

## 11. 局限与诚实声明

- **GT bbox 协议**：全部精度数字都基于 AP-10K 真值框，**不是自主犀牛检测系统的性能**。V1 没有集成检测器，**端到端（检测 + 姿态）精度未评估**。§7 的端到端延迟同样不含检测。
- **行为与警戒**：V1 不包含行为分类器，也没有任何无人机干扰标注。犀角、进食、环境、颜色这几类特征只是设计目标，V1 中没有对应监督，也没有被验证。
- **数据规模**：test 仅 57 个实例、40 张图像，val 仅 26 个实例。只有 3 个种子。统计效力很低。
- **超参数只在 A 上调**；α 的学习率未调。在更大 α 学习率或其他深度表征下，结论可能不同。
- **未使用 flip-test**，所有模型一致，因此绝对 AP 低于常见报告值。
- **深度是 DA-V2-S 的相对逆深度**，没有真值，未在无人机视角验证。
- 不声称 HDPE 在算法上具有原创性：深度与位置编码融合的相关工作尚未系统检索。

## 12. 建议的下一步

1. 采集并标注 Meru 无人机视频帧（含犀角、耳朵关键点），在目标域上重新评估 HDPE。当前结果说明，地面视角小样本上不能期待深度带来收益。
2. 集成检测器（如在 `datasets/african-wildlife` 犀牛类上训练），报告检测 + 姿态的端到端 AP。
3. 若继续研究深度编码：
   - 尝试 per-patch 深度统计（均值 + 梯度/方差）而不是单个标量。
   - 尝试更多种子（≥5）和交叉验证（AP-10K split 2/3），以获得足够的统计效力。
4. 时序建模与行为接口：`RhinoViTPose.forward_features` 已经输出 CLS token 和空间特征图，可直接接未来的行为头。

---

## 附录：文件索引与复现

- 代码：`src/`、`scripts/`、`configs/`、`tests/`。运行方法见 `README.md`。
- 原始日志：`jobs/logs/*.log`、`checkpoints/<model>/seed*/{log.csv,stdout.log,config.json,summary.json}`。
- 原始结果：
  - `outputs/eval/{val,test}/`：`metrics_per_run.csv`、`per_keypoint.csv`、`per_instance_oks.csv`、`subgroup_oks.csv`、`keypoint_group_errors.csv`、`pred_*.json`（COCO 格式预测）。
- 汇总表：`outputs/report/*.csv`、`outputs/report/report_tables.md`。
- 超参数搜索：`outputs/hparam_search/`、`outputs/alpha_c_search/`（含逐 epoch `log.csv`）。
- Benchmark：`outputs/benchmark/benchmark.json`。深度分析：`outputs/depth_analysis/`。深度缓存元数据：`depth_cache/da2_small/meta.json`。
- 冻结记录：`outputs/EXPERIMENT_CONFIG_FROZEN.json`。
- Checkpoints：`checkpoints/{baseline,depth_only,fixed_depth,rhinovit,ctrl_const_depth,ctrl_shuffle_depth}/seed{42,123,2026}/best.pth`。
