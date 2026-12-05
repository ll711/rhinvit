# RhinoViT 冻结发布包 `rhinovit_frozen_2026-11-24` — 部署说明

**状态：模型训练已结束，本发布包中的权重、架构、预处理、类别映射、Unknown 阈值和推理配置全部冻结。**
本包只能用于推理与硬件对照实验。**不得**重新训练、微调、量化、剪枝、导出为其他精度，也**不得**修改任何文件。所有文件都由 `SHA256SUMS.txt` 校验。

参考环境（冻结时）：NVIDIA GeForce RTX 5080 Laptop GPU（16 GB），Docker 容器 `rhino-vit`。
下一阶段目标：在 **RTX 4060 Laptop GPU（8 GB）** 上部署**完全相同**的模型，与 RTX 5080 做硬件性能对照。

---

## 1. 目录结构

| 路径 | 内容 |
|---|---|
| `SHA256SUMS.txt` | 本包所有文件的 SHA-256（不含 `results/` 与 `RELEASE_MANIFEST.json`） |
| `RELEASE_MANIFEST.json` | 发布清单：模型、角色、第三方模型的 revision、golden 数据，以及 `SHA256SUMS.txt` 本身的哈希 |
| `configs/inference_config.json` | 冻结的推理配置：输入分辨率、裁剪方式、预处理、深度模型、检测器、精度、决策规则、姿态解码 |
| `configs/models.json` | 每个模型的冻结信息：架构变体、是否用深度、姿态头是否训练过、权重 SHA-256、Unknown 阈值及其来源、验证与测试指标 |
| `configs/class_mapping.json` | 11 个细类 → 3 个粗类（Rhinoceros / Other Animal / Background） |
| `weights/recognizer/<run>/best.pth` | 识别模型权重。与训练产出的 `checkpoints/crossview/<run>/best.pth` **逐字节相同**（构建时已校验 SHA-256） |
| `weights/third_party/owlv2-base-patch16-ensemble/` | OWLv2 检测器的完整本地副本（固定 Hugging Face revision，Apache-2.0），附 `SOURCE.json` |
| `weights/third_party/depth-anything-v2-small-hf/` | Depth Anything V2 Small 的完整本地副本（固定 revision，Apache-2.0），附 `SOURCE.json` |
| `code/model.py`、`code/src/...` | 项目原始代码的**逐字节**副本：`model.py`（RhinoSpatialModel）、`src/crossview/{model,data,labels}.py`、`src/data/{transforms,ap10k_meta}.py`、`src/metrics/decode.py` |
| `code/rhinovit_deploy/` | 只做推理的包：冻结加载、第三方模型、裁剪、端到端流水线、golden 校验 |
| `code/tools/verify_release.py` | 部署后的完整性与数值一致性校验 |
| `code/tools/benchmark_release.py` | 硬件性能测试（两台机器使用同一协议） |
| `code/tools/infer_frames.py` | 对图片文件夹或视频做推理，输出 JSON / CSV 和可选的标注视频 |
| `code/tools/make_reference.py` | 冻结时在 RTX 5080 上生成参考输出（**部署机不要运行**） |
| `golden/` | 冻结的测试输入，以及 RTX 5080 上的参考输出（见 §4） |
| `env/` | 依赖清单：`requirements_deploy.txt` 是精确版本；另有 `pip freeze` 全量、项目的 Dockerfile、compose.yaml、requirements.txt，以及参考 GPU 的 `nvidia-smi` 和环境信息 |
| `results/` | 每台机器自己的校验与性能结果（`verify_<gpu>.json`、`benchmark_<gpu>.json`），**不在** SHA 校验范围内 |

## 2. 模型

`configs/models.json` 中 `role = "primary"` 的 4 个模型是本阶段的主角：

| 模型 ID | 说明 | 用深度 | 姿态头 | Unknown 阈值来源 |
|---|---|---|---|---|
| `r2_D_s123` | **默认模型。**第 2 轮主模型（预先登记的规则：近距离验证集 fine macro-F1 最高），零样本 | ✅ | ✅ | 近距离验证集 |
| `r2_E_s123` | 第 2 轮 Model E 代表（cross-view 增强；零样本无人机召回最高），零样本 | ✅ | ✅ | 近距离验证集 |
| `da_r2_D_s123` | D 的无人机域适应版本（可选实验；在 DA-val 上选出的代表） | ✅ | ✅ | DA-val |
| `da_r2_E_s42` | E 的无人机域适应版本（可选实验；在 DA-val 上选出的代表） | ✅ | ✅ | DA-val |

另外包含次要模型：`r2_A_s123`、`r2_B_s123`、`r2_C_s123`（第 2 轮 A/B/C 代表），以及 D/E 和 DA-D/DA-E 的其余种子，共 15 个。
第 1 轮、V1、K 选择与冒烟测试的权重**没有**放进本包，但都保存在项目的 `checkpoints/` 中，并由 `freeze/2026-11-24/WEIGHTS_SHA256.txt` 记录哈希。

- 零样本模型的 `models.json` 中还记录了 `unknown_threshold_drone_recalibrated_on_DA_val`：在 DA-val 上重新估计的阈值。它**只供分析参考**，冻结的默认阈值仍是 `unknown_threshold`。
- 每个模型的验证指标与测试指标都写在 `models.json` 里，详细结果见项目报告 `reports/RHINOVIT_CROSS_VIEW_RECOGNITION_REPORT.md` 与 `reports/RHINOVIT_PROJECT_SUMMARY_REPORT.md`。

## 3. 冻结的推理规范（摘要；完整版见 `configs/inference_config.json`）

1. **检测**：OWLv2，文本查询 `"a photo of an animal"`，fp16 autocast，分数阈值 **0.2**（事先固定，从未在 WildBox 上调整），过滤短边 ≤ 4 px 的框。
2. **深度**（仅深度模型）：Depth Anything V2 Small，fp16。输入高 518 px，宽为 14 的倍数；bicubic 缩小，输出 bilinear 放大回原尺寸；每张图按 2–98 百分位归一化到 [0, 1]（相对逆深度，1 = 近）。
3. **裁剪**：以框为中心、边长 = 1.5 × max(w, h) 的正方形，warp 到 **224×224**。RGB 经过 JPEG（质量 95）往返，深度经过 PNG uint8 往返（0 表示无效）。这一步与训练和评估完全相同。
4. **模型输入**：在 224 crop 上取中心视图，缩放系数 1.2（等效外扩 1.25 倍）；ImageNet 均值和方差归一化；深度按单个 crop 做鲁棒归一化。
5. **识别**：`model.eval()`、`requires_grad_(False)`，所有前向都在 `torch.inference_mode()` 下执行；默认 **bf16 autocast**（与全部已报告结果一致），fp32 可作为参考；batch 128。
6. **决策**：细类取 11 类 softmax 的 argmax；粗类取细类概率按粗类求和后的 argmax；当最大细类概率 < 该模型的阈值 τ 时，显示 **`Unknown`**。显示格式为 `Rhinoceros | Confidence: 96.2%` 或 `Unknown`。
7. **姿态**（仅 `pose_head_trained = true` 的模型）：17 个 AP-10K 关键点，56×56 热图，argmax 加 1/4 像素偏移解码；峰值 ≥ 0.3 才绘制。无人机视角的关键点**没有真值，只用于可视化**。
8. **行为**：不提供。没有人工审核的行为标注，行为头从未训练。

## 4. Golden 数据与数值一致性

| 文件 | 内容 |
|---|---|
| `golden/golden_crops.pkl` | 3 组固定 crop（已编码的 JPEG/PNG 字节）。`drone_zs`：256 个，来自 WildBox 零样本测试集；`close`：128 个，来自近距离测试集；`da_test`：192 个，来自 DA-test。按类别分层抽样，随机种子 2026 |
| `golden/frames/` + `golden_frames.json` | 4 张完整的 1080p WildBox 帧（2 张犀牛、1 张大象、1 张斑马），附 GT 框 |
| `golden/bench_frames/` | 60 张连续帧（WildBox `rhin2/DJI_20250218175311_0031_D/seg1`），**只用于性能测试**，两台机器使用完全相同的输入 |
| `golden/reference_rtx5080.npz` | RTX 5080 上全部 15 个模型在 3 组 golden crop 上的 bf16 和 fp32 概率，以及姿态模型的关键点 |
| `golden/reference_rtx5080_frames.json` | RTX 5080 上 4 个主模型在 golden 帧上的端到端输出：检测框、物种、置信度、关键点 |
| `golden/experiment_reference.npz` + `experiment_consistency.json` | 原始实验评估脚本保存的预测，以及本发布包代码与它们的一致性对比（证明发布包复现了报告中的实验） |

数据许可：WildBox（CC-BY-4.0，Shukla et al.）、AP-10K 和 NESTLER（CC-BY-4.0）。

## 5. 在 RTX 4060 Laptop（8 GB）上部署的步骤

1. **复制整个文件夹**，保持目录结构，不要改动任何文件。
2. **准备环境**。推荐方式：使用项目的 Docker 镜像（`env/project_Dockerfile`、`env/project_compose.yaml`）。或者在同一 Python 版本下按 `env/requirements_deploy.txt` 安装**完全相同的版本**；`torch` 需要安装对应 CUDA 版本的 wheel。
   - `transformers` 的版本必须一致：OWLv2 和 Depth Anything V2 的模型代码在 transformers 包内，版本变化可能改变输出。
   - 4060（Ada，sm_89）支持 bf16；需要显卡驱动支持所用的 CUDA 版本。
3. **校验**（离线运行：代码强制设置 `HF_HUB_OFFLINE=1`，只读取本包内的权重）：
   ```
   cd rhinovit_frozen_2026-11-24
   python code/tools/verify_release.py
   ```
   它依次检查：所有文件的 SHA-256；15 个模型在 golden crop 上的 bf16 和 fp32 输出与 RTX 5080 参考的差异；4 个主模型在 golden 帧上的端到端输出。结果写入 `results/verify_<gpu>.json`，输出 `PASS` 时进程退出码为 0。
   - 通过标准：fp32 最大概率差 ≤ 2e-3；bf16 平均概率差 ≤ 5e-3；在明显非并列的样本上，类别判定不能改变；检测框全部匹配（IoU ≥ 0.9），分数差 ≤ 0.02。
   - 不同 GPU 架构的浮点结果不会逐位相同，所以采用容差比较。
4. **性能测试**（与 RTX 5080 完全相同的协议和输入）：
   ```
   python code/tools/benchmark_release.py            # 全部 15 个模型 + 组件 + 主模型完整流水线
   python code/tools/benchmark_release.py --models primary
   ```
   结果写入 `results/benchmark_<gpu>.json`，内容包括：参数量、GFLOPs、bs1 fp32 / bs1 bf16 / bs16 / bs64 的延迟与吞吐、峰值显存、OWLv2、Depth Anything V2、JPEG 解码，以及完整流水线的 FPS 和显存。
   - **显存提示**：主模型的完整流水线（OWLv2 + 深度 + 识别器）在 RTX 5080 上的峰值显存见 `results/benchmark_nvidia_geforce_rtx_5080_laptop_gpu.json`。8 GB 卡上请关闭其他占用显存的程序后再测。
5. **推理**：
   ```
   python code/tools/infer_frames.py --input <图片文件夹或视频> --out <输出文件夹> [--model r2_D_s123] [--render]
   ```

## 6. 禁止事项

- **不得修改文件。**修改会导致 `verify_release.py` 失败，也会使对照实验失效。
- **不得改变推理设定**：不得调整输入分辨率、裁剪、阈值，不得使用 TensorRT / ONNX / int8 / fp16 权重转换，不得剪枝或蒸馏。所有这些都属于“修改模型”。
  - 如果下一阶段需要研究这些优化，应作为**新的、单独登记的实验**，并保留本包作为基线。
- **不得把 WildBox golden 数据用于训练。**
