# RhinoViT V3-CvT-D 测试包（RTX 4060 Laptop）

本包包含 V3-CvT-D 对照实验在 RTX 5080 Laptop 上训练好的 4 个冻结模型，用于在 RTX 4060 上做硬件对比和陌生视频推理。
包里不重新训练、不微调、不量化，**也不读取或评估任何真值**：只输出每帧的检测结果，由你自己评估。

| 模型 | 说明 |
|---|---|
| `Baseline` | 原始 RhinoViT V3（ViT-S/16，DINO 初始化） |
| `A_CvT` | V3 + CvT-13 编码器，只用 RGB（**推荐**） |
| `B_CvT_DepthInput` | A + 原有相对深度输入（同时运行 Depth Anything V2） |
| `C_CvT_DepthAttn` | A + 深度感知注意力（同时运行 Depth Anything V2） |

检测阈值和 Unknown 阈值都是 5080 上**只用验证集**选定的固定值（在 `models/<模型>/DONE.json` 里），
在盲测视频上请不要调整，否则结果就不再是独立的泛化测试。

## 目录
- `rhinovit_v3_cvt_4060.py`：唯一的入口程序（自检、测速、推理、报告）
- `RhinoViT V3-CvT-D.py`、`rhinovit_v3/`：模型代码（与 5080 上训练时完全相同的副本）
- `models/<模型>/best.pth`：4 个模型的权重；`DONE.json` 里是阈值和训练记录
- `hf_cache/`：Depth Anything V2 Small 的离线副本（B、C 使用，不需要联网）
- `selftest/`：16 帧 DA-test 画面、5080 上算出的深度图和 5080 的模型输出（用于一致性自检）
- `reference_5080/`：同一程序在 RTX 5080 上的自检和测速结果（用于对比）
- `reports/`：V3-CvT-D 对照实验报告和图表
- `Dockerfile`、`compose.yaml`、`requirements.txt`：与上一个 4060 包相同的环境（镜像 `rhino-vit:cu128`）；
  容器名改为 `rhino-vit-cvt`，不会和上一个包冲突

## 在 RTX 4060 上运行
1. 解压到任意位置（例如 `D:\Github\rhinovit_v3_cvt_4060`），保持目录结构不变。
2. 环境：上一个包已经在这台电脑上载入或构建过 `rhino-vit:cu128` 镜像，可以直接使用；如果没有，在包目录运行 `docker compose build`。
3. 自检 + 测速 + 演示推理（约 10 分钟）：
   ```
   docker compose run --rm vit python rhinovit_v3_cvt_4060.py
   ```
   输出在 `results/<显卡名>/`：`report.md`（和 5080 的对比）、`selftest.json`、`bench.json`、`demo_infer/`。
4. 推理你自己的视频或图片：把视频或图片放到包目录下的 `inputs/` 文件夹（容器只能看到包目录），然后运行：
   ```
   docker compose run --rm vit python rhinovit_v3_cvt_4060.py --mode infer --input inputs/<视频文件或文件夹> --fps 1
   ```
   - 文件夹会递归查找里面所有的视频和图片；图片按原样读取，视频按 `--fps`（默认每秒 1 帧）抽帧，抽出的帧以无损 PNG 保存后再推理。
   - `--stride 1`：视频每一帧都推理；`--max-frames 300`：每段视频最多取 300 帧。
   - `--models A_CvT,Baseline`：只跑部分模型（默认 4 个全跑）。
   - `--render all|recommended|none`：画标注图（默认只给 A_CvT 画）。
   - `--domain closeup`：近景照片使用 AP-10K 验证集选出的阈值（默认 `drone`，用无人机验证集的阈值）。
   - 显存不够时加 `--batch 4`。
   输出在 `results/<显卡名>/infer_<输入名>/`：
   - `detections_<模型>.csv`：每个检测一行，记录所有分数 ≥ 0.05 的检测，方便你自己画 PR 曲线
   - `detections_all_models.jsonl`：4 个模型的检测合在一个文件里
   - `summary.json`：每个模型、每段视频的帧数、超过阈值的动物数、犀牛数、速度、显存
   - `annotated/<模型>/*.jpg`：标注图（绿色 = 犀牛，橙色 = 其他物种或 Unknown）

## 检测结果字段
| 字段 | 含义 |
|---|---|
| `source`, `frame_index`, `time_s`, `image` | 来源视频或图片、帧号、时间（秒）、送入模型的帧文件 |
| `x, y, w, h` | 原始分辨率下的框（左上角坐标 + 宽高，像素） |
| `score` | 目标性分数 |
| `above_threshold` | `score` ≥ 该模型的固定阈值（验证集选定） |
| `label` | 物种；最高概率低于 Unknown 阈值或预测为背景时为 `Unknown` |
| `top_species`, `top_species_prob`, `rhino_prob` | 概率最高的物种及其概率、犀牛概率 |
| `is_rhino` | 最终判定为犀牛：`above_threshold` 且 `label == Rhinoceros` |

在 5080 的 DA-test 上（训练时没见过的飞行日，1,924 头犀牛），`is_rhino` 的召回 / 精度分别是：
Baseline 0.731 / 0.877，A_CvT 0.950 / 0.948，B 0.944 / 0.965，C 0.943 / 0.936。详见 `reports/V3_CVT_D_COMPARISON_REPORT.md`。
