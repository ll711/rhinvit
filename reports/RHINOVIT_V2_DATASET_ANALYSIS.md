# RhinoViT V2 — 视频数据集分析报告

日期：2026-11-23。本阶段只做数据下载、标注审计、统计、时序序列构建和可视化。**未修改 RhinoViT V1 模型，未开始 V2 训练**。V1 的代码、权重和结果全部保留，全部 33 个 V1 测试仍然通过（目前共 40 个测试）。

---

## 0. 结论摘要

| | WildBox（犀牛子集） | Animal Kingdom（AR） |
|---|---|---|
| 获取状态 | ✅ 已下载，SHA 校验与大小核对全部通过 | ⚠️ 只获取了**公开元数据**（`AR_metadata.xlsx`）。**视频与标注 CSV 需要官方表单申请，尚未获取**（见 §4.1） |
| 视角 | 无人机斜视/俯视，肯尼亚 Ol Pejeta Conservancy | 地面拍摄的网络视频（多为 YouTube 风格），非无人机 |
| 犀牛规模 | 19 个视频，100 个 segment，**18,181 帧**，**46,013 个犀牛框**，**259 条轨迹**，30.3 分钟（10 Hz） | **34 个片段**（train 15 / test 19） |
| 行为标签 | **无** | 140 类多标签动作。犀牛片段只涉及 9 种动作，以 Walking（19）和 Attending（11）为主；Eating 仅 1 个（在 test） |
| 主要风险 | 同一拍摄 session（同一群犀牛、相隔数分钟）跨 train/val：**val 中 91% 的轨迹受影响** | 犀牛样本极少；公开元数据中约 7.7% 片段的标签 ID 与文字配对不一致（犀牛 34 个片段全部一致） |
| 最适合的任务 | 无人机视角的 2D/3D 检测、多目标跟踪、朝向/位姿、相机运动补偿后的运动学分析 | 大型食草动物（1,085 个片段）多标签行为识别预训练，再迁移到犀牛 |

> 两套数据都**没有**"犀牛察觉无人机 / 警戒状态"的标注。WildBox 没有任何行为标签；AK 的"Attending / Sensing / Startled"是一般性的注意或感知行为，并非针对无人机的警戒，也不是无人机视角。

---

## 1. WildBox

### 1.1 来源与下载

| 项目 | 内容 |
|---|---|
| 仓库 | HuggingFace `3DOMFBK/WildBox`，revision `7f0c0b13b26a…`，**CC-BY-4.0**，无访问限制 |
| 论文 | Shukla et al., *WildBox*, NeurIPS 2026 D&B, arXiv:2606.21309 |
| 已下载内容 | `rhin1/`（12 个视频 zip）、`rhin2/`（7 个视频 zip）、`WildBox_train.json`、`WildBox_val.json`、`metadata/`、`README.md` |
| 完整性 | 全部文件与 HF 记录的大小一致，zip `testzip()` 无损坏，清单见 `datasets/wildbox/download_manifest.json` |
| 解压方式 | 按官方要求原地解压到各自的组文件夹，原始 zip 保留不动 |

物种说明：论文写明黑犀和白犀都统一标为 "rhino"，未提供物种细分。拍摄地为肯尼亚 Ol Pejeta Conservancy，与 Meru 同属肯尼亚，但生境未必相同。

### 1.2 数据格式

每个视频 zip 解压后为 `<video>/seg{N}/`，包含：

- `frame_NNNNNN.jpg`：1920×1080 RGB 帧，文件名中的 NNNNNN 是**原视频帧号**。抽样核验 11 张，均为 (1080, 1920, 3)。
- `cameras.json`：逐帧内参 K（3×3）和外参 [R|t]（3×4，世界→相机，以该 segment 第一帧为世界原点）。
- `kitti_labels/*.txt`：KITTI 3D 格式，16 个字段，位于逐帧"直立校正"坐标系，位置为立方体底面中心，尺寸顺序 (h, w, l)，朝向为 `ry`。
- `calib/*.txt`：逐帧 `P2` 和 `R0_rect`。
- `tracking_summary.json`：标注工具原生格式。
- `WildBox_{train,val}.json`（Omni3D/COCO 格式）：
  - 图像字段：`file_path`、`K`。
  - 标注字段：`bbox`(XYWH)、`center_cam`、`R_cam`(3×3)、`dimensions`、`bbox3D_cam`、`track_id`、`truncation`、`visibility`、`valid3D`、`bbox_source`。
  - `info` 字段：`scene_scales`（每个 segment 的尺度因子）、`tracking_provenance`。

坐标与尺度：每个 segment 的 3D 坐标都除以"有效立方体到相机的中位深度"，因此中位深度 ≈ 1。**单位是相对单位，不是米**。

### 1.3 审计结果（`outputs/v2/wildbox/audit_summary.json`）

**完整性与一致性**
- 问题数 **0**：JSON 引用的 JPEG 全部存在，磁盘帧数与 JSON 一致；每一帧的 KITTI 标签行数都等于 JSON 中的标注数；`cameras.json`、`calib/`、`tracking_summary.json` 齐全。
- 与官方 `metadata/*.csv` 交叉核对：100 个 segment、259 条轨迹，帧数、标注数、轨迹数**全部一致**。
- 每个 segment 的标注来源（provenance）都是 `corrected`（人工修正过）。

**2D 框与遮挡字段**
- 2D 框来源：`sam3` 46,003 个，`vggt` 10 个。即 2D 框来自分割模型，再经人工修正的轨迹导出，并非逐框手工绘制。
- 所有犀牛的 `truncation` 恒为 0、`visibility` 恒为 1.0、`valid3D` 全为 True。**遮挡和截断字段在本子集中没有信息量**。

**真实帧间隔**
- 全部 100 个 segment 中，相邻标注帧的原视频帧号差的众数都是 **6**（18,079 个间隔），只有 2 处间断：
  - `DJI_20250217155025_0002_D/seg9`：间隔 108 帧；
  - `DJI_20250304161940_0002_D/seg1`：间隔 138 帧。
- 论文写明"frames are sampled at 10 Hz"。因此标注时间步为 **0.1 s**，推断原视频约 60 fps。论文没有直接给出原视频帧率，这是推断值。
- 内参：fx 在不同 segment 间为 2,078–7,644 px，**同一 segment 内最多变化 1,497 px**，说明存在变焦。

**规模**

| Split | 视频 | Segment | 帧 | 犀牛框 | 轨迹 | 时长 @10 Hz | 每帧最多犀牛数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 15 | 72 | 13,221 | 28,381 | 161 | 22.0 min | 5 |
| val | 4 | 28 | 4,960 | 17,632 | 98 | 8.3 min | 5 |
| **合计** | **19** | **100** | **18,181** | **46,013** | **259** | **30.3 min** | – |

**轨迹与目标尺寸**
- 轨迹长度：中位数 200 帧（20 s），最短 13 帧。segment 长度上限为 200 帧；只有 2 条轨迹短于 32 帧；9 条轨迹内部有间断。
- 每帧犀牛数：100 个 segment 中有 36 个只有 1 头，其余为 2–5 头（群体）。
- 目标尺寸：框宽中位数约 197 px、高约 170 px（四分位 114–288 px），中位面积约占画面 1.7%（0.2%–33%）。

**注意：轨迹 ≠ 个体。** `track_id` 只在单个 segment 内有效，同一头犀牛在同一视频的不同 segment 中会获得新 `track_id`，数据中**没有跨 segment 的身份关联**。论文也没有报告犀牛个体数。

### 1.4 相机运动与动物运动（`animal_speed_by_window.csv`，`tracks_audit.csv`，`camera_translation.csv`）

用外参把每帧的 3D 立方体中心变换到该 segment 的世界坐标系，并用体长（立方体最大边）归一化，得到与尺度无关的速度。

**① 必须用 ≥1 s 时间窗。** 速度分位数（体长/秒）：

| 时间窗 | P25 | 中位数 | P75 | P90 |
|---|---:|---:|---:|---:|
| 0.1 s（逐帧） | 0.165 | 0.31 | 0.555 | 0.91 |
| 1 s | 0.039 | 0.105 | 0.255 | 0.385 |
| 5 s | 0.021 | 0.075 | 0.217 | 0.337 |

逐帧速度明显偏高，说明 3D 标注存在帧间抖动。1 s 时间窗中有 31% 的速度低于 0.05 体长/秒（近似静止），5 s 时间窗中为 43%。

**② 图像平面上的框位移不能代表动物运动。** 把每一步的像素位移分解为两部分：
- "相机引起"：假设动物不动，把上一帧的 3D 位置用新相机重新投影所得的位移；
- "动物引起"：实际位置相对上述预测位置的残差。

每条轨迹的中位数（px/s）：

| 分量 | 中位数 | 四分位范围 |
|---|---:|---:|
| 相机引起 | 26.3 | 14.0–75.9 |
| 动物引起 | 40.9 | 26.7–57.0 |
| 实际观测 | 43.7 | 27.9–79.8 |

39% 的轨迹以相机引起的运动为主。散点图中两个分量沿对角线高度相关，这符合无人机跟拍的特点：镜头随犀牛转动，两种运动在画面上相互抵消。

**③ 相机状态。**
- 旋转角速度：各 segment 中位角速度的中位数为 0.71°/s；各 segment 内 P90 角速度的 90 分位数约 9.7°/s。
- 平移：单个 segment 内的净位移中位数为 0.072 个归一化单位（相对中位深度 1），47/100 个 segment 的净位移 < 0.05（近似悬停）。
- 再加上变焦，后续时序建模应当把相机外参或相机运动作为显式输入或补偿项，而不能用框的轨迹直接当作行为特征。

**④ 尺度一致性。** 相机平移量级（约 0.01 单位/秒）与"中位深度 = 1"的设定吻合，世界坐标系下的轨迹平滑合理（`wildbox_camera_vs_animal_trajectories.png`）。据此判断外参与 3D 标注处于同一尺度，但这只是合理性检验，没有外部真值。

### 1.5 时序序列构建（`src/data/wildbox.py`）

- **索引**：`build_track_index` 按 `(video, segment, track_id)` 构建个体时序序列。保留原视频帧号、逐帧 K/外参（另行按帧名读取）、2D/3D 框、`R_cam` 和尺寸。在帧号间隔大于该 segment 众数步长的位置切分成"连续段"。导出文件为 `outputs/v2/wildbox_rhino_track_index.json`（26.5 MB）。
- **采样**：`TrackClipSampler(length, step, hop)` 只在连续段内取片段，支持 8/16/32 帧。`step` 以标注帧为单位（1 = 10 Hz，2 = 5 Hz），**不对视频统一重采样**，并保留原始帧号。片段永远不跨视频，因此也不跨划分。
- **上下文裁剪**：`clip_context_box` 为整个片段取一个固定的正方形窗口（所有框的并集 × 2.0），保留草地、灌木、道路和相邻个体，避免裁剪框随动物抖动，相机运动在片段内依然可见（`wildbox_clip_strips_len16.jpg`）。

**可用片段数**（不重叠，step = 1 / step = 2；括号内为逐帧滑动）：

| 长度 | train | val |
|---|---|---|
| 8 帧 | 3,517 / 1,691（27,167） | 2,196 / 1,055（16,946） |
| 16 帧 | 1,690 / 831（25,796） | 1,050 / 520（16,162） |
| 32 帧 | 831 / 402（23,120） | 520 / 256（14,594） |

注意：同一条轨迹内的相邻片段高度相关。真实的独立样本量约为 **259 条轨迹 / 12 个拍摄 session**，而不是几千个片段。

测试：`tests/test_wildbox.py` 共 7 项，覆盖与官方 metadata 逐条一致、视频不跨划分、片段时间连续（帧号间隔 = step × 6）、上下文框包含所有框。全部通过。

### 1.6 数据泄漏风险（`videos_audit.csv`）

| 风险 | 状态 |
|---|---|
| 同一视频的相邻帧跨划分 | ✅ 不存在。官方按视频划分，19 个视频互不重叠，采样器也不会跨视频 |
| **同一拍摄 session / 同一群个体跨划分** | ❌ **存在**（见下文） |
| 同一个体在不同 segment 中重新编号 | ⚠️ 存在于同一划分内部。若在 train 内部再切出 val，必须按视频（最好按 session）切分 |
| 与 V1（AP-10K）的重叠 | ✅ 来源不同（地面照片 vs 无人机视频），无重叠 |

**session 跨划分的细节**（按视频文件名中的时间戳，间隔 < 30 分钟视为同一 session，共 12 个 session）：
- **2025-02-18 17:53–18:00**：val `0031`、`0032` 与 train `0033`、`0034` 相隔 3–7 分钟，画面中是同一条土路旁的约 5 头犀牛，几乎可以确定是同一群个体。
- **2025-02-25 09:59 / 10:02**：train `0004` 与 val `0005`。
- 合计 val 98 条轨迹中有 **89 条（91%）**、val 帧中有 **68.5%** 与训练视频同 session。只有 `DJI_20250225165243_0018_D`（9 条轨迹）来自纯 val session。

**建议**：
- 继续报告官方划分的结果，以便与 WildBox 基线比较。
- 同时报告 **session 分组的评估**，例如只用 `0018` 作为纯净 val，或做按 session 分组的交叉验证。
- 若需要 test 集，应整体留出若干 session，而不是若干视频。

### 1.7 存储开销

| 内容 | 大小 |
|---|---:|
| 原始 zip（19 个） | 7.24 GB |
| 解压内容 | 7.27 GB（JPEG 7.21 GB，JSON 50.5 MB，txt 11.0 MB） |
| 顶层 JSON（含全部 6 个物种） | 335 MB |
| metadata + README | < 0.2 MB |
| 序列索引 | 26.5 MB |
| **磁盘合计** | **约 14.9 GB（13.8 GiB）** |

下载耗时 534 s，解压约 7 分钟。D 盘剩余约 111 GB。

---

## 2. Animal Kingdom（Action Recognition）

### 2.1 获取方式与当前状态

- 官网 https://sutdcv.github.io/Animal-Kingdom/ 提供的视频、标注和代码都要**通过官方表单申请**（任务书给出的 Google Form；AR README 页面指向一个 Microsoft Forms 链接）。我**没有**绕过申请。
- 已获取的只有官网公开直链提供的两个文件，保存在 `datasets/animal_kingdom/public_metadata/`：
  - `AR_metadata.xlsx`（1.6 MB），含 AR / CARe / Action / Animal 四张表；
  - `README_action_recognition.html`。
- AR README 说明标注为 Charades 格式的 CSV，列为 `clip_id`、`clip_number`、`frame_number`、`clip_path`、`action_labels`。

### 2.2 元数据审计（`outputs/v2/animal_kingdom/`）

**数据规模与标签**
- AR 片段共 30,100 个，官方划分 **train 24,004 / test 6,096**，**没有 val**。
- 动作类别共 140 类：Action 表中 139 个有 ID（0–138），另有 `Yawning` 的 ID 为空，但 `labels` 列中以 139 出现（77 个片段使用）。
- 动作分属 17 个大类，其中 Movement 46、Maintenance 13、Aggressive 13、Defensive 10，Feeding、Resting 等也是单独的大类。完整列表见 `action_classes_140.csv`。

**数据质量问题**
- 411 个 `list_animal_action` 单元格是"把列表编码成字符串再放进列表"的双层格式，已递归解析。
- 7,096 处动作名大小写与 Action 表不一致（如 `Shaking Head` vs `Shaking head`），已统一为规范名称。
- 规范化之后，仍有 **2,309 个片段（7.7%）** 的 `labels` 数字 ID 与文字配对不一致：2,066 个是 ID 更多，230 个是两者不同，13 个是配对更多。例如文字配对为 `Lying Down`（70），而 ID 列给出 74（`Lying on its side`）。正式使用前需要确定以哪一列为准，建议以官方训练代码实际读取的标注 CSV 为准。**34 个犀牛片段全部一致**。

### 2.3 犀牛片段（`rhino_clips.csv`，`rhino_action_distribution.csv`）

**规模与物种**

| | 数量 |
|---|---|
| 片段 | **34**（train 15 / test 19） |
| 物种标签 | `Rhinoceros` 31、`White Rhinoceros` 3、`Rhinoceros Young` 1 |
| 与其他物种同框 | 26 个 |
| 每个片段的犀牛动作数 | 均值 1.53，最多 4 |

**动作分布**（按片段计）：

| 动作 | 大类 | train | test |
|---|---|---:|---:|
| Walking | Movement | 9 | 10 |
| Attending | Sensing | 7 | 4 |
| Attacking | Aggressive | 3 | 4 |
| Chasing | Aggressive | 5 | 2 |
| Moving | Movement | 0 | 3 |
| Running | Movement | 1 | 1 |
| Fleeing | Defensive | 1 | 0 |
| Sleeping | Resting | 1 | 0 |
| Eating | Feeding | 0 | 1 |

**结论**：只靠犀牛样本无法训练或可靠评估行为分类。Feeding 和 Resting 在 train 中分别只有 0 和 1 个样本。

### 2.4 大型食草动物迁移池（`large_herbivore_clips.csv`）

纳入的子类：犀牛、大象、河马、长颈鹿、斑马、马、貘、牛/水牛/野牛、鹿/羚羊、山羊/绵羊/北山羊、羊驼/骆驼。

- 去重后共 **1,085 个片段**（train 912 / test 173）。
- 按子类：马 436、鹿/羚羊 259、山羊/绵羊 96、大象 82、长颈鹿 76、牛/水牛 62、犀牛 34、斑马 28、河马 12、貘 11、羊驼/骆驼 1。
- 注意马占 40%，而且多为家养环境，存在领域偏差。

### 2.5 目标行为与真实标签的对应（`target_behaviour_label_candidates.csv`）

以下对应关系是我根据 139 个官方动作名称和描述人工核对后**提出的分组，不是官方分类体系**。表中只列出真实存在的标签。格式为"犀牛 train/test；大型食草动物 train/test"。

| 目标行为 | 对应的真实 AK 标签（犀牛 / 大型食草动物） |
|---|---|
| Feeding | Eating（0/1；164/11）、Drinking（0/0；23/6）、Biting（0/0；1/1） |
| Walking | Walking（9/10；317/60）、Moving（0/3；4/4） |
| Running | Running（1/1；163/34）、Fleeing（1/0；21/9）、Chasing（5/2；12/4）、Escaping（0/0；6/0） |
| Resting | Keeping still（0/0；130/26）、Standing（0/0；25/4）、Sitting（0/0；9/0）、Lying down（0/0；3/1）、Sleeping（1/0；1/0）；Resting、Lying on its side 均为 0 |
| Head Movement | Shaking head（0/0；36/0）、Having a flehmen response（0/0；10/3）、Turning around（0/0；2/0）；Doing a neck raise、Rubbing its head 均为 0 |
| Environmental Interaction | Exploring（0/0；39/3）、Digging（0/0；18/0）、Manipulating object（0/0；2/1）、Rolling（0/0；1/1）、Swimming、Washing 各 1；**没有** wallowing（泥浴）、grazing（吃草）这类专门标签 |
| （补充）注意 / 警觉相关 | Attending（7/4；67/20）、Sensing（0/0；97/11）、Startled（0/0；5/0）、Standing in alert（0/0；0/0） |

"Head Movement"在 AK 中没有成体系的标签：样本主要来自 Shaking head 和 flehmen response，test 中几乎为空。"Environmental Interaction"同样很稀疏。

### 2.6 视频时长、帧率与泄漏风险

- **时长、帧率、分辨率**：公开元数据中没有这些信息，必须拿到视频后才能测量。我已写好 `scripts/v2/ak_inspect_downloaded.py`，数据放好后可直接运行，统计犀牛和大型食草动物片段的 fps、帧数和时长。
- **泄漏风险**：
  - `video_id` 是随机 8 字母编码，无法从元数据追溯来源视频，因此**无法审计**同一源视频的不同片段是否跨 train/test。
  - 官方没有 val，若从 train 中切出 val，只能按 `video_id` 切分，同样有同源风险。
- **领域差异**：AK 是地面视角、剪辑过的网络视频，与无人机视角差别很大。

---

## 3. 两套数据集分别支持的监督学习任务

| 任务 | WildBox（犀牛子集） | Animal Kingdom AR |
|---|---|---|
| 2D 检测 / 跟踪框（无人机视角） | ✅ 46k 个框（来自 SAM3，经人工修正的轨迹导出） | – |
| 多目标跟踪（同一 segment 内的身份） | ✅ 259 条轨迹 | – |
| 单目 3D 检测：立方体、朝向 `R_cam`/`ry`、相对深度 | ✅（每个 segment 归一化尺度） | – |
| 目标级相对深度监督（可用于检验 V1 的 HDPE 深度假设） | ✅ 物体中心深度，同一 segment 内可比 | – |
| 相机运动估计 / 补偿（外参逐帧） | ✅ | – |
| 运动学状态（静止/慢行/移动、速度、航向变化），由 3D 轨迹派生 | ⚠️ 可派生**弱标签**。这是运动学量，不是行为标签；必须用 ≥1 s 时间窗，并补偿相机运动 | – |
| 姿态关键点 | ❌ 无 | ❌ AR 部分无（AK 另有姿态子任务，本次未审计） |
| 行为分类（进食、行走、休息等） | ❌ 无标签 | ✅ 多标签，140 类；犀牛不足，需借助大型食草动物迁移 |
| 警戒 / 察觉无人机 | ❌ | ❌（只有一般性的 Attending / Sensing，非无人机情境） |
| 时序片段（8/16/32 帧）采样 | ✅ 已实现，基于原生 10 Hz 帧 | 待下载后，按 Charades 格式的 `frame_number` 实现 |

---

## 4. 需要你完成的操作

1. **申请 Animal Kingdom**：打开 https://forms.gle/NipvmReDKaD5zUEw6（官网的"Download dataset and code"入口）填写申请。获批后：
   - 把 Action Recognition 的视频或帧文件和标注 CSV 解压到 `D:\Github\rhinvit\datasets\animal_kingdom\`，保留官方目录结构，并保留 `public_metadata/`；
   - 然后在容器内运行 `python scripts/v2/ak_inspect_downloaded.py` 和 `python scripts/v2/ak_audit.py`，补齐时长、帧率和标注 CSV 统计。
2. **决定 WildBox 的评估协议**：在官方划分之外，是否采用 session 分组的评估（§1.6）。这会影响 V2 结论能否推广到"未见过的犀牛群"。

---

## 附录：文件清单

- 数据：
  - `datasets/wildbox/`：rhin1、rhin2、两个 JSON、metadata、README、`download_manifest.json`；
  - `datasets/animal_kingdom/public_metadata/`。
- 代码：
  - `src/data/wildbox.py`（索引、采样器、上下文裁剪）；
  - `scripts/v2/{download_wildbox, wildbox_audit, wildbox_motion_vis, ak_audit, ak_inspect_downloaded}.py`；
  - `tests/test_wildbox.py`。
- 结果：
  - `outputs/v2/wildbox/`：`audit_summary.json`、`segments_audit.csv`、`tracks_audit.csv`、`videos_audit.csv`、`frame_steps.csv`、`animal_speed_by_window.csv`、`camera_translation.csv`、`motion_storage_summary.json`；
  - `outputs/v2/wildbox_rhino_track_index.json`；
  - `outputs/v2/animal_kingdom/`：`ak_summary.json`、`rhino_clips.csv`、`rhino_action_distribution.csv`、`rhino_label_consistency.csv`、`large_herbivore_clips.csv`、`large_herbivore_action_distribution.csv`、`target_behaviour_label_candidates.csv`、`action_classes_140.csv`。
- 图：`outputs/v2/figures/`
  - `wildbox_videos_overview.jpg`：每个视频首帧及轨迹 ID；
  - `wildbox_track_timelines.png`：各视频的轨迹时间轴；
  - `wildbox_clip_strips_len16.jpg`：16 帧上下文裁剪片段；
  - `wildbox_camera_vs_animal_trajectories.png`：相机与犀牛的世界坐标轨迹；
  - `wildbox_stats.png`：轨迹长度、目标尺寸、多时间窗速度、运动分解。
- 依赖：`requirements.txt` 新增 `openpyxl>=3.1,<4`（读取 xlsx）；容器内已安装 3.1.5。
- 日志：`jobs/logs/100_*.log` – `112_*.log`。
