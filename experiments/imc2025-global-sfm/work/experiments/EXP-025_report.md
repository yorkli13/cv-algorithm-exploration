# EXP-025 报告：`simple-radial` 相机模型泛化与稳定性验证（ETs 复现 + stairs 对照）

> 状态：**已完成，结果待讲解**。
> 日期：2026-12-21（本地时区，UTC+8）｜项目：`E:\code\cv_practice\projects\imc2025`
> 目的：验证 EXP-023 在 ETs 上发现的 `simple-radial` 强正结果能否独立复现，并检验它在 stairs（重复结构、多场景、弱匹配图）上是否同样有效或是否有副作用；为后续是否把 `simple-radial` 作为新基线或可选 `--camera-model` 提供依据。
> 边界：纯 CPU（`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、mapper `num_threads=4`），复用 `work/featureout/{ETs,stairs}` 已有特征/匹配，不跑 GPU 特征/匹配；未提交 Kaggle；未修改 `run_local.py`、`third_party/*`、`learning/notes/`、`learning/PROGRESS.md`、`INITIAL_REVIEW.md`、`EXPERIMENT_SESSION.md`、`work/featureout/`、`data/` 与任何核心代码。只在 `work/experiments/EXP-025_*` 写入产物，并在 `learning/experiments/EXPERIMENT_LOG.md` 追加 EXP-025 一行。

---

## 1. 预注册假设、预测与判据（任何 mapping 运行之前固定）

预注册在**任何 `incremental_mapping` 之前**落盘到 `EXP-025_tmp/pre_registration.json`（主运行 UTC `2026-12-21T15:32:56+00:00`，本地 23:32:56；早先第一次调用 UTC `15:29:20`，见 §8.2）。注册前只做了只读探针：检查 h5/DB 统计、确定性表一致性、以及 pristine DB 副本上的 `compute_graph_clusters_auto`，没有跑过 mapping。判据在运行中未改动。

### 1.1 假设与预测

- **ETs 复现（H_ETs）**：EXP-023 中 `simple-radial` 相对 baseline 是强正结果（score 61.94±1.05 vs 37.42±4.47；mAA 44.87±1.11 vs 23.08±3.33，3 次重复）。若这是稳定的算法效应而非偶然一次运行，新的一次独立 radial mapping（同一 ETs h5/matches/参数）应仍远高于 EXP-023 baseline 均值+1 std（score > 41.89、mAA > 26.41），并落在 EXP-023 radial 同一水平带内。
- **stairs 泛化（H1）**：若 radial 在 ETs 的收益主要来自真实镜头径向畸变补偿（每图独立相机），stairs 同为真实照片、同样每图独立相机，理应也看到重投影/位姿改善或至少不明显变差。
- **stairs 结构主导（H2，更可能的预测）**：stairs 是 51 图、两个 GT 场景（`stairs_split_1` 28 张 + `stairs_split_2` 23 张）的重复结构数据集，匹配图稀疏且跨场景强边多（h5 仅 566 对非零匹配，共 37,642 匹配；自动图聚类在 modularity 0.284 < 0.35 时跳过）。其 COLMAP 主要失败模式是**场景混叠/地图碎片化与低内点数**，而不是径向投影畸变。`simple-radial` 给 51 台独立相机各多加一个自由参数 `k`（4 参数 `[f,cx,cy,k]`，默认 BA 同时优化 `f` 与 `k`），更容易在弱约束/小图上过拟合或发散，因此预期在 stairs 上收益弱、可能中性甚至有害（地图结构/注册覆盖率/相机参数漂移/耗时）。

### 1.2 预注册设计

- **ETs 复现**：
  - 必跑：**1 次**新的 `simple-radial` 独立运行（从 ETs h5 用 `h5_to_db` 重新导入 simple-radial，得 22 相机 model 2、`params=[f,W/2,H/2,0.1]`，在 pristine 副本上跑 1 次 `pycolmap.match_exhaustive` 填 `two_view_geometries`；每次 mapping 再各自复制一份 pristine DB 与独立输出目录；`IncrementalPipelineOptions` 默认 + `run_local.py` 的 3 个覆盖：`min_model_size=3`、`max_num_models=25`、`num_threads=4`，与 EXP-023 radial 完全一致）。
  - 可选对照：若 ETs radial 结束后总耗时 < 150 s，再跑 1 次 `simple-pinhole` 对照（pristine = 现有 ETs `colmap.db` 的副本，与 EXP-023 baseline pristine 一致）。
  - 对照引用：读取 `EXP-023_results.json`（只读）的 baseline simple-pinhole ×3 与 camera simple-radial ×3 最终（rescore 后）指标作为参考，不修改旧文件。
  - 复现判据（均值）：
    1. **超过 baseline 噪声**：score > baseline 均值+1std（41.89）且 mAA > 26.41 且 clusterness ≥ 100 且 唯一注册 ≥ 18.36；
    2. **与 EXP-023 radial 同水平**：|score − 61.94| ≤ baseline score std（4.47）且 |mAA − 44.87| ≤ baseline mAA std（3.33）（并报告 radial 均值±3std 带）；
    3. `reproduced` = 同时满足 1 与 2。
- **stairs 对照**：
  - 核心 **2+2**：`simple-pinhole` baseline ×2 + `simple-radial` ×2，独立 DB 副本与输出目录。
  - `simple-pinhole` pristine = **现有 stairs `colmap.db` 的字节副本**（model 0，历史 RANSAC 的 `two_view_geometries`：458 非零对 / 29,201 内点），与 EXP-023 baseline 的 DB 选择一致。
  - `simple-radial` pristine = 同一 stairs h5 新鲜 `h5_to_db` 建 simple-radial（model 2，51 相机，`params=[1536,640,512,0.1]`）+ 1 次 `pycolmap.match_exhaustive`，与 EXP-023 radial 的 DB 选择一致。
  - 对称性核查（不参与主对照）：另建 fresh simple-pinhole DB + 1 次 RANSAC，比较确定性表（cameras/images/keypoints/nonzero matches）、tvg 与 pristine 自动聚类结果；记录原始 DB 与两种新 DB 的差异。
  - 可选第 3 次重复：若 stairs 核心 2+2 后总耗时 < 160 s 且核心 stairs 单次 mapping 最慢 ≤ 30 s，则追加 pinhole rep3，再在总耗时 < 240 s 时追加 radial rep3；否则保持 2+2。
  - 判据（以 pinhole baseline 的均值±样本 std ddof=1）：
    - **positive**：radial 均值 score > pinhole 均值+1std 且 mAA > pinhole 均值+1std 且 clusterness ≥ pinhole 均值−1std 且 唯一注册 ≥ pinhole 均值−1std；
    - **negative_significant_harm**：上述 4 项任一方向相反（radial 均值 < pinhole 均值−1std）；
    - 否则 **neutral_or_within_noise**；
    - 另报告 **non_inferior**：radial 均值 score ≥ pinhole 均值 且 mAA ≥ pinhole 均值 且 clusterness / 唯一注册不低于 pinhole 均值−1std。
  - 每次记录：score、mAA、clusterness、唯一注册数、按 GT 场景注册覆盖、map 数量/各 map 大小/成对重叠/重复图、混合 GT 场景 map、auto 聚类是否启用及 threshold/scenes/outliers/modularity 或跳过原因、points3D、重投影误差、每相机 `f_ratio`（BA 后焦距 / 初始焦距）与 `k` 极值、GT 场景相机极端值、mapping stderr 中 LM 线性求解失败行数、mapping/总耗时、CPU/RSS。
- **总体建议规则**：
  - ETs 未复现 → 不建议 radial 作为基线；
  - ETs 复现且 stairs positive/non-inferior → 建议作为新基线候选 / `--camera-model` 选项（全局默认仍需更广数据验证）；
  - ETs 复现且 stairs negative 或发散 → 保持 pinhole 默认，radial 仅作数据集特定可选模型；
  - ETs 复现且 stairs neutral → 建议把 `simple-radial` 作为可选 `--camera-model`（ETs 类真实照片默认候选），但暂不替代 pinhole 成为全局默认。

---

## 2. 结论摘要

1. **ETs 复现：通过（强）**。主运行新一次独立 `simple-radial` 得 **score 61.33% / mAA 44.23% / clusterness 100% / 唯一注册 22/22 / 1 map**，相对 EXP-023 radial 均值仅 −0.61 score / −0.64 mAA（远小于同水平带宽 4.47 / 3.33），也远高于 EXP-023 baseline 均值+1std 阈值（41.89 / 26.41）。可选新跑的 ETs `simple-pinhole` 对照为 **40.00% / 25.00% / 100% / 21/22**，与 EXP-023 baseline 非故障运行（40.00 / 25.00）完全一致。补充的第一次调用（同预注册协议，见 §8.2）独立 radial 为 **59.46% / 42.31% / 100% / 22/22**，同样通过全部判据；两次独立 radial 合计 **60.40±1.33 / 43.27±1.36**，两次 pinhole 对照均为 **40.00 / 25.00**。**`simple-radial` 在 ETs 上的强正结果可复现、稳健。**
2. **stairs 对照：无任何收益信号，方向上偏负；主判据为 neutral（未达 positive，也未达显著 harm），合并 6+6 时在注册覆盖率上出现边缘显著 harm**。
   - 主运行（n=3+3）：pinhole score **2.12±2.78**、mAA **1.11±1.47**（三次为 1.10/5.26/0）；radial **score 0.00±0.00、mAA 0.00±0.00**（三次全 0）；clusterness 两者恒 **50.00%**；唯一注册 pinhole **36.33±6.11** vs radial **35.33±10.60**；map 数 pinhole **1.67±0.58** vs radial **2.33±0.58**。主判据：positive 4 项中 2 项不满足；harm 4 项均未触发（因 pinhole 自身方差极大）→ `neutral_or_within_noise`；但 **non-inferior 规则不满足**（score、mAA 均值都低于 pinhole）。
   - 补充第一次调用（n=3+3）：pinhole score 1.78±2.21 / mAA 0.93±1.16 / 唯一注册 37.67±5.51 / maps 1.67±0.58；radial score 0 / mAA 0 / 唯一注册 **28.00±9.54** / maps 2.67±0.58。合并 6+6：pinhole score **1.95±2.25**、mAA **1.02±1.19**、唯一注册 **37.00±5.25**、maps 1.67±0.52；radial score **0±0**、mAA **0±0**、唯一注册 **31.67±9.87**、maps 2.50±0.55。合并下 radial 唯一注册均值 31.67 略低于 pinhole 均值−1std（31.75，差 0.08），按规则触及边缘 `harm`；但主结论不应依赖这 0.08：更可靠的表述是 **6/6 次 radial score/mAA 全为 0，而 pinhole 4/6 次为非零（最高 5.26%）；radial 注册覆盖均值更低、地图更碎、混合场景地图更多**。
3. **stairs 失败机制不是单一“相机发散”**：
   - 两种模型在 stairs 上 **所有 map 都混合了两个 GT 场景**，且图聚类 auto 在所有 pristine/运行 DB 上都因 `best modularity=0.284 < 0.35` 跳过（保留 COLMAP maps），因此 clusterness 被压在 **50%**，mAA 因跨场景混叠几何不一致而接近 0。
   - radial rep2 是干净反例：相机参数完全正常（`f_ratio 0.301–1.130`、`k −0.625..0.607`、0 个极端相机、重投影 0.946/1.033 px），注册 45/51（split2 23/23 全覆盖），但 2 个 map（23 与 26 张）均混合两场景且重叠 4 张，最终仍 score 0 / mAA 0。**即使 radial 数值稳定，也无法解决 stairs 的场景混叠。**
   - 在 2–4 张图的小/碎片 map 上，每图独立相机内参高度病态：radial 的 `k` 被推到 `−9548.5`、`−8898.8`、`−2,301,815`（对应 `f_ratio` 110–1438），重投影却仍显示约 1.2 px；pinhole 同样会出现 `f_ratio` 78.5–206,091× 的发散（无 `k`）。radial 并未修复这种病态，且额外引入 `k` 的无界漂移；同时 radial rep1/rep3 的地图更碎（2–3 maps）并出现 2 图 map。
4. **建议**：按预注册规则（ETs 复现 + stairs neutral 且 non-inferior 不满足）→ **把 `simple-radial` 作为可选 `--camera-model`（ETs 类真实照片的强候选/ETs 默认候选），暂不把 pinhole 的全局默认替换为 radial**。stairs 类重复结构/多场景数据应保留 `simple-pinhole` 默认，并把“场景分离/共享内参/固定内参”作为优先问题，而不是换径向模型。
5. **评分口径**：本次复用 EXP-023 的精确评估封装（`metric.score()` 原始返回 + `metric.py` 底层函数精确重算 mAA/clusterness + verbose 文本交叉校验），**全部 8 次主运行一致**（score 精确差 <1e-6，mAA/clusterness 显示到 0.01% 一致），未再发生 EXP-023 首次的返回值误读 bug。
6. **耗时/资源**：主运行 8 次 mapping 总计 **95.1 s**（mapping 合计 90.0 s），含第一次调用（7 次 mapping，~110 s，后处理崩溃）总计算约 **205 s ≈ 3.4 min**，符合 3–5 min 目标；全程纯 CPU 4 线程、无 GPU、无 Kaggle 提交；大临时文件已清理；源特征/DB/数据/代码/学习文档未改动（完整性检查全部 True）。

---

## 3. 输入配置、来源与 DB 准备

### 3.1 特征/匹配输入与配置来源

| 数据集 | 图像/场景 | 特征/匹配 h5 统计 | 配置来源与证据 |
|---|---:|---|---|
| **ETs** | 22 图：`ET` 9 + `another_ET` 10 + `outliers` 3；长边 640 | keypoints 22 keys、89,943 点（3,927–4,096/图，float32 (N,2)）；descriptors 89,943×128 float32；matches 157 个存储 pair、68,914 匹配（min 15 / median 53 / max 2,681，int64） | ALIKED `max_num_keypoints=4096, resize=1024, detection_threshold=0.01` + LightGlue ALIKED exhaustive、`min_matches=15`；与 EXP-015 Case 4 / EXP-023 哈希逐位一致（`keypoints.h5 a5b3f9ac…`、`descriptors.h5 00fb6835…`、`matches.h5 022876f4…`、`colmap.db e3caf73c…`） |
| **stairs** | 51 图：`stairs_split_1` 28 + `stairs_split_2` 23；1280×1024 | keypoints 51 keys、**104,448 = 51×2048**（每图恰好 2,048 点，float32 (N,2)）；descriptors 104,448×128 float32；matches 566 个存储 pair（穷举 51×50/2=1,275 对中 566 对非零，49 个 top-level keys）、37,642 匹配（min 15 / median 31 / max 767，int64） | 与运行记录/EXP-004b、EXP-006 一致：**2048 features、resize 1024、min_matches=15**、LightGlue ALIKED exhaustive；`keypoints.h5 920d736d…`、`descriptors.h5 2f6ebfb3…`、`matches.h5 42cb1380…`、`colmap.db b14828b2…` |

- 评估标签从 `data/train_labels.csv`、`data/train_thresholds.csv` 过滤到临时目录 `EXP-025_tmp/eval/`，与既有 `data/train_labels_{ETs,stairs}.csv`、`data/train_thresholds_{ETs,stairs}.csv` **字节完全相同**（未写 `data/`）。
- 源 `work/featureout/stairs/` 目录中原本还存在 `colmap.db-shm`（32,768 B）与 `colmap.db-wal`（0 B）；全程只读、未修改，完整性检查（size/mtime/sha256）全部一致；本次只把 `colmap.db` 主文件复制到临时目录再使用。

### 3.2 现有 DB 与临时 pristine DB

| 项目 | ETs | stairs |
|---|---|---|
| 现有 `colmap.db` | 22 相机 model 0（simple-pinhole），22 图，89,943 kp，231 matches 行（157 非零，68,914 匹配），**tvg 144 非零对 / 68,048 内点** | 51 相机 model 0（simple-pinhole），`params=[1536.0, 640.0, 512.0]`（`f=1.2×1280`，主点 `(W/2,H/2)`，无 EXIF 焦距），51 图，104,448 kp，1,275 matches 行（566 非零，37,642 匹配），**tvg 458 非零对 / 29,201 内点**（中位 29，max 677） |
| fresh `simple-pinhole` 重建（确定性表一致性） | 耗时 0.179 s；cameras/images/keypoints/nonzero matches 与现有 DB **全等**；现有 DB 多 74 行零匹配行 | 耗时 1.149 s；cameras/images/keypoints/nonzero matches 与现有 DB **全等**；现有 DB 多 709 行零匹配行（COLMAP matcher 写空行） |
| fresh `simple-pinhole` + 1 次 RANSAC（对称性核查，不用于主对照） | 耗时 0.094 s → tvg 141 非零对 / 68,006 内点 | 耗时 0.174 s → tvg 457 非零对 / 29,115 内点 |
| fresh `simple-radial` 重建（主对照 radial pristine） | 耗时 0.174 s；22 相机 model 2 `[768,180,320,0.1]` 等；images/keypoints/nonzero matches 与 pinhole **全等**，仅相机表不同；+1 次 RANSAC（0.092 s）→ **tvg 141 非零对 / 68,016 内点** | 耗时 1.160 s；51 相机 model 2 `[1536,640,512,0.1]`；images/keypoints/nonzero matches 与 pinhole **全等**；+1 次 RANSAC（0.177 s）→ **tvg 455 非零对 / 29,107 内点** |
| 每次运行隔离 | 8/8 次运行后 run DB 文件 SHA-256 均改变（`incremental_mapping` 会改写副本文件），但逻辑计数（tvg 行/非零对/内点、matches、相机模型）不变；源 DB 未触碰；每次独立副本/输出目录 | 同左 |
| pristine DB 自动图聚类检查 | original / fresh pinhole / fresh radial：均 `threshold=74`（fresh pinhole 75）、`scenes=2, outliers=3, modularity=0.474` | 三者均 `best modularity=0.284`（fresh pinhole 0.283）< 0.35 → **skipping COLMAP maps**（无 threshold/scenes/outliers） |

- 说明：stairs 的 h5 穷举对 1,275，但只有 566 对匹配数 ≥ 15 被写入；全 566 对都存入了 DB（`matches` 非零 566 行，现有 DB 的 1,275 行是 COLMAP 写入的 709 行零匹配）。RANSAC 后 tvg 非零对约 455–458，总内点约 2.9 万，说明匹配图十分稀疏（对比 ETs 157/157 非零、68k 匹配）。

---

## 4. 指标口径与评分实现校验

- 使用 `third_party/metric.py` full 模式：`inl_cf=0, strict_cf=-1, skip_top_thresholds=2, to_dec=3`，harmonic `score = 2·mAA·clusterness/(mAA+clusterness)`。
- **`metric.score()` 返回 `((score_full, score_mask_a, score_mask_b), (scene_scores, ...))`**，不含 mAA/clusterness；mAA/clusterness 只在 verbose 文本里打印。本次脚本沿用 EXP-023 的精确方法：`metric.score()` 拿原始 score 与 verbose 文本，同时复用 `metric.py` 底层函数（`read_csv`、`register_by_Horn`、`mAA_on_cameras`、`get_mAA_score`、`get_clusterness_score`、`fuse_score`）对同一 submission 精确重算，逐次校验四者一致后写入结果（8/8 主运行 `consistent=True`）。
- **mAA**：每个 GT 场景与提交场景最佳配对（同场景相机数优先、mAA 次之），对共同注册相机中心 `c=-Rᵀt` 用 Horn 相似变换对齐（吸收全局旋转/平移/尺度），对每场景 6 个阈值中后 4 个计门槛：
  - ETs（`[0.002,0.005,0.008,0.01,0.02,0.04]` → 用 `[0.008,0.01,0.02,0.04]`，单位 m）：全局分母 `4×[(9−3)+(10−3)] = 52` → **1 次门槛命中 = 1.923% mAA**；场景步长 ET=1/24=4.167%，another_ET=1/28=3.571%。
  - stairs（`[0.01,0.02,0.05,0.1,0.25,0.5]` → 用 `[0.05,0.1,0.25,0.5]`）：全局分母 `4×[(28−3)+(23−3)] = 180` → **1 次门槛命中 = 0.556% mAA**；场景步长 split_1=1/100=1.0%，split_2=1/80=1.25%。**score 只有 0.5–5% 量级，离散且对单张图是否跨阈值极敏感**。
- **clusterness**：对每个 GT 场景选最佳用户场景（同场景匹配相机数优先、mAA 次之），得分 = Σ 匹配到同场景的 gt/user 相机数 ÷ Σ 该用户场景大小；是**纯度/precision**，漏注册进 outliers 不扣纯度。若两 GT 场景都选到同一个包含两场景的混合 map（且匹配数之和 ≈ 该 map 大小），clusterness 恰为 **50%**（本 stairs 全部运行即如此）。
- **clusterness 100% 在 ETs 的正确含义**：聚类阈值 74 在全部运行给出 `scenes=2, outliers=3`；baseline 少注册 1 张 outlier 不影响纯度；分数差异完全由位姿精度（mAA）与场景图注册覆盖驱动。
- 评估只用临时目录中的 CSV；源 `data/` 未改。

---

## 5. ETs 复现结果

### 5.1 EXP-023 参考（只读引用）与本次新运行

| 来源 | 运行 | score (%) | mAA (%) | clusterness (%) | 唯一注册 | maps [大小] | 缺失 | points3D | 平均重投影 px | f_ratio 范围 | k 范围 | mapping s |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---|---|---:|
| EXP-023 baseline `simple-pinhole`（引用） | rep1 | 40.00 | 25.00 | 100.00 | 22/22 | 1 [22] | 无 | 7,551 | 0.8096 | 0.4655–1.7901 | — | 9.48 |
| 同上 | rep2 | 32.26 | 19.23 | 100.00 | 18/22 | 1 [18] | 3 ET + `outliers_out_et003` | 3,145 | 0.8898 | 0.2228–143,706.9（发散） | — | 17.03 |
| 同上 | rep3 | 40.00 | 25.00 | 100.00 | 22/22 | 1 [22] | 无 | 7,452 | 0.8144 | 0.6960–1.6421 | — | 13.87 |
| **EXP-023 baseline 均值±std** | ×3 | **37.42 ± 4.47** | **23.08 ± 3.33** | 100.00 | 20.67 ± 2.31 | 1 [18–22] | — | 6,049 ± 2,516 | 0.8379 ± 0.0450 | — | — | 13.46 ± 3.79 |
| EXP-023 `simple-radial`（引用） | rep1 | 61.33 | 44.23 | 100.00 | 21/22 | 1 [21] | `outliers_out_et003` | 7,594 | 0.7408 | 0.2124–0.8733 | −0.3647..0.2273 | 20.56 |
| 同上 | rep2 | 63.16 | 46.15 | 100.00 | 21/22 | 1 [21] | `outliers_out_et003` | 7,563 | 0.7578 | 0.2945–0.8854 | −0.1331..0.3198 | 19.74 |
| 同上 | rep3 | 61.33 | 44.23 | 100.00 | 22/22 | 1 [22] | 无 | 7,582 | 0.7608 | 0.2980–1.3411 | −0.1325..0.2440 | 17.46 |
| **EXP-023 radial 均值±std** | ×3 | **61.94 ± 1.05** | **44.87 ± 1.11** | 100.00 | 21.33 ± 0.58 | 1 [21–22] | — | 7,580 ± 16 | 0.7532 ± 0.0108 | — | — | 19.25 ± 1.61 |
| **本次主运行** `ETs_radial_fresh_rep1` | 1 | **61.33** | **44.23** | **100.00** | **22/22** | 1 [22] | 无 | 7,579 | 0.7589 | 0.6386–0.9924 | −0.1900..**2.5788**※ | 14.60 |
| 本次可选对照 `ETs_pinhole_orig_rep1` | 1 | **40.00** | **25.00** | **100.00** | 21/22 | 1 [21] | `outliers_out_et002` | 7,532 | 0.8083 | 0.6966–1.3356 | — | 15.12 |
| 补充：第一次调用 radial（§8.2） | 1 | 59.46 | 42.31 | 100.00 | 22/22 | 1 [22] | 无 | 7,550 | 0.7358 | 0.1766–1.3500 | −0.1357..0.7841 | 31.00 |
| 补充：第一次调用 pinhole 对照（§8.2） | 1 | 40.00 | 25.00 | 100.00 | 21/22 | 1 [21] | `outliers_out_et002` | 7,553 | 0.8102 | 0.6971–1.3296 | — | 8.62 |

※ 主运行 radial 的 `k=2.579`、`f_ratio=0.992` 全部来自 **camera 22 = `outliers_out_et003.png`（outlier 图，不属于任何 GT 场景）**；GT 场景相机 `f_ratio 0.639–0.992`，`k` 均在 ±1 内，**GT 场景极端相机 0 个**。第一次调用 radial 的 GT 场景极端相机为 `et_et004.png`（`f_ratio=0.1766, k=0.784`），但仍得 59.46/42.31，属于弱约束相机内参漂移的轻微扩展，不影响结论。

### 5.2 判据核对（主运行，mean 即该次值）

| 检查 | 阈值 | 主运行 radial（61.33 / 44.23） | 结果 |
|---|---:|---:|---|
| score > EXP-023 baseline 均值+1std | > 41.889 | 61.333 | ✅ +19.44 |
| mAA > EXP-023 baseline 均值+1std | > 26.408 | 44.231 | ✅ +17.82 |
| clusterness ≥ baseline 均值−1std | ≥ 100.00 | 100.00 | ✅ |
| 唯一注册 ≥ baseline 均值−1std | ≥ 18.357 | 22 | ✅ |
| \|score − 61.942\| ≤ 4.470（同水平带） | ≤ 4.470 | 0.608 | ✅ |
| \|mAA − 44.872\| ≤ 3.331（同水平带） | ≤ 3.331 | 0.641 | ✅ |
| 是否落在 EXP-023 radial 均值±3std | score [58.78,65.10]；mAA [41.54,48.20] | 61.33 / 44.23 | ✅ |
| **`reproduced`（超过噪声且同水平）** | 全部满足 | — | **✅ 通过** |

- 分场景（主运行）：ET 场景 mAA **29.17%**（命中 [3,4,5,7]，场景步长 4.167%）；another_ET **57.14%**（命中 [6,6,7,9]，步长 3.571%）；全局 23/52=44.23%。与 EXP-023 radial（ET 均值 29.17%、another_ET 58.33%）几乎重合，两个场景都远高于 EXP-023 baseline 非故障值（12.50% / 35.71%）。
- 图聚类：`threshold=74, scenes=2, outliers=3, modularity=0.474`，提交场景 `outliers 3, cluster1 9, cluster0 10`。
- 可选 pinhole 对照 40.00/25.00/100、21/22（缺 1 张 outlier）、1 map、15.12 s；分场景 ET 12.50%（[3,3,4,5]）、another_ET 35.71%（[4,5,6,7]）——与 EXP-023 baseline 正常模式一致，未见内参发散故障（但控制台有 116 条 LM 线性求解失败告警，仍得 40.00，说明 LM 告警≠必然失败）。
- 两次独立 radial（主 + 补充第一次调用）：score 61.33 / 59.46（**60.40±1.33**），mAA 44.23 / 42.31（**43.27±1.36**），均 22/22、100%、1 map、无 GT 场景极端相机或仅 1 台轻漂移。**复现性结论不依赖单次运行。**

---

## 6. stairs 对照结果

### 6.1 每次运行：指标、注册与地图结构

> 所有 6 次主运行的图聚类 auto 均为 `best modularity=0.284 < 0.35; keeping COLMAP maps`（**未启用图聚类，无 threshold/scenes/outliers**；pristine DB 上 fresh pinhole 为 0.283，同样跳过）。因此提交场景 = COLMAP map（最后一个 map 覆盖重叠图；`run_local` 默认 `map_selection=overwrite`）。`混合 map` 指同时含 `stairs_split_1` 与 `stairs_split_2` 图像的 map。

| 组别 | 尝试 | score (%) | mAA (%) | clusterness (%) | 唯一注册 | reg_counter | 按 GT 场景注册 (s1/28, s2/23) | maps [各 map 大小] | 混合 map 数 | 最大 map 重叠（重复图数） |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---|
| **pinhole（主）** | rep1 | 1.0989 | 0.5556 | 50.00 | 31/51 | 31 | 15 / 16 | 2 [4, 27] | 2/2 | 0 (0) |
| | rep2 | **5.2632** | **2.7778** | 50.00 | 43/51 | 43 | 21 / 22 | 1 [43] | 1/1 | 0 (0) |
| | rep3 | 0.0000 | 0.0000 | 50.00 | 35/51 | 36 | 16 / 19 | 2 [13, 23] | 2/2 | 1 (1) |
| **radial（主）** | rep1 | 0.0000 | 0.0000 | 50.00 | 24/51 | 24 | 11 / 13 | 2 [2, 22] | 2/2 | 0 (0) |
| | rep2 | 0.0000 | 0.0000 | 50.00 | 45/51 | 49 | 22 / 23 | 2 [23, 26] | 2/2 | **4** (4) |
| | rep3 | 0.0000 | 0.0000 | 50.00 | 37/51 | 41 | 16 / 21 | 3 [2, 23, 16] | 3/3 | 2 (4 张各 2 次) |
| **主运行 均值±std** | pinhole ×3 | **2.1207 ± 2.7764** | **1.1111 ± 1.4699** | 50.00 ± 0.00 | **36.33 ± 6.11** | 36.67 ± 6.03 | 17.33 / 19.00 | 1.67 ± 0.58 | 1.67 ± 0.58 | 0.33 |
| | radial ×3 | **0.0000 ± 0.0000** | **0.0000 ± 0.0000** | 50.00 ± 0.00 | **35.33 ± 10.60** | 38.00 ± 12.77 | 16.33 / 19.00 | 2.33 ± 0.58 | 2.33 ± 0.58 | 2.00 |
| **补充：merge 6+6**（主 + 第一次调用） | pinhole ×6 | **1.9527 ± 2.2515** | **1.0185 ± 1.1872** | 50.00 ± 0.00 | **37.00 ± 5.25** | 38.00 ± 5.22 | — | 1.67 ± 0.52 | 1.67 ± 0.52 | — |
| | radial ×6 | **0.0000 ± 0.0000** | **0.0000 ± 0.0000** | 50.00 ± 0.00 | **31.67 ± 9.87** | 35.83 ± 9.35 | — | 2.50 ± 0.55 | 2.50 ± 0.55 | — |
| 补充：第一次调用 ×3（§8.2） | pinhole ×3 | 1.7847 ± 2.2090 | 0.9259 ± 1.1565 | 50.00 | 37.67 ± 5.51 | — | — | 1.67 ± 0.58 | 1.67 ± 0.58 | — |
| | radial ×3 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 50.00 | 28.00 ± 9.54 | — | — | 2.67 ± 0.58 | 2.67 ± 0.58 | — |

主运行各次分场景命中（thresholds `[0.05,0.1,0.25,0.5]`）：
- pinhole rep1：split_1 选 cluster1(27)，命中 [1,3,3,4] → 1.0%；split_2 选 cluster1(27)，命中 [1,2,3,3] → 0%；全局 1/180=0.5556%。
- pinhole rep2：两场景均选唯一 cluster0(43)；split_1 命中 [3,3,3,4] → 1.0%；split_2 命中 [3,4,4,5] → 5.0%；全局 5/180=2.7778%。
- pinhole rep3：两场景均选 cluster1(23)；split_1 [1,1,3,3]、split_2 [2,3,3,3] → 均 ≤3 次命中，按 `to_dec=3` 计 0。
- radial rep1/rep2/rep3：两场景均选同一个混合 cluster（22 / 26 / 21 张），各场景每个阈值命中数都 ≤3（radial rep1 split_2 第一阈值 0 次），全部计 0 → mAA=0、score=0。

### 6.2 每次运行：质量、相机参数、发散/异常、耗时与资源

> `f_ratio` = BA 后焦距 / 初始焦距（1536 px）；`k` 仅 radial 有；`极端 GT 相机` = 位于 `stairs_split_1/2` 的已注册相机中 `f_ratio > 1.5 或 < 0.3 或 |k| > 1` 的个数；`LM fail` = 该次 mapping 重定向 stderr 中 `Linear solver failure` 行数（近似诊断）。

| 组别 | 尝试 | points3D（各 map） | 平均重投影 px（各 map） | f_ratio 范围 [min, max] | k 范围 [min, max] | 极端 GT 相机 | LM fail 行 | mapping s | CPU sys avg/max (%) | 进程 CPU 峰值 (%) | RSS max (MB) |
|---|---|---|---:|---|---|---:|---:|---:|---|---:|---:|
| **pinhole** | rep1 | 215, 1,737 | 1.1523, 1.0574 | 0.181 – 78.49 | — | 7 | 34 | 5.90 | 9.2 / 14.7 | 107.5 | 568.7 |
| | rep2 | 3,256 | 1.0343 | 0.269 – 1.419 | — | 1 | 286 | 12.40 | 9.6 / 20.8 | 107.5 | 577.6 |
| | rep3 | 916, 1,274 | 1.0629, 1.0504 | 0.146 – 32.02 | — | 9 | 164 | 8.67 | 13.9 / 28.0 | 107.5 | 580.9 |
| **radial** | rep1 | 142, 1,356 | 1.2176, 1.0444 | 0.184 – 114.12 | **−9,548.5** .. 0.402 | 4 | 42 | 6.94 | 15.0 / 38.1 | 107.5 | 577.8 |
| | rep2 | 2,285, 1,432 | 0.9463, 1.0328 | 0.301 – 1.130 | −0.625 .. 0.607 | **0** | 362 | 13.08 | 14.6 / 32.5 | 107.8 | 580.5 |
| | rep3 | 142, 1,311, 1,383 | 1.2171, 1.0521, 1.0334 | 0.125 – **1,438.33** | **−2,301,815** .. 0.276 | 9 | 71 | 13.30 | 16.2 / 33.8 | 107.5 | 580.9 |

- **相机参数发散/异常的具体位置**（主运行）：
  - radial rep1 map0（2 图混合，1+1）：`stairs_split_2_1710453740954.png` `f_ratio=114.12`、`k=−9548.5`；`stairs_split_1_1710453930259.png` `k=−2.24`；map1（22 图混合）较温和（`f_ratio 0.184–1.239`，`k −0.661..0.402`）。
  - radial rep3 map0（2 图混合）：同一张 `stairs_split_2_…3740954.png` `f_ratio=110.14`、`k=−8898.8`；map2（16 图混合）：`stairs_split_1_…390259.png` `f_ratio=1438.33`、`k=−2,301,815`（重投影仍仅 1.033 px）；map1（23 图混合）正常（`f_ratio 0.239–1.296`，`k −0.525..0.276`）。
  - radial rep2：**0 个极端相机**（两个 map 均 `f_ratio 0.30–1.13`、`k −0.625..0.607`），重投影 0.946/1.033 px。
  - pinhole 同样会发散：rep1 map0（4 图混合）`f_ratio 7.97–78.49`（焦距最高 120,565 px）；rep3 map0（13 图混合）`f_ratio 0.146–32.02`（最高 49,177 px）；补充第一次调用 pinhole rep1 map0（18 图）甚至出现 `f_ratio 206,091`（焦距 3.17e8 px）且 LM fail 24，但另一次 501 条 LM fail 仍得 1.10%。说明“每图独立相机内参 + 小/碎片 map + 弱匹配图”本身就是病态的，radial 只在其上再增加一个易漂移的 `k`。
- 补充第一次调用（§8.2）相机异常：radial rep1 `f_ratio 0.0091–4.491`、`k −1.203..5.620`；rep2 map0 `f_ratio 34.33`、`k=−835.0`；rep3 map0 `k=−850.7`、map2 `f_ratio 9.01`、`k=−41.6`；pinhole rep1 map0 最高 `f_ratio=206,091`，rep2 map0 3 图 `f_ratio 10.7–90.5`，rep3 map0 最高 `f_ratio=32.02`。两次调用方向一致：**radial 在 stairs 上更碎、覆盖率不升、无正分，且 k 漂移极端**。

### 6.3 预注册判据核对（stairs）

| 判据项 | 阈值（主运行 n=3） | pinhole 均值 | radial 均值 | 结果 |
|---|---:|---:|---:|---|
| positive: radial score > pinhole 均值+1std | > 4.8971 | 2.1207 | 0.0000 | ❌ |
| positive: radial mAA > pinhole 均值+1std | > 2.5810 | 1.1111 | 0.0000 | ❌ |
| positive: radial clusterness ≥ pinhole 均值−1std | ≥ 50.00 | 50.00 | 50.00 | ✅ |
| positive: radial 唯一注册 ≥ pinhole 均值−1std | ≥ 30.223 | 36.33 | 35.33 | ✅ |
| harm: radial score < pinhole 均值−1std | < −0.6557 | — | 0.0000 | 未触发 |
| harm: radial mAA < pinhole 均值−1std | < −0.3588 | — | 0.0000 | 未触发 |
| harm: radial clusterness < pinhole 均值−1std | < 50.00 | — | 50.00 | 未触发 |
| harm: radial 唯一注册 < pinhole 均值−1std | < 30.223 | — | 35.33 | 未触发 |
| **主分类** | — | — | — | **neutral_or_within_noise**（`positive=False`） |
| **non_inferior**（score≥pinhole 且 mAA≥pinhole 且 cluster/注册不低） | — | — | 0 < 2.12；0 < 1.11 | **❌ 不满足** |
| 均值差（radial − pinhole） | — | — | — | score **−2.12**、mAA **−1.11**、cluster **0.00**、唯一注册 **−1.00** |
| **补充 6+6 合并**：radial 唯一注册 < pinhole 均值−1std？ | < 31.746 | 37.00 | 31.67 | **触及（−0.08，边缘）**；score/mAA 未触发（pinhole std 很大） |

**对判据结果的审慎解读**：
- 形式上的 `neutral_or_within_noise` 只说明“在 n=3、pinhole 自身 score std 高达 2.78 的情况下，radial 的 0 分没有跌破 pinhole 均值−1std（负阈值）”，**绝不表示 radial 不差**：radial 三次全部 0 分，pinhole 两次非零（1.10%、5.26%），且 radial 的 score/mAA/唯一注册均值都低于 pinhole；`non_inferior_rule_met=False`。
- 合并 6+6（补充）时，radial 0/6 非零、pinhole 4/6 非零；radial 唯一注册均值 31.67，低于 pinhole 均值−1std 31.75 仅 0.08（边缘），地图数 2.50 vs 1.67、混合 map 数 2.50 vs 1.67、最大重叠均值更高（含一次 12 图重叠）。**方向性结论一致：stairs 上 radial 无收益，注册覆盖与地图完整性偏负。**
- 两类失败要分开：stairs 的核心瓶颈是**场景混叠**（所有 map 都混合两场景、auto 聚类跳过、clusterness 被锁 50%），pinhole 与 radial 都未解决；`simple-radial` 的额外自由度还在碎片小图上产生 `k` 无界漂移，且在干净运行的 rep2 上也没有带来任何 mAA/score 收益。因此**没有证据支持把 radial 推广到 stairs 类数据**。

### 6.4 地图结构与混合场景情况（stairs）

- 主运行每个 map 均为混合场景（`mixed_maps == map_count`）：pinhole rep1 [4(1+3), 27(14+13)]、rep2 [43(21+22)]、rep3 [13(6+7), 23(11+12)]；radial rep1 [2(1+1), 22(10+12)]、rep2 [23(11+12), 26(14+12)]、rep3 [2(1+1), 23(10+13), 16(7+9)]。**两场景在所有 map 内都混合**，说明 COLMAP 通过重复纹理/楼梯结构把两段楼梯拼进同一模型，而 auto 图聚类因 modularity 0.284<0.35 不敢切分（EXP-007/009 已诊断 stairs 的跨场景强边问题）。
- 重叠：radial rep2 两个 map 重叠 4 张（2 张 split_1 + 2 张 split_2），`reg_counter=49` 但唯一注册 45；radial rep3 重叠 2 张（reg_counter 41 vs 唯一 37）；pinhole rep3 重叠 1 张（36 vs 35）。全部运行 `db_modified_by_mapping=True`（副本文件哈希改变，逻辑 tvg/相机模型不变，与 EXP-023 一致）。
- 每次运行的 `map_selection=overwrite` 语义与 `run_local.py` 一致：后遍历到的 map 覆盖同图位姿；出现重叠时非最大 map 的图可能被覆盖但仍计入 `reg_counter`（故同时报告唯一注册与 reg_counter）。

---

## 7. 算法原理与解读

### 7.1 `simple-pinhole` vs `simple-radial` 与 BA

- **SIMPLE_PINHOLE（model 0）**：`[f, cx, cy]`，无镜头畸变；`run_local` 用 `single_camera=False` 给每张图建独立相机，初始 `f=1.2×max(W,H)`（ETs 360×640→768，stairs 1280×1024→1536），主点固定 `(W/2,H/2)`。默认 `ba_refine_focal_length=True` 优化每台相机 `f`；`ba_refine_extra_params=True` 对 pinhole 无额外参数。
- **SIMPLE_RADIAL（model 2）**：`[f, cx, cy, k]`，在针孔投影上增加单个径向畸变系数 `k`（`h5_to_db` 初始化 0.1）；默认 BA 同时优化 `f` 与 `k`（`max_extra_param=1.0` 只限制边界/过滤，不阻止弱约束下漂移）。每台相机多 1 个自由参数：ETs 22 台→44 个内参自由度，stairs 51 台→102 个。
- **BA 机制**：`IncrementalPipelineOptions` 默认 `ba_local_max_num_iterations=25`、`ba_global_max_num_iterations=50`，local BA 在每张新图注册后围绕 6 图窗口优化，global BA 在增长>1.1× 或频率阈值后优化全部相机/3D 点；`run_local` 仅覆盖 `min_model_size=3, max_num_models=25, num_threads=4`。BA 同时优化位姿、3D 点、每图独立 `f`（及 radial 的 `k`）。mAA 只比较**相机中心形状**（Horn 相似变换吸收全局旋转/平移/尺度），因此全局尺度误差不算错，但**非相似形变、融合错误场景、增量漂移或错误内参会直接折算成相机中心误差**；而错误的内参（焦距、畸变）在投影残差上可能被 BA 以低重投影误差“自洽”地吸收，却不代表几何正确（stairs radial rep3 的 `k=−2.3e6` 在 16 图 map 内仍只有 1.03 px 重投影）。
- **为什么 ETs 上 radial 强**：ETs 匹配图完整（157 对 / 68,914 匹配，每图 ~4,096 关键点，图聚类 mod 0.474 清晰分成 2 场景），radial 的额外 `k` 与实际镜头径向畸变/真实投影几何更匹配，重投影从 pinhole 的 0.81 px 降到 0.74–0.76 px，BA 后每相机 `f` 更集中（`f_ratio 0.64–0.99`），且避免/减弱了 pinhole 在弱约束相机上的焦距漂移，两场景 mAA 同步提升（29%/57% vs 12.5%/35.7%）。本实验只能确认“radial 模型在此设置下强且可复现”，无法严格拆分“真实畸变补偿”与“额外自由度/优化路径改变”的贡献（无共享内参、单相机、固定内参对照）。
- **为什么 stairs 上 radial 无效反而添乱**：核心矛盾是**场景混叠**与**弱匹配图导致的碎片/小 map**，不是镜头畸变。radial 不改变图结构/tvg，也不改变 auto 聚类的输入（聚类是在 tvg 上做），因此无法解决 50% clusterness 上限；它仅改变每台独立相机的内参自由度。在 2–4 图的小 map 中，单图相机的 `f` 与 `k` 几乎不可辨识，`k` 可以漂到 −10³–−10⁶ 而重投影仍低；这些碎片 map 又进一步降低有效注册覆盖、增加混合/重叠。即使在参数正常的 rep2（45/51 注册、两 map 23/26 张），混合场景使 Horn 对齐误差落在严格阈值（0.05–0.5）之外，mAA=0 → score=0。这也解释了为什么 stairs 的主指标是“结构型”的，而不是“模型型”的。

---

## 8. 异常、审计与局限

### 8.1 评分与运行异常

- **评分封装**：本次直接沿用 EXP-023 修正后的精确评估（`metric.score()` 原始返回 + 底层函数精确重算 + verbose 校验），8/8 次主运行一致，无标签 bug。
- **LM 求解失败告警**（`Linear solver failure ... dense Cholesky factorization`，由每次 mapping 的 stderr 重定向统计）：ETs 主运行 radial 0 条、pinhole 对照 116 条；stairs pinhole 34/286/164 条、radial 42/362/71 条。LM 告警与低分/发散相关但非一一对应（ETs pinhole 116 条仍 40.00；stairs radial rep1 42 条即 0 分；radial rep3 71 条即 0 分）。告警为 C++ 日志近似计数，仅作诊断。
- **DB 被 `incremental_mapping` 改写**：8/8 次运行副本文件 SHA-256 改变（逻辑计数不变，源 DB 未动），独立副本策略必要。
- **Camera `k` / `f` 漂移**：见 §5.1 注与 §6.2；outliers 图的独立相机（ETs cam21/22 等）可无约束漂移，GT 场景弱约束相机也会在 stairs 小 map 上发散。

### 8.2 第一次调用失败与重跑说明（透明审计）

- 第一次调用（本地 23:29:20 开始，UTC `15:29:20`；预注册已先行落盘）完整完成了 7 次 mapping（ETs radial、ETs pinhole 对照、stairs pinhole ×3、stairs radial ×3，~110 s），所有指标已算出并写入 `EXP-025_tmp/partial_results.json`；但在后处理聚合阶段因脚本小 bug（`KeyError: 'values'`，`aggregates.summary['mean_reproj_px_weighted']` 未附 `values` 字段）崩溃，未写出最终结果文件，也未记录运行前源文件快照。
- 修复该 bug 后，**从头完整重跑**（每次仍独立 DB 副本与输出，共 8 次 mapping，95.1 s），得到本报告与 `EXP-025_results.json` 的**主结果**。修复脚本后又发现最终摘要日志打印处对 `summary['mapping_s']['values']` 的同类键缺失（此时结果 JSON、清理、完整性检查均已成功写出），遂修复并新增 `--rebuild-log` 从结果 JSON 重建 `EXP-025_analysis.log`；另用小型后处理脚本把 `n_extreme_gt_scene_cameras` 修正为**排除 GT `outliers` 场景**（此前实现把 `outliers` 也算入，影响 ETs 主运行 1 个 outlier 相机 cam22 `k=2.579`，不影响任何判据/均值）、补齐聚合 `values` 字段，并写入 `supplementary_attempt1`。
- 第一次调用的 7 次运行已另存 `EXP-025_tmp/attempt1_partial_results.json`，作为**补充稳健性检查**列于本报告（不参与主判据）：ETs radial 59.46/42.31/100（22/22，1 map），ETs pinhole 40.00/25.00/100（21/22）；stairs pinhole 1.78±2.21/0.93±1.16（唯一注册 37.67±5.51，maps 1.67±0.58），stairs radial 0/0（唯一注册 28.00±9.54，maps 2.67±0.58）。两次调用的 stairs 方向一致（radial 全 0、地图更碎、覆盖率更低），ETs 两次 radial 均通过复现判据。第一次调用与主运行的 RANSAC 随机性不同（例如 stairs radial pristine tvg 455 对/29,184 内点 vs 主 455/29,107；pinhole 原 DB 相同 458/29,201），属独立重复。
- 结果 JSON 字段 `invocation_history` 与 `postprocess_notes` 记录上述过程，`EXP-025_tmp/finalize_results.py` 保留后处理源码。

### 8.3 局限

1. **样本量小**：stairs 主 n=3+3（补充合并 n=6+6），ETs 新 radial n=1（补充合并 n=2）+pinhole 对照 n=1（合并 n=2）；COLMAP 增量重建无固定随机种子，stairs 方差很大（pinhole score 0–5.26%），std 估计不稳，主判据的“显著 harm”阈值受 pinhole 大方差影响而难以触发；合并 6+6 的唯一注册结论也只是边缘。不能以本实验给出总体显著性或隐藏集性能。
2. **仅两个数据集**：ETs（22 图、2 场景 + 3 outliers、匹配稠密）与 stairs（51 图、2 场景、重复结构、匹配稀疏）；未测其他 Kaggle 训练集/隐藏集；stairs 的 GT 阈值（0.05–0.5）与 50% 纯度上限使 score 量级极小（≤5%）。
3. **相机模型只比较 pinhole vs radial，且每图独立相机（`single_camera=False`）**：未测 `single_camera=True`/共享内参、固定焦距（`ba_refine_extra_params=False`/`ba_refine_focal_length=False`）、`opencv` 模型、主点优化、去畸变预处理；因此无法拆分“径向畸变补偿”与“额外自由度/优化路径”的贡献，也不能断言 stairs 换共享内参或关掉 `k` 优化会更差/更好（留给后续）。
4. **RANSAC 非完全对称**：pinhole baseline 用现有 stairs/ETs DB 的历史 tvg（ETs 144 非零对/68,048 内点；stairs 458/29,201），radial 用新鲜 h5_to_db + 单次 RANSAC（ETs 141/68,016；stairs 455/29,107）；fresh pinhole RANSAC 校验为 ETs 141/68,006、stairs 457/29,115。确定性表完全相同，图聚类在 pristine 上结果相同（ETs 2 场景 3 outliers mod 0.474；stairs 跳过 mod 0.284/0.283），内点差 ~0.1–0.3%，不足以解释 ETs +21 mAA 或 stairs 方向性差异，但严格说包含少量 RANSAC 实现差异。
5. **人工诊断阈值**：`极端相机` 定义（`f_ratio>1.5 或 <0.3 或 |k|>1`）是任意诊断阈值；`LM fail 行` 由 stderr 文本计数，C++ 日志与线程顺序可能略有偏差；`points3D`/重投影按地图未加权或点数加权列出，仅作结构参考。
6. **时间与机器负载**：mapping 时间随随机分支与机器负载波动（如 ETs radial 14.6–31.0 s、stairs pinhole 5.9–18.8 s），不作为稳定性能结论，仅数量级参考。
7. **重复使用同一数据**：EXP-023 与 EXP-025 都在 ETs/stairs 上做模型探索，存在对公开集过拟合的风险；建议后续在未参与决策的验证集或共享内参设置上复验。

---

## 9. 建议（仅建议，未改核心代码）

1. **不建议把 `simple-radial` 直接设为全数据集全局默认基线**：ETs 强正复现，但 stairs 上完全无收益、方向偏负（6/6 score=0，注册/地图完整性更差，`k` 漂移严重）。
2. **建议在 `run_local.py` 后续版本中增加可选 `--camera-model {simple-pinhole,simple-radial}`（默认仍 `simple-pinhole`）**，并保留 `h5_to_db` 已有 `simple-radial` 建库路径；待更多数据集（至少 2–3 个，尤其 ETs 类真实照片与 stairs 类重复结构各多组）验证后，再决定是否把某些数据/全部数据的默认切到 radial。
3. **ETs 类数据**（匹配图较完整、单场景/分离清晰、真实镜头畸变）：`simple-radial` 可作为新基线/首选候选（建议与共享内参/固定内参对照一起做，以确认收益来源）。
4. **stairs 类数据**（重复结构、跨场景强边、多场景混叠）：优先问题不是相机畸变，而是**图分离/场景聚类**与**每图独立内参在碎片 map 上的病态**。后续可探索：共享内参（`single_camera=True` 或按场景共享相机）、固定/共享焦距、关闭额外参数优化、`ba_refine_principal_point=False` 下限制 `k` 边界/先验、提高 `min_model_size`/过滤跨场景边、利用多模型/多地图选择等；`simple-radial` 不应是 stairs 的解法。

---

## 10. 资源、耗时、清理、完整性与产物

### 10.1 耗时与资源（主运行，8 次 mapping）

| 阶段 | 次数 | 耗时 s | 单次 mapping s | 备注 |
|---|---:|---:|---|---|
| DB 准备（ETs/stairs 读取、fresh pinhole/radial 建库、RANSAC 校验、auto 聚类检查） | — | ~4.2 s（含在脚本 95.1 s 内） | — | ETs fresh 0.17 s/次、stairs 1.15 s/次；RANSAC 0.09/0.18 s |
| ETs radial 复现 | 1 | 14.71 | 14.60 | 1 map [22]；score 61.33/mAA 44.23 |
| ETs pinhole 可选对照 | 1 | 15.21 | 15.12 | 1 map [21]；score 40.00/mAA 25.00；LM 116 |
| stairs pinhole 核心 2 次 | 2 | 19.01 | 5.90, 12.40 | 1.10 / 5.26 分，均 50% 纯度 |
| stairs radial 核心 2 次 | 2 | 20.36 | 6.94, 13.08 | 均 0 分 |
| stairs pinhole 追加第 3 次 | 1 | 8.80 | 8.67 | 0 分 |
| stairs radial 追加第 3 次 | 1 | 13.44 | 13.30 | 0 分 |
| **主运行脚本合计** | **8** | **95.12 s（1.59 min）** | 合计 90.00 s（均值 11.25 s） | `sum_run_total_s=91.48 s` |
| 第一次调用（§8.2，补充） | 7 | ~110 s | 8.00–31.00 s | 后处理崩溃，不计入主结果；总计算约 205 s ≈ 3.4 min |

- 环境：Python 3.10.20、Windows-10-10.0.19045、pycolmap 3.11.1、numpy 2.2.6、pandas 2.3.3、h5py 3.12.1、psutil 7.2.2；`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、mapper `num_threads=4`；无 GPU、无 Kaggle 提交。
- 资源（主运行逐次）：CPU 系统平均 9.2–16.2%、峰值 14.7–38.1%；Python 进程 CPU 峰值 ETs 279.5–400.2%（约 2.8–4.0 核），stairs 107.5–107.8%（约 1.1 核，stairs 更快/更早终止）；进程树 RSS 峰值 568.7–587.8 MB（机器 31.1 GB）。

### 10.2 清理与保留

- 自动清理 `EXP-025_tmp/{runs,db_build,pristine}`：**70 个文件、53,255,474 B（50.8 MiB）** 的 DB 副本/重建二进制已删除。
- 保留小文件（`EXP-025_tmp` 合计 ≈ 1.05 MB）：`artifacts/`（8 次主运行的 `submission_{dataset}.csv` + `run_summary.json`，共 16 个）、`eval/`（4 个 GT/阈值 CSV）、`pre_registration.json`、`db_preparation.json`、`partial_results.json`、`attempt1_partial_results.json`、`console_run.log`、`finalize_results.py`。
- 临时探针与测试脚本（`probe_*.py`、`test_*`、`extract_summary.py`、`summary_dump.txt`）及本脚本 `__pycache__` 已删除。

### 10.3 源完整性

- 对以下文件/目录比较实验前后 `size/mtime_ns/sha256` 与目录快照：`work/featureout/{ETs,stairs}` 全部文件（含 stairs `colmap.db-shm/-wal`）、`data/` 全部文件（含 `train_labels.csv`、`train_thresholds.csv`、`train_labels_{ETs,stairs}.csv`、`train_thresholds_{ETs,stairs}.csv`）、`run_local.py`、`third_party/{h5_to_db,database,metric}.py`、`learning/experiments/EXPERIMENT_SESSION.md`、`learning/PROGRESS.md`、`learning/experiments/INITIAL_REVIEW.md`、`work/experiments/EXP-023_{report.md,results.json,sfm_camera_ba.py}`。**全部 `sha256_equal=True, size_equal=True, mtime_equal=True`，`featureout_unchanged=True`，`data_unchanged=True`**。
- 改动文件仅：`work/experiments/EXP-025_*`（脚本/结果/日志/报告/临时目录）与 `learning/experiments/EXPERIMENT_LOG.md` 追加的 EXP-025 一行（状态“已完成，结果待讲解”）。

### 10.4 产物与复现

产物（`work/experiments/`）：
- `EXP-025_simple_radial_validation.py`：主实验脚本（预注册、DB 准备、隔离 mapping、run_local 等价后处理、精确指标评估、聚合/判据、清理、完整性；`--rebuild-log` 从结果 JSON 重建分析日志）。
- `EXP-025_results.json`：完整结构化结果（预注册、输入/DB、8 次主运行逐次指标/地图/相机/资源、聚合、判据、建议、清理、完整性、补充第一次调用 `supplementary_attempt1`、`postprocess_notes`、`invocation_history`）。
- `EXP-025_analysis.log`：人类可读最终分析日志（主运行逐次结果、聚合、判据、建议、完整性；由 `--rebuild-log` 从结果 JSON 生成）。
- `EXP-025_report.md`：本报告。
- `EXP-025_tmp/`：保留小产物（见 §10.2）。
- `learning/experiments/EXPERIMENT_LOG.md`：追加 EXP-025 行。

复现命令（项目根目录 PowerShell；所有 Python 经 `tools/run_env.ps1`）：
```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
# 完整重跑（约 95–110 s，8 次纯 CPU mapping；测完自动清理大文件）
& tools\run_env.ps1 -W ignore::FutureWarning -u work\experiments\EXP-025_simple_radial_validation.py
# 仅从 EXP-025_results.json 重建分析日志（不跑 COLMAP，<1 s）
& tools\run_env.ps1 -W ignore::FutureWarning -u work\experiments\EXP-025_simple_radial_validation.py --rebuild-log
```

**最终一句话结论**：`simple-radial` 在 ETs 上的强正结果**独立复现且稳健**（主运行 61.33% / 44.23% / 100% / 22 注册，两次独立新运行 60.40±1.33 / 43.27±1.36；pinhole 对照 40.00% / 25.00%），但在 stairs 上**没有任何收益且方向偏负**（主运行 score 0 vs pinhole 2.12±2.78，mAA 0 vs 1.11±1.47；合并 6+6 仍 0/6 非零，注册覆盖更低、地图更碎、所有 map 混合两场景，radial 的 `k` 在碎片小图上漂移到 −2.3e6）；因此建议**保留 `simple-pinhole` 为全局默认，把 `simple-radial` 作为可选 `--camera-model` / ETs 类真实照片候选基线**，stairs 类重复结构数据应优先解决场景混叠与独立内参病态，而不是切换相机模型。
