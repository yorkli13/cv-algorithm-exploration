# EXP-023 报告：SfM 相机模型与 Bundle Adjustment 参数探索（ETs，固定特征/匹配）

> 状态：**已完成，结果待讲解**。
> 日期：2026-12-21（本地时区）｜项目：`E:\code\cv_practice\projects\imc2025`
> 目的：在**完全相同**的 ETs 4096 特征与匹配（复用 `work/featureout/ETs/*.h5`，不跑 GPU 特征/匹配）上，用纯 CPU 探索 COLMAP 相机内参模型与 Bundle Adjustment（BA）参数对相机位姿精度（score / mAA）、clusterness、注册覆盖率与耗时的影响。
> 边界：未提交 Kaggle；未修改 `run_local.py`、`third_party/*`、`learning/notes/`、`learning/PROGRESS.md`、`INITIAL_REVIEW.md`、`EXPERIMENT_SESSION.md`、`work/featureout/`、`data/` 与任何核心代码；只在 `work/experiments/EXP-023_*` 写入产物，并在 `learning/experiments/EXPERIMENT_LOG.md` 追加 EXP-023 一行。实验前后源文件与目录快照 SHA-256/size/mtime 全部一致。

---

## 1. 预注册判据、假设与预期（运行前固定）

预注册内容在**任何 COLMAP 运行之前**写入脚本常量并落盘到 `EXP-023_results.json.pre_registration`（UTC `2026-12-21T14:55:27+00:00`），运行中未改动：

- **Baseline**：`simple-pinhole` + 默认 `IncrementalPipelineOptions`（仅保留 `run_local.py` 的 3 个覆盖：`min_model_size=3`、`max_num_models=25`、`num_threads=4`），重复 **3 次**。
- **单变量配置**（相机/BA 各一次只改一个变量）：
  1. `camera_simple-radial_default`：相机模型 `simple-pinhole → simple-radial`（`h5_to_db` 重新导入同一 h5 特征/匹配，默认 mapper/BA 参数），先重复 **2 次**；若两次结果不同且累计耗时 < 200 s 则补第 **3 次**（用于更稳估计随机性）。
  2. `ba_local_2x`：`ba_local_max_num_iterations: 25 → 50`（2×），相机模型仍为 `simple-pinhole`，其余默认，重复 **2 次**。
  3. `ba_global_2x`：`ba_global_max_num_iterations: 50 → 100`（2×），相机模型仍为 `simple-pinhole`，其余默认，重复 **2 次**。
- **正结果判据（全部满足才算 positive）**，以配置的重复实验**均值**对比 baseline 3 次均值/样本标准差（ddof=1）：
  1. `variant mean score > baseline mean score + 1 × baseline std(score)`；
  2. `variant mean mAA > baseline mean mAA + 1 × baseline std(mAA)`；
  3. `variant mean clusterness ≥ baseline mean clusterness − 1 × baseline std(clusterness)`（不明显变差）；
  4. `variant mean 唯一注册图像数 ≥ baseline mean − 1 × baseline std`（不明显变差）。
  - 同时报告每次单独结果与“是否所有重复都超过阈值”作为诊断，但**不以单次结果下结论**。
- **条件组合规则**：仅当至少一个单变量配置满足上述判据，才执行 1 个组合配置（`simple-radial` + 两个 BA 配置中平均 score 最高者），重复 **2 次**，作为相对 baseline 的验证；若无正结果则跳过组合。

**假设与预期**

- **H1（相机模型）**：ETs 是真实照片，针孔模型忽略镜头径向畸变；`simple-radial` 增加一个径向畸变参数 `k`，若畸变确实造成投影残差/位姿形变，应降低重投影误差并改善相机中心几何（mAA 上升）。风险：`run_local` 的 `single_camera=False` 使 22 张图各有独立内参相机，`simple-radial` 每相机有 4 个内参（`f,cx,cy,k`，其中 `f` 与 `k` 会被 BA 优化），自由度更多，可能过拟合或使弱约束图像发散。
- **H2（local BA 迭代 2×）**：local BA 在每张新图注册后对局部 6 图窗口反复运行；更多迭代可能减少增量过程中的位姿/内参漂移，或若默认 25 次已收敛则无明显变化，仅耗时略增。
- **H3（global BA 迭代 2×）**：global BA 在重三角化检查点联合优化全部相机与 3D 点；更多迭代可能降低全局残差/漂移，也可能因数值退化（LM 求解失败/内参漂移）只增加耗时而不改善位姿。
- **零假设/噪声预期**：COLMAP 增量重建具有随机性（历史 EXP-006 同配置 ETs 42.42% vs 40.00%），且 mAA 因严格阈值计数呈离散台阶（全局每命中 1 次门槛 = 1/52 = **1.923%**），单次 1–2 个点差异不可信；必须用重复测量建立噪声带，且 BA 小改动很可能落在噪声内。

---

## 2. 结论摘要

1. **预注册判据整体达到正结果，但强度高度不均**：
   - `simple-radial`：**强正结果**。3 次 score = 61.33 / 63.16 / 61.33（均值 **61.94 ± 1.05**），mAA 均值 **44.87 ± 1.11**；相对 baseline 均值 +24.52 score / +21.79 mAA，3 次全部远高于 baseline 均值+1 std（41.89 / 26.41），clusterness 100%（不降）、唯一注册 21–22（不降）。这是本次唯一稳健、幅度远超噪声的算法收益。
   - `ba_local_2x`（`ba_local_max_num_iterations 25→50`）：**按预注册判据为边缘正结果**。2 次均恰好 score 42.42 / mAA 26.92 / 22 张注册，均值 42.42/26.92 刚好越过阈值 41.89/26.41（+0.53/+0.52），2 次完全相同且均高于阈值。但它只比 baseline 非故障运行（40.00/25.00）高 2.42/1.92，且与历史 baseline 单次最佳 42.42/26.92 相同；baseline 3 次中 1 次内参发散（rep2，32.26/19.23）拉低了均值与 std，故**不能确认是稳定算法增益**，更可能是“2 次都没触发故障模式”的边缘/降方差信号。
   - `ba_global_2x`（`ba_global_max_num_iterations 50→100`）：**未通过**。均值 score 37.34 ± 7.19 / mAA 23.08 ± 5.44；一次 42.42（9.26 s），另一次仅 32.26 且 mapping 耗时 **63.64 s**（伴随约 102 条 LM 稠密 Cholesky 求解失败告警）。更多全局迭代没有提高精度，且引入严重耗时/退化风险。
2. **条件组合**：因 `simple-radial` 与 `ba_local_2x` 均满足判据，按规则执行 `combo_simple-radial_ba_local_2x` 2 次：score **66.67 / 63.16（均值 64.91 ± 2.48）**，mAA **50.00 / 46.15（均值 48.08 ± 2.72）**，clusterness 100%，唯一注册 22/21。相对 baseline 为正，但相对 `simple-radial` 单变量（61.94 ± 1.05 / 44.87 ± 1.11）仅 +2.97 / +3.21 且分布重叠（2 次 vs 3 次、组合 std 更大），**不能认为组合有超出 `simple-radial` 的可靠增量**；主导因素是相机模型。
3. **Baseline 噪声很大且呈双峰故障**：3 次 score = 40.00 / **32.26** / 40.00，mAA = 25.00 / **19.23** / 25.00，均值 ± std = **37.42 ± 4.47** / **23.08 ± 3.33**。rep2 中 ET 场景的多台相机焦距发散（最大 `f_ratio = 143,706`），仅注册 18/22（缺 3 张 ET 场景图 + 1 张 outlier），点数 3,145（正常约 7,500）；另两次 22/22、正常。clusterness 恒为 100%（图聚类阈值 74、2 场景、3 outliers、modularity 0.474 在**全部 12 次运行**中完全相同）。
4. **算法理解要点**：`run_local` 用 `single_camera=False` 给 22 张图各建独立相机，默认 `ba_refine_focal_length=True` 且 `ba_refine_extra_params=True`，所以 `simple-pinhole` 实际在联合优化 22 个独立焦距；弱约束图像（尤其是 3 张 outlier 图）焦距可任意漂移，场景相机也可能在随机路径下发散。`simple-radial` 增加径向畸变 `k` 后，3 次重建点数约 7,580、重投影误差降至约 0.753 px（baseline 非故障约 0.81 px）、全部 19 张 GT 场景图均注册（2/3 次仅缺 `outliers_out_et003.png` 这 1 张 outlier），mAA 两个场景均提升（尤其 another_ET 35.71%→58.33%，ET 8.33%→29.17%）。
5. **异常（仅后处理，不影响位姿/提交文件）**：首次运行的评分封装误把 `metric.score()` 返回值 `(score_full, score_a, score_b)` 当作 `(score, mAA, clusterness)`（实际该函数只在 verbose 文本里打印 mAA/clusterness）。保留了全部 12 个 submission CSV，通过 `--rescore` 用 `metric.py` 自身的底层函数精确重算 mAA/clusterness，并与 `metric.score()` 原始 score 与 verbose 输出逐次交叉校验（12/12 一致、submission SHA-256 12/12 一致）。`score` 在首次即正确。重算后单变量正结果为 `simple-radial` 与 `ba_local_2x`，与首次已执行的组合触发一致，组合有效性不受影响。
6. **总耗时/资源**：12 次 COLMAP 运行总脚本时间 **234.2 s（3.90 min）**，全部纯 CPU、`OMP_NUM_THREADS=MKL_NUM_THREADS=4`、mapper `num_threads=4`；进程 RSS 峰值 586 MB，系统 CPU 单次均值 13.4–22.1%、峰值 53.5%，进程 CPU 峰值约 2.5–4.1 核；无 GPU、无 Kaggle 提交。大临时文件（59 个，74.1 MB）已清理。
7. **改动文件**：仅新增 `work/experiments/EXP-023_sfm_camera_ba.py`、`EXP-023_results.json`、`EXP-023_analysis.log`、`EXP-023_report.md`、`EXP-023_tmp/`（仅留 27 个小文件 ≈ 272 KiB）及 `EXPERIMENT_LOG.md` 追加一行；源特征/DB/数据/核心代码哈希与 mtime 均未变。

---

## 3. 默认参数、输入配置与 DB 准备

### 3.1 默认 `pycolmap.IncrementalPipelineOptions()`（pycolmap 3.11.1，实验前实读）

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `ba_local_max_num_iterations` | **25** | local BA 最大迭代 |
| `ba_global_max_num_iterations` | **50** | global BA 最大迭代 |
| `ba_refine_focal_length` | **True** | BA 优化每台相机焦距 |
| `ba_refine_principal_point` | **False** | BA **不**优化主点（保持 `W/2,H/2`） |
| `ba_refine_extra_params` | **True** | BA 优化额外畸变参数（对 simple-pinhole 无；对 simple-radial 优化 `k`） |
| `ba_local_max_refinements` / `_change` | 2 / 0.001 | local BA 重精化次数/阈值 |
| `ba_global_max_refinements` / `_change` | 5 / 0.0005 | global BA 重精化次数/阈值 |
| `ba_local_num_images` | 6 | local BA 窗口图像数 |
| `ba_global_images_ratio` / `ba_global_points_ratio` | 1.1 / 1.1 | 全局 BA 触发增长比 |
| `ba_global_images_freq` / `ba_global_points_freq` | 500 / 250000 | 全局 BA 频率阈值 |
| `ba_local_function_tolerance` / `ba_global_function_tolerance` | 0.0 / 0.0 | 函数变化停止阈值（0 表示不用该停止条件/默认） |
| `min_num_matches` | 15 | 两视图最少匹配 |
| `multiple_models` / `max_num_models` / `min_model_size` | True / 50 / 10 | 多模型与最小模型尺寸 |
| `num_threads` | -1 | 默认自动线程 |
| `mapper.local_ba_num_images` / `local_ba_min_tri_angle` | 6 / 6.0° | mapper 局部 BA 设置 |
| `mapper.abs_pose_refine_focal_length` / `_extra_params` | True / True | 新图绝对位姿注册时也精化内参 |
| `mapper.init_min_num_inliers` / `init_min_tri_angle` | 100 / 16° | 初始像对条件 |
| `mapper.filter_max_reproj_error` / `filter_min_tri_angle` | 4.0 px / 1.5° | 观测过滤阈值 |
| `triangulation.*` | create/continue 2.0°, merge/complete 4.0 px, min_angle 1.5° 等 | 三角化设置 |

`run_local.py` 在构造后覆盖 3 项：`min_model_size=3`、`max_num_models=25`、`num_threads=4`；本实验完全沿用（`ba_*` 均默认，除显式单变量覆盖）。

### 3.2 固定输入（与 EXP-015 Case 4 的 4096 特征配置逐位一致）

| 文件（`work/featureout/ETs/`） | 大小 | SHA-256（前 16 hex） | 内容/配置来源 |
|---|---:|---|---|
| `keypoints.h5` | 729,784 B | `a5b3f9aca75ede5b…` | 22 图、89,943 关键点（每图 3,927–4,096，float32 (N,2)）；ALIKED `max_num_keypoints=4096, resize=1024, detection_threshold=0.01`；哈希与 EXP-015 Case 4 逐位一致 |
| `descriptors.h5` | 46,061,056 B | `00fb6835fed564f0…` | 89,943×128 float32；同上 |
| `matches.h5` | 1,182,704 B | `022876f4ae21be7a…` | 157 个存储 pair（exhaustive 231 对中）、68,914 匹配（min 15 / median 53 / max 2,681，int64）；LightGlue ALIKED，`min_matches=15`；哈希与 EXP-015 Case 4 逐位一致 |
| `colmap.db` | 2,031,616 B | `e3caf73c4ee84438…` | 既有 DB（只读）：22 相机 model 0 `simple-pinhole`、22 图、89,943 kp、231 matches 行（157 非零，68,914 匹配）、231 `two_view_geometries` 行（144 非零，68,048 内点） |

**相机设置证实**：`run_local.py` 调用 `add_keypoints(db, ..., "simple-pinhole", False)`，即 `single_camera=False`，`h5_to_db.create_camera` 对**每张图**创建一个相机：22 相机、model 0、`params=[f, W/2, H/2]`；ETs 图片 EXIF 无 `FocalLengthIn35mmFilm`，故 `get_focal` 返回 `1.2 × max(W,H)`（如 360×640 → `[768,180,320]`），`prior_focal_length=0`。图像尺寸/相机 ID 对应：cam1–10 `another_et_*` 360×640；cam11–19 `et_et000–008` 480×640；cam20 `outliers_out_et001` 262×450；cam21 `outliers_out_et002` 300×300；cam22 `outliers_out_et003` 344×500。

### 3.3 DB 准备与一致性（临时目录独立副本）

| 项目 | 结果 |
|---|---|
| 现有 `colmap.db` 是否可直接用 | **可以**（作 baseline/BA 的 frozen pristine 验证 DB）。用它作 pristine 的原因是其中 `two_view_geometries` 已由历史 RANSAC 填充，且其确定性表与从 h5 新鲜重建完全一致，可把 baseline 多次重复的差异隔离为 mapper 随机性 |
| 新鲜 `simple-pinhole` DB 重建 | `h5_to_db.add_keypoints(..., "simple-pinhole", single_camera=False)` + `add_matches`，耗时 **0.165 s**；cameras/images/keypoints/非零 matches（157 对、68,914 匹配、逐 pair 字节哈希）与现有 DB **全部相等**；现有 DB 仅多 74 行零匹配行（COLMAP matcher 写的空行） |
| 新鲜 `simple-pinhole` RANSAC 校验副本 | `pycolmap.match_exhaustive` 耗时 **0.086 s** → tvg 231 行、**68,009 内点 / 141 非零 pair**（config 3: 133 对/67,758；config 6: 8 对/251；config 0: 90 对/0）。与现有历史 DB（68,048 / 144）的少量差异来自 RANSAC 随机性 |
| 新鲜 `simple-radial` DB 重建 | 同一 h5，`h5_to_db` 重建耗时 **0.166 s** → 22 相机 model **2** `simple-radial`，`params=[f, W/2, H/2, 0.1]`；images/keypoints/非零 matches 与 pinhole **逐项相等**，仅相机表不同 |
| `simple-radial` pristine 验证 DB | 对新鲜 radial DB 执行一次 `pycolmap.match_exhaustive`（**0.086 s**）得 tvg 231 行、**67,965 内点 / 139 非零 pair**（config 3: 131/67,715；config 6: 8/250；config 0: 92/0）；冻结为 radial pristine |
| 每次尝试隔离 | 每次 run 复制 pristine verified DB 到独立 `runs/<run_id>/colmap.db` 与独立 `rec/` 输出目录；**全部 12 次 mapping 后 run DB 文件 SHA-256 均改变**（逻辑计数 `two_view_geometries`/matches/相机模型不变），说明 `incremental_mapping` 确实会改 DB 文件，独立副本与 pristine 保留是必要的；源 `colmap.db` 未被触碰 |
| 评估文件 | 临时目录 `EXP-023_tmp/eval/` 从 `data/train_labels.csv`/`train_thresholds.csv` 过滤 ETs 22 行/2 行；与既有 `data/train_labels_ETs.csv`、`train_thresholds_ETs.csv` **字节完全相同**（SHA-256 `6df29932…` / `9f47fbc7…`），未写 `data/` |

**注意的混杂**：baseline/BA 使用现有 DB 的历史 RANSAC 结果（68,048 内点/144 对），radial 使用自己新鲜 RANSAC 的结果（67,965/139 对），且两者模型不同 RANSAC 输入 intrinsics 也不同；两视图内点差约 0.1%、非零对差 5 对。两者图聚类结果完全相同，且这不足以解释 mAA 20+ 个百分点的差距，但严格来说相机模型对比包含少量 RANSAC 实现差异（见局限）。

---

## 4. 评估与实验执行

- **指标定义**：`third_party/metric.py` full 模式，`inl_cf=0, strict_cf=-1, skip_top_thresholds=2, to_dec=3`，harmonic `score = 2·mAA·clusterness/(mAA+clusterness)`（单位 %）。
  - **mAA**：对每个 GT 场景（非 outliers）与提交场景配对，用 Horn 相似变换（旋转+平移+尺度）对齐相机中心 `c = -Rᵀt`，阈值取 ETs 每场景 6 个阈值中后 4 个 `[0.008, 0.01, 0.02, 0.04]`；每个场景每个阈值允许 3 个漏检（`max(count−3,0)`）；ETs 全局分母 `4×(19−2×3)=52`，故 1 次门槛命中 = **1.923%**。场景内 mAA 步长：ET（9 图）为 1/24=4.167%，another_ET（10 图）为 1/28=3.571%。
  - **clusterness**：对每个 GT 场景选最佳用户场景（按匹配到的同场景相机数优先、mAA 次之），得分 = 匹配到同场景的 gt/user 相机数 ÷ 用户场景大小；本质是**纯度/precision**，未注册或漏掉的图进入 outliers 不扣用户簇纯度。
  - **score**：mAA 与 clusterness 的调和平均。
- **评分实现与修正**：`metric.score()` 只返回 score 元组 `((full, mask_a, mask_b), scene_scores)`，mAA/clusterness 只在 verbose 打印文本。首次 12 次运行后我已发现封装层把返回值 `[1],[2]` 误标签为 mAA/clusterness（首次结果中显示的 `cluster=0.00%` 即此 bug）；随后在**不重跑 COLMAP** 的前提下，对保留的 12 份 submission CSV 用 `metric.py` 自身底层函数（`read_csv`, `register_by_Horn`, `mAA_on_cameras`, `get_mAA_score`, `get_clusterness_score`, `fuse_score`）精确重算 mAA/clusterness，并对每次运行校验：精确 score == `metric.score()` 原始 score（<1e-6）、round(score/mAA/clusterness,2) == verbose 文本、submission SHA-256 与运行结束时一致。**12/12 全部通过**。所有结果表均采用修正后的最终数值（`EXP-023_results.json` 的 `runs[*].metric`、`aggregates`、`criterion_evaluation` 等；审计说明见 `scoring_provenance` 与 `runs[*].metric_first_pass_note`）。首次的 `score` 值本身是正确的。
- **重复策略**：baseline 3 次；radial 前 2 次 score 61.33 vs 63.16 不同且当时累计 81.6 s < 200 s → 自动补第 3 次（结果 61.33）；BA 两个配置各 2 次；组合 2 次。共 **12 次 mapping**。
- **运行顺序**：baseline×3 → radial×2（+自适应第 3 次）→ `ba_local_2x`×2 → `ba_global_2x`×2 → 判据计算 → 组合×2。

---

## 5. 实验结果

### 5.1 Baseline：`simple-pinhole` + 默认 mapper × 3

> 说明：`f_ratio` = BA 后该相机焦距 / 初始焦距（`get_focal` 的 `1.2×max(W,H)`；初始 sum 由 pristine DB 相机表读取）；`points3D` 取最大 map 的点数；`clusterness` 均为 100%。

| rep | score | mAA | clusterness | 唯一注册 | maps [大小] | 缺失图像 | points3D | 平均重投影 px | f_ratio 均值 [min,max] | mapping s | CPU sys avg/max | RSS max MB |
|---|---:|---:|---:|---:|---|---|---:|---:|---|---:|---|---:|
| 1 | 40.00 | 25.00 | 100.00 | 22/22 | 1 [22] | 无 | 7,551 | 0.8096 | 0.8696 [0.4655, 1.7901] | 9.48 | 15.0 / 30.6% | 577.4 |
| 2 | **32.26** | **19.23** | 100.00 | **18/22** | 1 [18] | `et_et000/001/003`, `outliers_out_et003` | 3,145 | 0.8898 | **9429.87** [0.2228, **143706.9**] | 17.03 | 15.3 / 42.4% | 562.8 |
| 3 | 40.00 | 25.00 | 100.00 | 22/22 | 1 [22] | 无 | 7,452 | 0.8144 | 0.8929 [0.6960, 1.6421] | 13.87 | 22.1 / 53.5% | 577.8 |
| **均值±std** | **37.42 ± 4.47** | **23.08 ± 3.33** | **100.00 ± 0.00** | **20.67 ± 2.31** | 1 [18–22] | — | 6,049 ± 2,516 | 0.8379 ± 0.0450 | — | **13.46 ± 3.79** | avg 17.5% | max 577.8 |

- 噪声范围：score **[32.26, 40.00]**，mAA **[19.23, 25.00]**，唯一注册 **[18, 22]**；预注册阈值：score **> 41.89**，mAA **> 26.41**，clusterness **≥ 100.00**，唯一注册 **≥ 18.36**。
- 离散台阶效应明显：rep1 与 rep3 各场景 mAA 完全相同（ET 12.50%，another_ET 35.71%），虽位姿不同；rep2 的 ET 场景 mAA 0%、another_ET 仍 35.71%，但 ET 只注册 6/9 张（缺 `et_et000/001/003`）。
- **故障根因线索**：rep2 中 `et_et002/005/006/007/008`（camera 13/16/17/18/19）的焦距分别变成初始的 143,706× / 10,939× / 8,220× / 6,863× / 0.223×；这正是 ET 场景相机，导致 ET 场景 3 张图未注册、几何崩坏（mAA 19.23，score 32.26）。rep1/rep3 中极端相机主要是 outlier 图（cam20/21），不影响 GT 场景指标。历史 EXP-001 单次 42.42%（mAA 26.92%）与 EXP-006 的 40.00% 也在 baseline 随机分布内，说明本次 baseline 均值被 1/3 的故障运行拉低。

### 5.2 各变体逐次结果（全部 12 次运行）

| 配置 | rep | 相机/覆盖 | score | mAA | cluster | 唯一注册 | 缺失图像 | maps | points3D | 重投影 px | f_ratio 均值 [min,max] | k 均值 [min,max] | mapping s | CPU sys avg/max | RSS max MB |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|---|---:|
| radial | 1 | radial, 默认 | **61.33** | **44.23** | 100 | 21/22 | `outliers_out_et003` | 1 [21] | 7,594 | 0.7408 | 0.7171 [0.2124, 0.8733] | −0.0389 [−0.3647, 0.2273] | 20.56 | 16.0 / 38.9% | 577.6 |
| radial | 2 | radial, 默认 | **63.16** | **46.15** | 100 | 21/22 | `outliers_out_et003` | 1 [21] | 7,563 | 0.7578 | 0.7550 [0.2945, 0.8854] | −0.0376 [−0.1331, 0.3198] | 19.74 | 20.4 / 47.2% | 579.3 |
| radial | 3 | radial, 默认 | **61.33** | **44.23** | 100 | 22/22 | 无 | 1 [22] | 7,582 | 0.7608 | 0.7769 [0.2980, 1.3411] | −0.0415 [−0.1325, 0.2440] | 17.46 | 19.4 / 45.8% | 583.3 |
| ba_local_2x | 1 | pinhole, `ba_local 50` | **42.42** | **26.92** | 100 | 22/22 | 无 | 1 [22] | 7,541 | 0.8079 | 0.8414 [0.5213, 1.2549] | — | 9.20 | 13.4 / 26.3% | 582.9 |
| ba_local_2x | 2 | pinhole, `ba_local 50` | **42.42** | **26.92** | 100 | 22/22 | 无 | 1 [22] | 7,547 | 0.8163 | 0.8289 [0.5353, 1.4497] | — | 24.17 | 14.6 / 33.3% | 584.8 |
| ba_global_2x | 1 | pinhole, `ba_global 100` | **32.26** | **19.23** | 100 | 21/22 | `outliers_out_et003` | 1 [21] | 7,210 | 0.9304 | 0.7910 [0.3851, 1.4712] | — | **63.64** | 21.4 / 40.2% | 580.9 |
| ba_global_2x | 2 | pinhole, `ba_global 100` | **42.42** | **26.92** | 100 | 22/22 | 无 | 1 [22] | 7,534 | 0.8129 | 0.8468 [0.4554, 1.3390] | — | 9.26 | 15.5 / 27.0% | 584.3 |
| combo | 1 | radial + `ba_local 50` | **66.67** | **50.00** | 100 | 22/22 | 无 | 1 [22] | 7,611 | 0.7639 | 0.8203 [0.5651, 1.3911] | −0.0131 [−0.4893, 0.7792] | 10.80 | 14.6 / 27.6% | 586.4 |
| combo | 2 | radial + `ba_local 50` | **63.16** | **46.15** | 100 | 21/22 | `outliers_out_et003` | 1 [21] | 7,541 | 0.6914 | 25.14 [0.2047, **512.97**]※ | 4164.1 [−0.1292, **87446.9**]※ | 17.52 | 14.2 / 41.2% | 582.8 |

※ combo rep2 的极端值全部来自 **camera 21 = `outliers_out_et002`（300×300 outlier 图）**：`f` 从 360 漂到 184,670（`f_ratio 512.97`）、`k=87,446.9`；其余相机正常（`f_ratio` 均值忽略该相机约 0.75，k 最小 −0.129）。该相机不属于任何 GT 场景，故 mAA 不受影响（46.15/score 63.16）。这再次证明弱约束 outlier 图的独立相机内参可任意漂移。

所有 12 次运行的图聚类输出完全相同：`graph clustering auto: threshold=74, scenes=2, outliers=3, modularity=0.474`；提交场景数在有缺失注册图时相应变化（如 baseline rep2：cluster0=10, cluster1=6, outliers=6；其余注册 21/22 时只缺 outlier 图，仍为 cluster0=10, cluster1=9, outliers=3）。

### 5.3 汇总（均值 ± 样本标准差 ddof=1）

| 配置 | n | score (%) | mAA (%) | clusterness (%) | 唯一注册 | mapping s | 平均重投影 px | points3D（最大 map） | 备注 |
|---|---:|---|---|---|---:|---:|---:|---:|---|
| baseline simple-pinhole | 3 | 37.42 ± 4.47 | 23.08 ± 3.33 | 100.00 ± 0.00 | 20.67 ± 2.31 | 13.46 ± 3.79 | 0.8379 ± 0.0450 | 6,049 ± 2,516 | 1/3 次内参发散故障 |
| **camera_simple-radial** | 3 | **61.94 ± 1.05** | **44.87 ± 1.11** | 100.00 ± 0.00 | 21.33 ± 0.58 | 19.25 ± 1.61 | 0.7532 ± 0.0108 | 7,580 ± 16 | 3 次全部 61–63 / 44–46；仅 2/3 次缺 1 张 outlier 图 |
| ba_local_2x | 2 | 42.42 ± 0.00 | 26.92 ± 0.00 | 100.00 ± 0.00 | 22.00 ± 0.00 | 16.68 ± 10.59 | 0.8121 ± 0.0060 | 7,544 ± 4 | 2 次完全同分；相对 **baseline 均值** 边缘过线；相对历史 42.42 无提升 |
| ba_global_2x | 2 | 37.34 ± 7.19 | 23.08 ± 5.44 | 100.00 ± 0.00 | 21.50 ± 0.71 | 36.45 ± 38.45 | 0.8716 ± 0.0831 | 7,372 ± 229 | 一次 63.64 s / 32.26；未达判据 |
| combo radial+local_2x | 2 | 64.91 ± 2.48 | 48.08 ± 2.72 | 100.00 ± 0.00 | 21.50 ± 0.71 | 14.16 ± 4.75 | 0.7276 ± 0.0512 | 7,576 ± 50 | 相对 baseline 正；相对 radial 增量不显著（重叠） |

### 5.4 预注册判据判定表

| 配置 | mean score vs >41.89 | mean mAA vs >26.41 | mean clusterness vs ≥100 | mean 唯一注册 vs ≥18.36 | 判定 |
|---|---:|---:|---:|---:|---|
| camera_simple-radial | 61.94 ✅ (+24.52) | 44.87 ✅ (+21.79) | 100.00 ✅ | 21.33 ✅ | **positive（强）** |
| ba_local_2x | 42.42 ✅ (+5.00) | 26.92 ✅ (+3.85) | 100.00 ✅ | 22.00 ✅ | **positive（边缘）** |
| ba_global_2x | 37.34 ❌ (−0.08) | 23.08 ❌ (0.00) | 100.00 ✅ | 21.50 ✅ | **not positive** |
| combo_simple-radial_ba_local_2x | 64.91 ✅ (+27.49) | 48.08 ✅ (+25.00) | 100.00 ✅ | 21.50 ✅ | positive（组合验证，非单变量） |

阈值来源：baseline score 37.419 ± 4.470 → 41.889；mAA 23.077 ± 3.331 → 26.408；clusterness 100 ± 0 → 100；唯一注册 20.667 ± 2.309 → 18.357。诊断信息：radial 3/3、ba_local 2/2、combo 2/2 次单独结果均超过 score/mAA 阈值；ba_global 仅 rep2 单独超过。

### 5.5 分场景 mAA 拆解（说明收益来自哪里）

| 配置 | ET 场景 mAA（各次） | ET 均值 | another_ET 场景 mAA（各次） | another_ET 均值 | 说明 |
|---|---|---:|---|---:|---|
| baseline | 12.50, 0.00（仅 6/9 注册）, 12.50 | 8.33 | 35.71, 35.71, 35.71 | 35.71 | ET 场景精度低且 rep2 掉 3 图 |
| radial | 25.00, 29.17, 33.33 | **29.17** | 60.71, 60.71, 53.57 | **58.33** | 两个场景均显著提升；场景图 19/19 全注册 |
| ba_local_2x | 12.50, 12.50 | 12.50 | 39.29, 39.29 | 39.29 | another_ET 略升（+3.57），ET 不变 |
| ba_global_2x | 0.00, 12.50 | 6.25 | 35.71, 39.29 | 37.50 | rep1 全部 19 张场景图已注册但 ET 位姿全部未过阈值（0%），说明是**位姿精度**差而非覆盖 |
| combo | 37.50, 33.33 | **35.42** | 60.71, 57.14 | **58.93** | 组合在 ET 场景均值最高；但各次波动与样本少 |

（每次场景内计算使用用户场景大小：baseline rep2 ET cluster 6 张全部纯正、clusterness 仍 100%；场景 mAA 步长见 §4。）

---

## 6. 算法原理

### 6.1 COLMAP 相机内参模型（本实验对比的两种）

相机模型把相机坐标系 3D 点 `(X,Y,Z)` 投影到像素 `(u,v)`：

- **SIMPLE_PINHOLE（model 0，baseline）**：3 参数 `[f, cx, cy]`。单焦距 `f`（水平/垂直同焦距，方形像素）、主点固定 `(cx,cy)=(W/2,H/2)`、**无镜头畸变**。投影 `u = f·X/Z + cx, v = f·Y/Z + cy`。本实验每张图独立一个相机，BA 默认 `ba_refine_focal_length=True` 只优化该相机的 `f`；`ba_refine_extra_params=True` 对它没有额外参数；`ba_refine_principal_point=False` 固定主点。初始 `f=1.2·max(W,H)`。
- **SIMPLE_RADIAL（model 2，变体）**：4 参数 `[f, cx, cy, k]`。在针孔基础上加入**单个径向畸变系数 `k`**（COLMAP 对径向距离做多项式/除法型径向缩放；`h5_to_db` 初始化 `k=0.1`），可描述镜头径向桶形/枕形畸变导致的直线弯曲。BA 默认同时优化 `f` 与 `k`（每台相机 2 个内参自由度，22 台共 44 个），主点仍固定。`max_extra_param=1.0` 限定畸变参数范围。
- **几何含义**：针孔模型假设所有入射光线严格满足中心投影；若真实照片存在未校正径向畸变，远离光心的关键点射线方向被系统扭曲，相机位姿/3D 结构必须“扭曲”去吸收这部分残差，降低相机中心几何精度。径向模型允许投影曲线弯曲，使射线几何更接近真实，从而可能同时降低重投影误差、改善相机中心形状。但每台相机独立建模会放大自由度与弱约束发散风险（本实验确实观察到 outlier 相机 21 的 `k/f` 漂移，以及 baseline 场景相机焦距漂移）。

### 6.2 重投影误差、局部/全局 BA 做什么

- **重投影误差**：对每条观测（图像 i 中看到 3D 点 j，观测像素 `x_ij`），用当前相机位姿 `(R_i,t_i)`、内参 `θ_i` 与 3D 点 `X_j` 预测 `x̂_ij = π(θ_i, R_i X_j + t_i)`，残差 `r_ij = x̂_ij − x_ij`。Bundle Adjustment 最小化鲁棒加权平方和 `Σ ρ(||r_ij||²)`，联合优化：
  - 每张已注册图像的位姿 `R_i, t_i`（6 DoF）；
  - 每个 3D 点的坐标 `X_j`（3 DoF）；
  - 默认还会优化内参：`f_i`（`ba_refine_focal_length=True`），以及额外参数 `k_i`（`ba_refine_extra_params=True`，仅对 simple-radial）；主点不优化（`ba_refine_principal_point=False`）。
  - COLMAP 使用 LM（Levenberg–Marquardt）迭代与 Schur 补消元；当 camera block 数值退化/秩亏时，可能出现本实验日志中的 `Linear solver failure ... dense Cholesky factorization`。
- **Local BA（局部 BA）**：增量重建每注册一张新图后，围绕它选取局部共视窗口（`ba_local_num_images=6`，按共视关系与 `local_ba_min_tri_angle=6°` 筛选），只优化窗口中相机、其内参及可见 3D 点；计算量小、调用频繁（本数据约每注册 1 张图跑一次），作用是抑制增量漂移并把新图平滑融入当前模型。`ba_local_max_num_iterations=25` 是每次 local BA 的迭代上限，`ba_local_max_refinements=2` 控制重精化。
- **Global BA（全局 BA）**：模型增长触发（图像/点数相对上次增长 >1.1 倍，或达到 freq 阈值）与重三角化后，优化**全部**已注册相机与 3D 点；`ba_global_max_num_iterations=50` 是每轮上限，`ba_global_max_refinements=5`、`ba_global_max_refinement_change=0.0005` 控制重精化。小数据（22 图）几乎每次新增图像都会触发全局 BA（10% 增长比很快满足）。
- **为什么影响相机中心与 mAA**：mAA 的输入是相机中心 `c_i=-R_iᵀt_i`，先按场景做 Horn 相似变换（吸收全局旋转/平移/**尺度**）再比较；所以均匀尺度误差不影响 mAA，但非相似形变、增量漂移、错误内参（焦距/畸变）造成的投影几何错配会直接变成相机中心形状误差。BA 改变位姿/内参/3D 点：更好的内参与更充分收敛的 BA 可减小形状误差，让更多相机落入 `0.008–0.04` 的严格阈值，mAA 离散跳升；反之更多迭代若导致 LM 发散/内参漂移，也可能变差并拖慢速度。clusterness 与图聚类来自 RANSAC 两视图内点图（阈值 74 → 2 簇 + 3 outliers），BA 不改写 `two_view_geometries`，故本实验 clusterness 始终 100%，指标差异完全由 mAA/位姿与场景注册覆盖驱动。

---

## 7. 结果解读、异常与局限

### 7.1 结果解读

1. **`simple-radial` 强而稳定**：3 次重复 score 标准差仅 1.05（约为 baseline std 的 1/4），mAA 44.23–46.15 全部远高于 baseline 最高 25.00；重建点数稳定 7,563–7,594（baseline 故障 run 仅 3,145），重投影误差 0.741–0.761 px 低于 baseline 0.810–0.814（非故障）与 0.890（故障）；19 张 GT 场景图在 3 次中均全部注册（2 次只缺 `outliers_out_et003` 这张 outlier 图）。两个 GT 场景 mAA 均提升，说明不是单场景偶然跳变。机制上最可能是径向畸变参数让真实镜头投影更自洽，并改变/稳定了每相机焦距优化路径；但本实验未做共享相机/固定内参/先去畸变对照，不能完全拆分“真实畸变补偿”与“额外自由度改变优化路径/避免 pinhole 退化”的贡献。
2. **`ba_local_2x` 只是边缘正结果**：2 次完全相同的 42.42/26.92/22 注册/无焦距发散（f_ratio 0.52–1.45），形式上通过预注册均值阈值（+0.53/+0.52），但幅度只有 1 个 mAA 门槛单位左右；baseline 非故障两次为 40.00/25.00，历史 EXP-001 baseline 单次本来就到 42.42/26.92。合理表述是“**本次 2 次中未出现 baseline rep2 的内参发散故障，得分与历史正常 baseline 持平**”，而非“local BA 迭代翻倍提高精度”；2 次重复不足以证明降方差，需更多重复（如 5–10 次）才能判定。
3. **`ba_global_2x` 无效且有害耗时风险**：rep1 63.64 s（baseline 均值 ~13.5 s 的 4.7×）、约 102 条 LM Cholesky 失败告警，全部 19 张场景图虽注册但 ET 场景 mAA 0%，总分 32.26；rep2 9.26 s、42.42 正常。全局迭代上限翻倍在数值退化时只让 solver 反复失败/耗时，平均精度无改善（均值 37.34 vs baseline 37.42）。说明“更多迭代=更准”不成立，迭代预算需与收敛判据、阻尼/退化处理、内参约束一起考虑。
4. **组合 `radial + ba_local_2x`**：最好单次 66.67/50.00，但两次 66.67/63.16 与 radial 单变量 61.33–63.16 大幅重叠；均值仅高 +2.97 score/+3.21 mAA，且 n=2、std 更大。无法判定组合优于单独 radial；`simple-radial` 是主导因素。combo rep2 outlier cam21 的 `f/k` 发散再次说明独立相机内参不受约束。
5. **clusterness 恒 100% 的正确理解**：它衡量簇纯度而非召回；baseline rep2 ET 只注册 6/9 时，用户带标签簇 `cluster1` 大小也是 6（纯 ET），漏掉的 3 张进 outliers 不降低纯度，而 mAA 直接跌到 0（ET）。因此本实验没有“cluster 变差/变好”，变化只发生在位姿精度与已注册场景覆盖。

### 7.2 异常与审计

- **评分封装 bug（已修正）**：见 §4；只影响首次写入的 mAA/clusterness 字段标签，不影响 COLMAP 位姿、submission 文件、score 值。`EXP-023_results.json` 保留 `runs[*].metric_first_pass_note`、`scoring_provenance` 供审计；组合在首次已触发执行，重算后单变量 positives 仍为 `["camera_simple-radial_default","ba_local_2x"]`，与执行的 `combo_simple-radial_ba_local_2x`（最佳 BA = `ba_local_2x`）一致。
- **baseline rep2 内参发散**：见 §5.1；属于 COLMAP 随机性 + 22 独立可调焦相机的真实失败模式，是 baseline std 大（4.47/3.33）的主因；也意味着“baseline 均值+1 std”阈值受此故障影响很大。
- **outlier 相机漂移**：baseline rep1/rep3、radial、combo 多次出现 outlier 相机（cam20/21/22）或低约束相机 f_ratio 达 1.6–143,706×、k 达 0.78–87,447，多数不影响 GT 场景指标（outlier 不计分），但说明独立相机内参模型的病态性。
- **LM 求解失败告警**：原始控制台共出现 **132** 条 `Linear solver failure ... dense Cholesky factorization` 警告；按控制台输出流顺序与时间戳近似归属：`ba_global_2x__rep1` 约 102 条（mapping 63.64 s）、`combo__rep2` 17 条、`baseline__rep3` 10 条、`radial__rep1` 3 条，其余 0。归属为近似诊断（C++ stderr / Python stdout 合流顺序），已记录在 `results.json.observations`。它解释了 `ba_global_2x__rep1` 的异常耗时与低 mAA。
- **`incremental_mapping` 改写 run DB 副本**：12/12 次 run DB 文件 SHA-256 在 mapping 前后不同（逻辑表计数不变）；证实每次独立副本策略必要，源 DB 未变。
- **RANSAC 差异**：pristine radial（67,965/139）vs baseline（68,048/144）vs fresh pinhole 校验（68,009/141）；三者在 0.1% 级内点差异，图聚类完全相同（threshold 74/2 scenes/3 outliers/mod 0.474），但并非逐位同 RANSAC 结果。

### 7.3 局限

1. **仅 ETs**（22 图、2 场景 + 3 outliers）；未测 stairs（重复结构、多模型）或完整 Kaggle 隐藏集，不能外推到 stairs/大规模数据。
2. **样本量小**：baseline 3 次、radial 3 次、BA 各 2 次、组合 2 次；无固定/控制随机种子，COLMAP 增量重建与 RANSAC 随机性显著；std 估计本身不稳，样本标准差仅作噪声带近似。
3. **baseline 与 radial 的 RANSAC 实现不完全对称**：baseline 复用现有 DB 的历史验证结果，radial 重新导入后只跑 1 次 RANSAC 并冻结；两视图内点数/非零对数差约 0.1%/5 对，未做多次 RANSAC 平均。虽不足以解释 +21.8 mAA，但属混杂因素。
4. **相机模型只测了 `simple-radial`**（`pinhole` 未测；`opencv` 需共享相机未测）；22 台独立相机（`single_camera=False`）使结论特指当前 `run_local` 配置；未测 `single_camera=True`、固定焦距、关闭 `ba_refine_extra_params`、主点精化、共享内参或先去畸变等更系统对照，因此无法严格分解径向畸变 vs 自由度的贡献。
5. **BA 只测两个迭代上限单变量**（local 25→50、global 50→100），未测 4×、refinement 次数/容差、`ba_refine_principal_point=True`、robust loss/滤波阈值等；不能推断其他 BA 参数无效或更优。
6. **mAA/score 离散且阈值严格**：ETs mAA 全局步长 1.923%，场景内 3.57%/4.17%；小样本均值对单张图是否跨阈值很敏感。指标为 ETs 公开阈值，未做隐藏集/不同阈值敏感性分析。
7. **时间受机器负载/随机分支影响大**（如 `ba_global_2x` 9.26 vs 63.64 s、`ba_local_2x` 9.20 vs 24.17 s），单次耗时不可作为稳定性能估计，只作数量级参考；纯 CPU 单进程顺序执行，未用 GPU（本实验无特征/匹配阶段）。
8. **`metric.score()` 返回元组不包含 mAA/clusterness**：本次通过底层函数精确重算并交叉校验；未来脚本应直接复用该精确评估函数（已内置于 `EXP-023_sfm_camera_ba.py`），不要依赖 verbose 文本解析或臆测返回顺序。

---

## 8. 资源、耗时与清理

| 阶段 / 配置 | 运行次数 | 阶段耗时 s | 单次 mapping s | 说明 |
|---|---:|---:|---|---|
| DB 准备（导入/校验/RANSAC 验证/radial RANSAC） | — | ~0.6 s | — | fresh import 0.165/0.166 s；RANSAC 0.086 s；含在脚本启动段 |
| baseline `simple-pinhole` | 3 | 40.57 | 9.48, 17.03, 13.87 | 均 1 map |
| `camera_simple-radial` | 3 | 57.97 | 20.56, 19.74, 17.46 | 含自适应第 3 次；均 1 map |
| `ba_local_2x` | 2 | 33.50 | 9.20, 24.17 | 均 1 map |
| `ba_global_2x` | 2 | 73.03 | 63.64, 9.26 | 异常慢分支在此 |
| `combo_simple-radial_ba_local_2x` | 2 | 28.46 | 10.80, 17.52 | 均 1 map |
| **总计（脚本）** | **12** | **234.2 s（3.90 min）** | 均值 19.4 s / 合计 232.7 s | 含日志/评分/清理；之后 `--rescore` 约 1.3 s |

- 资源：全流程纯 CPU；`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、mapper `num_threads=4`；每次运行系统 CPU 均值 13.4–22.1%、峰值 26.3–53.5%；进程 CPU 峰值 249.7–406.7%（psutil 累计约 2.5–4.1 核）；进程树 RSS 峰值 562.8–586.4 MB（机器总 RAM 31.1 GB）；无 GPU 使用。
- 清理：脚本结束时自动删除 `runs/`（12 份 DB 副本 + 重建二进制）、`db_build/`、`pristine/`、`probe/` 共 **59 个文件、74,145,426 B（70.7 MiB）**；保留 `EXP-023_tmp/artifacts/<run_id>/{submission_ETs.csv,run_summary.json}`（12×2=24 个）、`eval/`（2 个 GT/阈值 CSV）、`db_preparation.json`（1 个），共 **27 个小文件 ≈ 272 KiB**。探索用临时探针脚本/控制台原始日志已删除（LM 告警计数已存入 results JSON）。
- 完整性：实验前后 `work/featureout/ETs` 的 4 个文件、`data/` 目录文件列表/大小/mtime/sha256 与 `run_local.py` / `third_party/{h5_to_db,database,metric}.py` 的 size/mtime/sha256 全部保持不变（`dir_integrity` 两项 True，`all_source_hashes_equal=True`）。

---

## 9. 产物与复现

产物（`work/experiments/`）：

- `EXP-023_sfm_camera_ba.py`：主实验脚本（分阶段执行 + 精确 metric 评估 + `--rescore` 离线重评分 + 自动分析日志生成）。
- `EXP-023_results.json`：完整结构化结果（环境、预注册、默认参数、输入哈希、DB 准备、12 次运行逐次指标/耗时/资源/map 诊断/相机极端值、聚合、判据、组合决定、异常、清理、来源完整性、评分修正审计）。
- `EXP-023_analysis.log`：最终人类可读日志（环境、预注册、默认参数、输入/DB、逐次运行、聚合、判据、组合、观察、完整性）。
- `EXP-023_tmp/artifacts/`、`EXP-023_tmp/eval/`、`EXP-023_tmp/db_preparation.json`：保留的 submission CSV、逐次摘要与临时评估文件。
- `EXPERIMENT_LOG.md`：追加 EXP-023 一行（状态“已完成，结果待讲解”）。

复现命令（项目根目录 PowerShell；所有 Python 均经 `tools/run_env.ps1`）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
# 完整重跑（约 3.9 分钟，12 次纯 CPU mapping；末尾自动清理大文件）
& tools\run_env.ps1 -W ignore::FutureWarning -u work\experiments\EXP-023_sfm_camera_ba.py
# 仅基于已保留 artifacts/submission_ETs.csv 重算 score/mAA/clusterness（不重跑 COLMAP，约 1 秒）
& tools\run_env.ps1 -W ignore::FutureWarning -u work\experiments\EXP-023_sfm_camera_ba.py --rescore
```

**最终一句话结论**：在固定 ETs 4096 特征/匹配上，**预注册判据达到正结果，且稳健收益来自相机模型 `simple-radial`**（score 37.42→61.94，mAA 23.08→44.87，3 次全部远超 baseline 噪声，clusterness 100%、场景覆盖 19/19）；`ba_local_2x` 仅按均值阈值边缘通过（42.42/26.92，2 次，等同历史正常 baseline，不能确认稳定增益）；`ba_global_2x` 未通过且出现 63.6 s/LM 失败退化；`simple-radial + ba_local_2x` 组合均值 64.91/48.08 但相对单独 `simple-radial` 增量不显著。
