# EXP-027 报告：相机模型与内参约束策略的端到端验证（ETs 重复对照 + stairs 共享内参探索）

> 状态：**已完成，结果待讲解**。
> 日期：2026-12-22T06:17:03+00:00（UTC）｜项目：`E:\code\cv_practice\projects\imc2025`
> 目的：验证 camera model（`simple-pinhole` vs `simple-radial`）与内参约束策略（per-image `single_camera=False` vs shared `single_camera=True`）是否是稳定的算法增益，而非单次 COLMAP 随机分支。
> 边界：纯 CPU（`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、mapper `num_threads=4`），复用 `work/featureout/{ETs,stairs}` 已有特征/匹配，不跑 GPU；未提交 Kaggle；未修改核心代码、`learning/notes/`、`learning/PROGRESS.md`、`learning/experiments/INITIAL_REVIEW.md`、`learning/experiments/EXPERIMENT_SESSION.md`、`work/featureout/`、`data/`；每次 attempt 使用独立新建临时 DB 与独立输出目录，测完自动清理大文件。

---

## 1. 预注册假设、预期与判据（任何 mapping 运行之前固定）

预注册写入 `EXP-027_tmp/pre_registration.json`，时间 UTC `2026-12-22T06:17:03+00:00`，运行中未修改。

### 1.1 假设与预测

- **H_ETs**：ETs 为真实照片、匹配图稠密。EXP-023/025 中 simple-radial 相对 simple-pinhole 强正（score 61-63 vs 38-42；mAA 42-46 vs 23-27）。预期本次独立重复 3+3 端到端（每次新鲜 DB + 独立 RANSAC + mapping）仍复现：radial 3 次均值 score/mAA 明显高于 pinhole 均值+1std，clusterness/注册不差；pinhole 可能偶发内参发散低分支（如 32.26/19.23）拉高方差，radial 均值约 59-63 / 42-46。
- **H_ETs_null**：若差异由单次 COLMAP 随机分支主导，radial 3 次分布可能与 pinhole 重叠或未超过均值+1std。
- **H_stairs_shared**：stairs 为重复结构、51 图。per-image 独立相机在碎片/小 map 上病态（f/k 发散，patched by EXP-025）。single_camera=True 共享一台相机（pinhole: 51 f -> 1 f；radial: 51 f+51 k -> 1 f+1 k），预期显著减少相机参数异常（病态相机状态接近 0），可能减少 map 碎片化/提高注册稳定性；但 stairs 的核心失败是跨场景混叠（auto 图聚类 mod 0.284<0.35 跳过、clusterness 锁 50%），共享内参不改变 tvg 图结构，score/mAA 可能仍低（预测 mAA 0-3%）。
- **H_stairs_radial**：radial 在 per-image stairs 上 EXP-025 无收益且 k 漂移；shared 约束下 k 只有共享 1 个自由度，病态应大幅减轻，但预期不解决场景混叠；radial 与 pinhole 的 score 差异预计中性/小。
- **zero_noise**：COLMAP 增量重建无固定种子；单次 1-2 张图跨阈值即可改变 score/mAA（stairs mAA 全局步长 0.556%），必须按预注册均值±std 判据，不追加重跑。

### 1.2 实验设计（预注册）

- **输入**：ETs `4096` features / resize 1024 / min_matches 15；stairs `2048` features / resize 1024 / min_matches 15；ALIKED + LightGlue(exhaustive)，复用现有 h5，不重做特征/匹配。
- **DB 准备（每次 attempt 独立）**：每次 attempt 在独立目录新建空 DB：COLMAPDatabase.connect -> create_tables -> add_keypoints(db, feature_dir, images_dir, '', camera_model, single_camera) -> add_matches(db, feature_dir, fname_to_id) -> commit -> pycolmap.match_exhaustive(db_path) (默认参数，等价 run_local.py)。每次 attempt 重新做 RANSAC 验证（RANSAC 随机性计入端到端方差），不复用 pristine DB、不共享 DB/输出目录；mapping 后删除该 attempt 的 DB/重建大文件。
- **Mapper**：pycolmap.IncrementalPipelineOptions() 默认 + run_local.py 覆盖 min_model_size=3, max_num_models=25, num_threads=4；map_selection=overwrite；cluster_mode=auto, min_modularity=0.35, min_threshold=30, max_threshold=500。
- **相机模型/内参约束**：simple-pinhole (model 0, params [f,cx,cy]) 与 simple-radial (model 2, params [f,cx,cy,k], k init 0.1)；h5_to_db 支持 single_camera=True（只创建 1 台相机，所有图共享 camera_id）。
- **ETs 计划**：interleaved order rep1 pinhole, rep1 radial, rep2 pinhole, rep2 radial, rep3 pinhole, rep3 radial (6 attempts).
- **stairs 计划**：core 2 repeats per config (8 attempts), interleaved by repeat in fixed order pinhole_perimage, pinhole_shared, radial_perimage, radial_shared; optional rep3 rule: {"core_repeats_per_stairs_config": 2, "optional_third_rep_condition": "elapsed_since_script_start_after_core_s <= 240 and max(stairs_core mapping_s) <= 30", "if_triggered": "append rep3 for all four stairs configs (interleaved in same fixed order)"}
- **指标口径**：third_party/metric.py full mode {"combo_mode": "harmonic", "inl_cf": 0, "strict_cf": -1, "skip_top_thresholds": 2, "to_dec": 3}; score() 返回 ((score_full, score_a, score_b), scene_dicts) 不含 mAA/clusterness，用 metric.py 底层函数精确重算 mAA/clusterness 并与 metric.score() 原始 score、verbose 文本逐次交叉校验；评估 CSV 临时过滤到 EXP-027_tmp/eval/，不写 data/。
- **相机异常定义**：`{"f_ratio": "final focal / initial focal of that camera in the fresh DB (initial f = 1.2*max(W,H) for pinhole/radial because EXIF focal missing)", "abnormal_camera_state": "non-finite params OR f_ratio < 0.3 OR f_ratio > 1.5 OR (simple-radial and |k| > 1.0) [same thresholds as EXP-025]", "diagnostic_extras": "|log2(f_ratio)| > 1; |k| > 10 (severe); f_ratio < 0.1 or > 10; non-finite count", "image_level": "fraction of registered image appearances (map, image) whose map camera state is abnormal; for shared camera this is 0 or 1 per map, for per-image it is per image camera state", "nonfinite": "any camera state with NaN/Inf params (counted separately)"}`
- **执行隔离与重试（实现层，判据/变量不变）**：Each attempt runs in a fresh child Python process (same interpreter/env, pure CPU, 4 threads) so a sporadic COLMAP C++ abort cannot kill the orchestration process. If a worker exits non-zero (or returns an error record) before producing a valid attempt, that attempt is discarded, its temp dir deleted, and the same config/repeat is rerun on a brand-new DB, max 2 retries (3 tries total); all failure events and retry cleanups are recorded in results.worker_failures/report. Hypotheses, design variables, repeats, and criteria are unchanged; valid attempts are the first successful independent runs.

### 1.3 预注册正结果判据与总体规则

- **ETs**：radial 3-run mean score > pinhole 3-run mean + 1*pinhole_std AND mean mAA > pinhole mean + 1*pinhole_std AND mean clusterness >= pinhole mean - 1*pinhole_std AND mean unique_registered >= pinhole mean - 1*pinhole_std (sample std ddof=1).
- **stairs**：For at least one camera_model m in {simple-pinhole, simple-radial}, comparing shared (single_camera=True) vs per-image baseline (single_camera=False) with same camera model, all three must hold: (R) stable reduction: stable_anomaly_reduction OR stable_fragmentation_reduction, where stable_anomaly_reduction = shared_mean_abnormal_camera_states < per_mean AND shared_mean_frac_abnormal_registered_image_assignments < per_mean AND shared_max_abnormal_camera_states <= per_mean AND shared_max_frac <= per_mean; stable_fragmentation_reduction = shared_mean_map_count < per_mean AND shared_max_map_count <= per_mean; (G) gain = shared_mean unique_registered > per_mean OR shared_mean score > per_mean OR shared_mean mAA > per_mean; (N) not_obviously_worse = shared_mean >= per_mean - 1*per_mean_std for each of score, mAA, clusterness, unique_registered.
- **总体**：ETs and stairs criteria evaluated separately; if randomness dominates or criteria not met, report not met/neutral honestly; no criterion adjustment and no extra reruns to chase a positive result.

---

## 2. 结论摘要

1. **ETs 3+3（端到端，每次新鲜 DB + RANSAC + mapping）**：`simple-pinhole` per-image score **37.39 ± 5.08%** / mAA **23.08 ± 3.85%** / clusterness **100.00 ± 0.00%** / 唯一注册 **20.67 ± 2.31**；`simple-radial` per-image score **58.51 ± 8.20%** / mAA **41.67 ± 8.01%** / clusterness **100.00 ± 0.00%** / 唯一注册 **21.00 ± 1.00**。预注册判据（radial 均值 > pinhole 均值+1std 且 clusterness/注册不差）：**达到（positive，强正）**；radial 均值 − pinhole 均值 = **+21.12 pp score / +18.59 pp mAA**，radial 3/3 次均高于 pinhole 阈值（score > 42.48、mAA > 26.92）。
   - **噪声/低分支**：radial 方差明显大于历史固定 pristine DB 实验（std 8.20 vs 1.05），来自 ETs__ets_radial_perimage__rep1 的低分支 **49.28% / 32.69%**（ET 场景 hits=[0, 0, 0, 0]、scene_mAA=0.0%，ET 相机 f_ratio 明显分两组：`et_et000–004` 约 0.19–0.33（其中 4 台 <0.3）、`et_et005–008` 约 0.33–0.74（0.57/0.74/0.49/0.33），焦距分组形状偏差，类似 EXP-026 Case 3 的 49.28/32.69；`another_ET` 仍 60.71%）；另外两次 radial 为 64.94/48.08 与 61.33/44.23。即使取最差一次 radial（49.28/32.69）仍高于 pinhole 3 次均值+1std（42.48/26.92），说明模型效应不是单次随机分支，但**端到端（含 RANSAC 随机）下 radial 存在偶发低分支，不能保证每次都 60+**。
   - pinhole 低分支来自 ETs__ets_pinhole_perimage__rep2（32.26% / 19.23%，ET 场景 3 张图未注册、场景相机 f_ratio −12.46…19,888）；rep1/rep3 为 42.42/26.92 与 37.50/23.08。pinhole 均值/方差（37.39±5.08 / 23.08±3.85）与 EXP-023（37.42±4.47 / 23.08±3.33）几乎相同，复现了 baseline 的随机故障模式。
   - 对照 EXP-023 历史 3+3（固定 pristine DB / 冻结 RANSAC）：pinhole **37.42 ± 4.47% / 23.08 ± 3.33%**；radial **61.94 ± 1.05% / 44.87 ± 1.11%**。本次 radial 均值低 3.43/3.21 但同属同一强正区间，pinhole 均值几乎逐点复现。
   - 对照 EXP-025 独立 2+2（固定 pristine DB）：radial **60.40 ± 1.33% / 43.27 ± 1.36%**；pinhole **40.00 ± 0.00% / 25.00 ± 0.00%**。合并 EXP-023/025 历史与本次，radial 在 ETs 上 8 次独立运行全部 ≥49.28% score / ≥32.69% mAA；pinhole 8 次中 6 次正常分支 37.50–42.42% / 23.08–26.92%，2 次故障分支 32.26% / 19.23%（EXP-023 rep2 与本次 rep2）。

2. **stairs 四配置（pinhole/radial × per-image/shared；12 次全部有效）**：
   - `stairs_pinhole_perimage`（n=3）：score 0.37 ± 0.63% / mAA 0.19 ± 0.32% / clusterness 50.00 ± 0.00% / 唯一注册 35.00 ± 3.00 / maps 2.33 ± 0.58（各次 map 数 [3.0, 2.0, 2.0]）/ 异常相机 10.67 ± 6.51（异常图像占比均值 0.243）/ f_ratio [0.144, 665823.071] / k [—, —]。
   - `stairs_pinhole_shared`（n=3）：score 2.17 ± 0.00% / mAA 1.11 ± 0.00% / clusterness 50.00 ± 0.00% / 唯一注册 30.33 ± 4.16 / maps 2.33 ± 0.58（各次 map 数 [2.0, 2.0, 3.0]）/ 异常相机 1.00 ± 0.00（异常图像占比均值 0.119）/ f_ratio [0.487, 23.260] / k [—, —]。
   - `stairs_radial_perimage`（n=3）：score 0.37 ± 0.63% / mAA 0.19 ± 0.32% / clusterness 53.33 ± 5.77% / 唯一注册 26.00 ± 2.65 / maps 2.33 ± 0.58（各次 map 数 [3.0, 2.0, 2.0]）/ 异常相机 4.67 ± 0.58（异常图像占比均值 0.161）/ f_ratio [0.107, 183.146] / k [-198.980, 17623.486]。
   - `stairs_radial_shared`（n=3）：score 1.82 ± 0.62% / mAA 0.93 ± 0.32% / clusterness 50.00 ± 0.00% / 唯一注册 27.67 ± 1.15 / maps 2.00 ± 0.00（各次 map 数 [2.0, 2.0, 2.0]）/ 异常相机 1.00 ± 0.00（异常图像占比均值 0.085）/ f_ratio [0.558, 3.501] / k [-4.731, 3.920]。
   - **预注册 stairs 判据**：**any_positive=True**——`simple-radial` shared **positive=True**（异常状态 4.67→1.00、f_ratio 上限 183→3.50、|k| 上限 17,623→4.73，map 数 2.33→2.00、混合 map 2.33→1.67，唯一注册 26.00→27.67，score 0.37→1.82、mAA 0.19→0.93，各项 not_obviously_worse 通过）；`simple-pinhole` shared **positive=False**（异常状态 10.67→1.00、f_ratio 上限 665,823→23.26，score 0.37→2.17、mAA 0.19→1.11，但唯一注册 35.00→30.33 低于 per-image 均值−1std 阈值 32.00，未通过 not_obviously_worse）。
   - **关键机制**：shared 把 stairs 内参自由度从 51 f（pinhole）/ 51 f+51 k（radial）压到每 map 1 个共享相机；6/6 次 shared 运行中**大 map（24–27 图）共享相机均健康**（pinhole f_ratio 0.487–0.607、radial f_ratio 0.558–0.570 且 k≈−0.05），残留的唯一异常相机状态都落在 **2–4 图小 map** 的共享相机上（pinhole f_ratio 15.4–23.3；radial f_ratio 2.28–3.50、k −4.73…+3.92，仍远小于 per-image 的 k 17,623/−199）。**shared 不解决场景混叠**：12 次 stairs 中 11 次所有 map 混合两场景（radial_shared rep2 的 3 图小 map 恰为纯 split_2），图聚类 auto 在 12/12 次均因 best modularity 0.282–0.286 < 0.35 跳过，clusterness 被锁在 50%（radial per-image rep1 的 60% 是两 GT 场景各自匹配不同混合 map 的度量伪影，并非真正分离）。score 绝对值仍 ≤2.17%，说明 stairs 核心瓶颈仍是跨场景混叠。
   - **速度/求解健康**：shared 的 mapping 更快（pinhole 12.19→4.90 s，radial 8.58→3.59 s），LM 线性求解失败告警总计下降（pinhole 541→164 条，radial 211→13 条）。

3. **资源/清理/审计**：最终完整调用总 wall **234.7 s（3.91 min）**，mapping 合计 **212.0 s**（18 次有效 attempt），RSS 峰值 **157.5 MB**；无 GPU、无 Kaggle 提交；最终调用 worker 失败/重试 0 次。**首次调用**在 in-process 模式下于 `stairs_radial_shared rep1` 的 `pycolmap.match_exhaustive` 中发生 COLMAP C++ abort（进程退出，无法被 Python 捕获），其部分产物已丢弃未使用；随后改为每次 attempt 独立子进程隔离 + 新 DB 重试并从头完整重跑（假设/判据/变量不变），最终结果来自第二次完整调用。大临时文件已清理（135 文件，68.05 MiB）；受保护源文件/`work/featureout/`/`data/` 前后快照一致：**True**。
   - **CPU 资源如实说明**：`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、mapper `num_threads=4`，同一时刻仅 1 个 worker；但进程 CPU 采样峰值达 **1087.0%（≈10.9 核，瞬时）**、系统 CPU 峰值 59.2%。峰值来自每次 attempt 的 `pycolmap.match_exhaustive` 默认 SIFT matcher 线程池（COLMAP 日志实测创建 17 个 SIFT CPU matcher 线程；单次 RANSAC 仅 0.17–0.54 s），而 mapper 的 `num_threads=4` 已按约束设置；进程平均 CPU 约 1.1–1.8 核。严格 4 核上限需后续给 `match_exhaustive` 传 `num_threads=4`（`run_local.py` 目前同样用默认值）。

---

## 3. 输入配置、来源与 DB 准备

### 3.1 特征/匹配输入（只读复用）

| 数据集 | 图像/场景 | keypoints | descriptors | matches | SHA-256（前 16 hex） |
|---|---:|---|---|---|---|
| **ETs** | 22 图；scenes={'another_ET': 10, 'ET': 9, 'outliers': 3} | total 89,943（3927–4096/图，dtype ['float32']） | 89,943 ×128（[[4096, 128]]） | stored pairs 157，total 68,914（min 15 / median 53 / max 2681） | kp `a5b3f9aca75ede5b…`、desc `00fb6835fed564f0…`、match `022876f4ae21be7a…` |
| **stairs** | 51 图；scenes={'stairs_split_1': 28, 'stairs_split_2': 23} | total 104,448（2048–2048/图，dtype ['float32']） | 104,448 ×128（[[2048, 128]]） | stored pairs 566，total 37,642（min 15 / median 31 / max 767） | kp `920d736d11fc209a…`、desc `2f6ebfb3444dd67d…`、match `42cb13809af008e2…` |

- 配置来源：ETs 与 EXP-015 Case 4 / EXP-023 / EXP-025 / EXP-026 的 4096 特征一致；stairs 与 EXP-004b / EXP-006 / EXP-025 的 2048 特征一致（ALIKED `max_num_keypoints={4096,2048}, resize=1024, detection_threshold=0.01` + LightGlue ALIKED exhaustive `min_matches=15`）。
- 评估标签：从 `data/train_labels.csv` / `data/train_thresholds.csv` 只读过滤到 `EXP-027_tmp/eval/`；与既有 `data/train_labels_{ETs,stairs}.csv` / `train_thresholds_{ETs,stairs}.csv` 字节相同：ETs gt=True th=True；stairs gt=True th=True（未写 `data/`）。

### 3.2 每次 attempt 的独立 DB 导入与 RANSAC

- 每次 attempt 新建独立 `EXP-027_tmp/runs/<run_id>/colmap.db`（无任何 pristine DB 复用）：`COLMAPDatabase.connect` → `create_tables` → `h5_to_db.add_keypoints(db, feature_dir, images_dir, "", camera_model, single_camera)` → `add_matches` → `commit`；随后 `pycolmap.match_exhaustive(database_path) with default options (same as run_local.py); repeated fresh per attempt`。
- 相机设置：`simple-pinhole` = model 0 `[f, W/2, H/2]`；`simple-radial` = model 2 `[f, W/2, H/2, 0.1]`；`f = 1.2×max(W,H)`（无 EXIF 焦距时）；`single_camera=False` 每图一台相机（ETs 22 / stairs 51 台），`single_camera=True` 全部图共享一台相机（h5_to_db 只在首图创建一台 camera，后续图复用同一 camera_id；stairs 全部 1280×1024 因此一致）。
- Mapper 选项：`IncrementalPipelineOptions()` 默认 + `{'min_model_size': 3, 'max_num_models': 25, 'num_threads': 4}`；图聚类 `auto`（min_modularity=0.35, min_threshold=30, max_threshold=500），`map_selection=overwrite`，与 `run_local.py` 一致。
- **RANSAC/mapping 随机性**：每次 attempt 都重新做 `match_exhaustive`（RANSAC 随机）+ `incremental_mapping`，因此本实验的方差是端到端方差（包含真实 RANSAC 随机性），与 EXP-023/025 使用固定 pristine DB 的对照略有口径差异（历史结果作参照，不混入本实验 3+3 均值）。

| 配置 | DB 相机数（理论） | 实测 DB 相机数（各次） | DB 图像数 | RANSAC 后 tvg 非零对 / 内点（各次） |
|---|---:|---|---:|---|
| `ets_pinhole_perimage` | 22 | [22] | 22 | 141/68006, 144/68052, 141/68005 |
| `ets_radial_perimage` | 22 | [22] | 22 | 142/68012, 143/68028, 144/68064 |
| `stairs_pinhole_perimage` | 51 | [51] | 51 | 453/29158, 455/29188, 456/29157 |
| `stairs_pinhole_shared` | 1 | [1] | 51 | 454/29153, 456/29184, 457/29176 |
| `stairs_radial_perimage` | 51 | [51] | 51 | 455/29129, 456/29170, 456/29120 |
| `stairs_radial_shared` | 1 | [1] | 51 | 455/29125, 458/29203, 454/29105 |

---

## 4. 指标口径与评分校验

- `third_party/metric.py` full 模式：`inl_cf=0, strict_cf=-1, skip_top_thresholds=2, to_dec=3`，harmonic `score = 2·mAA·clusterness/(mAA+clusterness)`（%）。
- `metric.score()` 返回 `((score_full, score_a, score_b), (scene_scores, ...))`，不含 mAA/clusterness；脚本用 `metric.py` 底层函数（`read_csv`/`register_by_Horn`/`mAA_on_cameras`/`get_mAA_score`/`get_clusterness_score`/`fuse_score`）精确重算并与原始返回、verbose 文本逐次交叉校验。
- **校验结果：18/18 次一致**（score 精确差 <1e-6，mAA/clusterness 与 verbose 两位小数一致）。
- 离散台阶：ETs 全局分母 4×[(9−3)+(10−3)]=52 → 单次门槛命中 1.923%，场景步长 ET 4.167% / another_ET 3.571%；stairs 分母 4×[(28−3)+(23−3)]=180 → 单次门槛命中 0.556%，场景步长 1.0% / 1.25%。
- 每次 submission CSV 保存在 `EXP-027_tmp/artifacts/<run_id>_submission.csv`。

---

## 5. ETs 3+3 结果（4096 features, per-image）

### 5.1 逐次结果

| 配置 | rep | score (%) | mAA (%) | clusterness (%) | 唯一注册 | 场景注册 (ET/another/outliers) | maps [大小] | 图聚类 auto | points3D | 重投影 px | f_ratio 范围 | k 范围 | 异常相机 | mapping s | 总 s | RSS MB |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `ets_pinhole_perimage` | 1 | 42.42 | 26.92 | 100.00 | 22/22 | 9/10/3 | 1 [22] | graph clustering auto: threshold=74, scenes=2, outliers=3, modularity=0.474 | 7529 | 0.8140 | [0.407, 1470967.623] | [—, —] | 1 | 20.43 | 20.78 | 151.2 |
| `ets_pinhole_perimage` | 2 | 32.26 | 19.23 | 100.00 | 18/22 | 6/10/2 | 1 [18] | graph clustering auto: threshold=75, scenes=2, outliers=3, modularity=0.474 | 3144 | 0.8883 | [-12.463, 19888.497] | [—, —] | 6 | 7.67 | 7.99 | 130.4 |
| `ets_pinhole_perimage` | 3 | 37.50 | 23.08 | 100.00 | 22/22 | 9/10/3 | 1 [22] | graph clustering auto: threshold=75, scenes=2, outliers=3, modularity=0.474 | 7556 | 0.8090 | [0.434, 4867.402] | [—, —] | 1 | 8.11 | 8.46 | 152.9 |
| `ets_radial_perimage` | 1 | 49.28 | 32.69 | 100.00 | 20/22 | 9/10/1 | 1 [20] | graph clustering auto: threshold=75, scenes=2, outliers=3, modularity=0.474 | 6408 | 1.0665 | [0.189, 0.743] | [-0.202, 0.952] | 4 | 30.36 | 30.71 | 147.0 |
| `ets_radial_perimage` | 2 | 64.94 | 48.08 | 100.00 | 22/22 | 9/10/3 | 1 [22] | graph clustering auto: threshold=74, scenes=2, outliers=3, modularity=0.474 | 7558 | 0.7609 | [0.311, 1.279] | [-0.135, 0.021] | 0 | 31.62 | 31.98 | 157.5 |
| `ets_radial_perimage` | 3 | 61.33 | 44.23 | 100.00 | 21/22 | 9/10/2 | 1 [21] | graph clustering auto: threshold=74, scenes=2, outliers=3, modularity=0.473 | 6690 | 0.7672 | [0.300, 0.870] | [-0.136, 0.021] | 1 | 26.07 | 26.43 | 153.5 |

### 5.2 均值 ± 样本标准差（ddof=1）与历史对照

| 来源 | 配置 | n | score (%) | mAA (%) | clusterness (%) | 唯一注册 | maps |
|---|---|---:|---:|---:|---:|---:|---|
| 本次 EXP-027 | `ets_pinhole_perimage` | 3 | 37.39 ± 5.08 | 23.08 ± 3.85 | 100.00 ± 0.00 | 20.67 ± 2.31 | 1.00 ± 0.00 |
| 本次 EXP-027 | `ets_radial_perimage` | 3 | 58.51 ± 8.20 | 41.67 ± 8.01 | 100.00 ± 0.00 | 21.00 ± 1.00 | 1.00 ± 0.00 |
| 历史 EXP-023（固定 pristine DB） | baseline simple-pinhole | 3 | 37.42 ± 4.47 | 23.08 ± 3.33 | 100.00 ± 0.00 | 20.67 ± 2.31 | 1.00 ± 0.00 |
| 历史 EXP-023（固定 pristine DB） | simple-radial | 3 | 61.94 ± 1.05 | 44.87 ± 1.11 | 100.00 ± 0.00 | 21.33 ± 0.58 | 1.00 ± 0.00 |
| 历史 EXP-025（独立 2+2 合并） | radial | 2 | 60.40 ± 1.33 | 43.27 ± 1.36 | 100.00 ± 0.00 | 22.00 ± 0.00 | — |
| 历史 EXP-025（独立 2+2 合并） | pinhole | 2 | 40.00 ± 0.00 | 25.00 ± 0.00 | 100.00 ± 0.00 | 21.00 ± 0.00 | — |

### 5.3 ETs 预注册判据核对

| 检查项 | pinhole 均值 ± std | 阈值 | radial 均值 | 是否通过 |
|---|---:|---:|---:|---|
| score > pinhole mean+1std | 37.39 ± 5.08 | > 42.48 | 58.51 | ✅ |
| mAA > pinhole mean+1std | 23.08 ± 3.85 | > 26.92 | 41.67 | ✅ |
| clusterness ≥ pinhole mean−1std | 100.00 ± 0.00 | ≥ 100.00 | 100.00 | ✅ |
| 唯一注册 ≥ pinhole mean−1std | 20.67 ± 2.31 | ≥ 18.36 | 21.00 | ✅ |

- **ETs 判定：positive（达到预注册正结果判据）**；radial 均值 − pinhole 均值：score +21.12 pp、mAA +18.59 pp、clusterness +0.00 pp、唯一注册 +0.33；radial 单次超过阈值次数：{'score_runs_above': 3, 'mAA_runs_above': 3}。
- `ets_pinhole_perimage` 逐次：score=[42.42, 32.26, 37.5]，mAA=[26.92, 19.23, 23.08]，clusterness=[100.0, 100.0, 100.0]，唯一注册=[22, 18, 22]；分场景 mAA：
  - rep1：ET→cluster1 hits=[3, 4, 4, 5] scene_mAA=16.67%；another_ET→cluster0 hits=[4, 5, 6, 7] scene_mAA=35.71%；异常相机=1（f_ratio 0.407–1470967.623，k —–—）；LM_fail=58
  - rep2：ET→cluster1 hits=[0, 0, 0, 0] scene_mAA=0.00%；another_ET→cluster0 hits=[4, 5, 6, 7] scene_mAA=35.71%；异常相机=6（f_ratio -12.463–19888.497，k —–—）；LM_fail=0
  - rep3：ET→cluster1 hits=[3, 3, 4, 5] scene_mAA=12.50%；another_ET→cluster0 hits=[4, 4, 6, 7] scene_mAA=32.14%；异常相机=1（f_ratio 0.434–4867.402，k —–—）；LM_fail=0
- `ets_radial_perimage` 逐次：score=[49.28, 64.94, 61.33]，mAA=[32.69, 48.08, 44.23]，clusterness=[100.0, 100.0, 100.0]，唯一注册=[20, 22, 21]；分场景 mAA：
  - rep1：ET→cluster1 hits=[0, 0, 0, 0] scene_mAA=0.00%；another_ET→cluster0 hits=[6, 6, 8, 9] scene_mAA=60.71%；异常相机=4（f_ratio 0.189–0.743，k -0.202–0.952）；LM_fail=1
  - rep2：ET→cluster1 hits=[4, 4, 5, 8] scene_mAA=37.50%；another_ET→cluster0 hits=[6, 6, 7, 9] scene_mAA=57.14%；异常相机=0（f_ratio 0.311–1.279，k -0.135–0.021）；LM_fail=0
  - rep3：ET→cluster1 hits=[4, 4, 5, 7] scene_mAA=33.33%；another_ET→cluster0 hits=[5, 6, 7, 9] scene_mAA=53.57%；异常相机=1（f_ratio 0.300–0.870，k -0.136–0.021）；LM_fail=0

---

## 6. stairs 四配置结果

### 6.1 逐次运行：指标、注册、地图、混合与图聚类

| 配置 | rep | score (%) | mAA (%) | clusterness (%) | 唯一注册 (reg_counter) | 按 GT 场景注册 | maps [大小] | 混合 map 数 | 最大重叠 (重复图) | 图聚类 auto | 3D 点（各 map） | 重投影 px（各 map） |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---|---|---|
| `stairs_pinhole_perimage` | 1 | 0.000 | 0.000 | 50.00 | 35/51 (50) | s1=16, s2=19 | 3 [7, 9, 34] | 3/3 | 8 (13) | graph clustering auto: best modularity=0.284 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.284) | [391, 302, 2772] | [0.959, 1.0, 1.093] |
| `stairs_pinhole_perimage` | 2 | 1.099 | 0.556 | 50.00 | 38/51 (43) | s1=20, s2=18 | 2 [5, 38] | 2/2 | 5 (5) | graph clustering auto: best modularity=0.284 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.284) | [127, 2921] | [0.987, 1.047] |
| `stairs_pinhole_perimage` | 3 | 0.000 | 0.000 | 50.00 | 32/51 (35) | s1=14, s2=18 | 2 [17, 18] | 2/2 | 3 (3) | graph clustering auto: best modularity=0.284 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.284) | [1654, 1172] | [0.96, 1.069] |
| `stairs_pinhole_shared` | 1 | 2.174 | 1.111 | 50.00 | 27/51 (28) | s1=14, s2=13 | 2 [4, 24] | 2/2 | 1 (1) | graph clustering auto: best modularity=0.286 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.286) | [131, 1474] | [0.895, 1.063] |
| `stairs_pinhole_shared` | 2 | 2.174 | 1.111 | 50.00 | 29/51 (29) | s1=15, s2=14 | 2 [3, 26] | 2/2 | 0 (0) | graph clustering auto: best modularity=0.284 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.284) | [56, 1606] | [1.083, 1.066] |
| `stairs_pinhole_shared` | 3 | 2.174 | 1.111 | 50.00 | 35/51 (36) | s1=17, s2=18 | 3 [4, 7, 25] | 3/3 | 1 (1) | graph clustering auto: best modularity=0.284 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.284) | [126, 471, 1591] | [1.009, 1.158, 1.07] |
| `stairs_radial_perimage` | 1 | 0.000 | 0.000 | 60.00 | 28/51 (40) | s1=14, s2=14 | 3 [3, 22, 15] | 3/3 | 12 (12) | graph clustering auto: best modularity=0.284 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.284) | [95, 1393, 1015] | [1.04, 1.1, 0.97] |
| `stairs_radial_perimage` | 2 | 0.000 | 0.000 | 50.00 | 23/51 (23) | s1=9, s2=14 | 2 [3, 20] | 2/2 | 0 (0) | graph clustering auto: best modularity=0.283 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.283) | [470, 1286] | [0.699, 1.047] |
| `stairs_radial_perimage` | 3 | 1.099 | 0.556 | 50.00 | 27/51 (27) | s1=13, s2=14 | 2 [2, 25] | 2/2 | 0 (0) | graph clustering auto: best modularity=0.283 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.283) | [143, 1586] | [1.244, 1.038] |
| `stairs_radial_shared` | 1 | 2.174 | 1.111 | 50.00 | 29/51 (29) | s1=15, s2=14 | 2 [2, 27] | 2/2 | 0 (0) | graph clustering auto: best modularity=0.283 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.283) | [134, 1693] | [1.222, 1.073] |
| `stairs_radial_shared` | 2 | 2.174 | 1.111 | 50.00 | 27/51 (27) | s1=13, s2=14 | 2 [3, 24] | 1/2 | 0 (0) | graph clustering auto: best modularity=0.282 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.282) | [526, 1528] | [1.09, 1.053] |
| `stairs_radial_shared` | 3 | 1.099 | 0.556 | 50.00 | 27/51 (27) | s1=14, s2=13 | 2 [2, 25] | 2/2 | 0 (0) | graph clustering auto: best modularity=0.284 < 0.35; keeping COLMAP maps (enabled=False, best_mod=0.284) | [130, 1532] | [1.099, 1.077] |

### 6.2 逐次运行：相机参数异常、耗时与资源

| 配置 | rep | 相机状态数 | 异常相机 | 异常图像占比 | 非有限 | f_ratio 范围 | k 范围 | f<0.3 / f>1.5 / log2>1 | |k|>1 / |k|>10 | LM_fail 行 | mapping s | db/ransac s | total s | CPU sys avg/max (%) | proc CPU avg/max (%) | RSS max MB |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| `stairs_pinhole_perimage` | 1 | 50 | 11 | 0.220 (11/50) | 0 | [0.2057, 17686.9139] | [—, —] | 2 / 9 / 20 | 0 / 0 | 434 | 12.79 | 1.14/0.17 | 14.36 | 9.9/51.8 | 111.2/965.1 | 127.3 |
| `stairs_pinhole_perimage` | 2 | 43 | 17 | 0.395 (17/43) | 0 | [0.1435, 2895.2170] | [—, —] | 4 / 13 / 23 | 0 / 0 | 89 | 12.62 | 1.14/0.17 | 14.29 | 10.2/58.2 | 114.4/1052.1 | 127.6 |
| `stairs_pinhole_perimage` | 3 | 35 | 4 | 0.114 (4/35) | 0 | [0.2844, 665823.0713] | [—, —] | 1 / 3 / 8 | 0 / 0 | 18 | 11.14 | 1.14/0.17 | 12.54 | 9.6/54.8 | 113.2/1001.9 | 125.7 |
| `stairs_pinhole_shared` | 1 | 2 | 1 | 0.143 (4/28) | 0 | [0.6072, 15.4593] | [—, —] | 0 / 1 / 1 | 0 / 0 | 48 | 4.34 | 0.12/0.17 | 4.75 | 10.8/52.5 | 133.8/957.8 | 123.4 |
| `stairs_pinhole_shared` | 2 | 2 | 1 | 0.103 (3/29) | 0 | [0.6058, 15.3800] | [—, —] | 0 / 1 / 1 | 0 / 0 | 0 | 3.66 | 0.11/0.17 | 4.08 | 10.6/57.3 | 149.2/1023.7 | 124.5 |
| `stairs_pinhole_shared` | 3 | 3 | 1 | 0.111 (4/36) | 0 | [0.4871, 23.2596] | [—, —] | 0 / 1 / 2 | 0 / 0 | 116 | 6.71 | 0.12/0.17 | 7.13 | 11.3/55.3 | 129.2/1058.9 | 122.4 |
| `stairs_radial_perimage` | 1 | 40 | 5 | 0.125 (5/40) | 0 | [0.1667, 183.1455] | [-186.8429, 17623.4863] | 2 / 2 / 12 | 3 / 3 | 67 | 8.97 | 1.14/0.17 | 10.34 | 10.6/58.4 | 119.6/1087.0 | 125.4 |
| `stairs_radial_perimage` | 2 | 23 | 4 | 0.174 (4/23) | 0 | [0.1067, 12.4292] | [-122.7882, 0.5258] | 1 / 3 / 9 | 3 / 1 | 63 | 8.80 | 1.14/0.17 | 10.19 | 11.0/59.2 | 120.3/1080.5 | 120.5 |
| `stairs_radial_perimage` | 3 | 27 | 5 | 0.185 (5/27) | 0 | [0.1438, 17.1272] | [-198.9803, 0.3541] | 3 / 2 / 11 | 2 / 1 | 81 | 7.98 | 1.15/0.17 | 9.43 | 10.0/53.9 | 119.3/928.3 | 122.6 |
| `stairs_radial_shared` | 1 | 2 | 1 | 0.069 (2/29) | 0 | [0.5702, 2.2823] | [-3.6616, -0.0462] | 0 / 1 / 1 | 1 / 0 | 0 | 3.25 | 0.12/0.17 | 3.68 | 14.2/55.2 | 151.0/944.7 | 122.0 |
| `stairs_radial_shared` | 2 | 2 | 1 | 0.111 (3/27) | 0 | [0.5688, 3.5007] | [-0.0496, 3.9199] | 0 / 1 / 1 | 1 / 0 | 0 | 4.02 | 0.12/0.17 | 4.42 | 10.7/57.1 | 144.8/1064.0 | 122.2 |
| `stairs_radial_shared` | 3 | 2 | 1 | 0.074 (2/27) | 0 | [0.5582, 2.5255] | [-4.7313, -0.0535] | 0 / 1 / 1 | 1 / 0 | 13 | 3.52 | 0.12/0.17 | 3.93 | 10.9/52.6 | 141.4/938.1 | 124.5 |

### 6.3 配置汇总（均值 ± 样本标准差 ddof=1）

| 配置 | n | score (%) | mAA (%) | clusterness (%) | 唯一注册 | maps | 混合 map 数 | 异常相机 | 异常图像占比 | f_ratio 全局范围 | k 全局范围 | mapping s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `stairs_pinhole_perimage` | 3 | 0.366 ± 0.634 | 0.185 ± 0.321 | 50.00 ± 0.00 | 35.00 ± 3.00 | 2.33 ± 0.58 | 2.33 ± 0.58 | 10.67 ± 6.51 | 0.243 ± 0.142 | [0.1435, 665823.0713] | [—, —] | 12.19 ± 0.91 |
| `stairs_pinhole_shared` | 3 | 2.174 ± 0.000 | 1.111 ± 0.000 | 50.00 ± 0.00 | 30.33 ± 4.16 | 2.33 ± 0.58 | 2.33 ± 0.58 | 1.00 ± 0.00 | 0.119 ± 0.021 | [0.4871, 23.2596] | [—, —] | 4.90 ± 1.60 |
| `stairs_radial_perimage` | 3 | 0.366 ± 0.634 | 0.185 ± 0.321 | 53.33 ± 5.77 | 26.00 ± 2.65 | 2.33 ± 0.58 | 2.33 ± 0.58 | 4.67 ± 0.58 | 0.161 ± 0.032 | [0.1067, 183.1455] | [-198.9803, 17623.4863] | 8.58 ± 0.53 |
| `stairs_radial_shared` | 3 | 1.816 ± 0.621 | 0.926 ± 0.321 | 50.00 ± 0.00 | 27.67 ± 1.15 | 2.00 ± 0.00 | 1.67 ± 0.58 | 1.00 ± 0.00 | 0.085 ± 0.023 | [0.5582, 3.5007] | [-4.7313, 3.9199] | 3.59 ± 0.39 |

### 6.4 预注册 stairs 判据核对（shared vs 同模型 per-image）

**相机模型 `simple-pinhole`**：
- stable_anomaly_reduction = **True**；stable_fragmentation_reduction = **False**；reduction（任一）= **True**
- gain（唯一注册或 score/mAA 均值提高）= **True**；not_obviously_worse = **False**；positive = **False**；health_only_improvement = **False**
- 均值差（shared − per-image）：`{"score": 1.8076, "mAA": 0.9259, "clusterness": 0.0, "unique_registered_images": -4.6667, "map_count": 0.0, "mixed_map_count": 0.0, "n_abnormal_camera_states": -9.6667, "frac_abnormal_registered_image_assignments": -0.1241}`
- not_obviously_worse 检查：score: shared 2.174 vs per 0.366 (阈值 ≥-0.268, ✅)；mAA: shared 1.111 vs per 0.185 (阈值 ≥-0.136, ✅)；clusterness: shared 50.000 vs per 50.000 (阈值 ≥50.000, ✅)；unique_registered_images: shared 30.333 vs per 35.000 (阈值 ≥32.000, ❌)

**相机模型 `simple-radial`**：
- stable_anomaly_reduction = **True**；stable_fragmentation_reduction = **True**；reduction（任一）= **True**
- gain（唯一注册或 score/mAA 均值提高）= **True**；not_obviously_worse = **True**；positive = **True**；health_only_improvement = **False**
- 均值差（shared − per-image）：`{"score": 1.4493, "mAA": 0.7407, "clusterness": -3.3333, "unique_registered_images": 1.6667, "map_count": -0.3333, "mixed_map_count": -0.6667, "n_abnormal_camera_states": -3.6667, "frac_abnormal_registered_image_assignments": -0.0766}`
- not_obviously_worse 检查：score: shared 1.816 vs per 0.366 (阈值 ≥-0.268, ✅)；mAA: shared 0.926 vs per 0.185 (阈值 ≥-0.136, ✅)；clusterness: shared 50.000 vs per 53.333 (阈值 ≥47.560, ✅)；unique_registered_images: shared 27.667 vs per 26.000 (阈值 ≥23.354, ✅)

### 6.5 相机参数健康度细节（异常位置与量级）

预注册异常定义：任一相机状态非有限 OR `f_ratio < 0.3` OR `f_ratio > 1.5` OR（simple-radial 且 `|k| > 1`）。逐次统计：

| 配置 | rep | 异常相机/相机状态 | 异常图像占比 | f_ratio 极值 | k 极值 | 非有限 | 备注 |
|---|---:|---:|---:|---|---:|---:|---|
| `stairs_pinhole_perimage` | 1 | 11/50 | 0.220 | [0.2057, 17686.9139] | [—, —] | 0 | 异常中小 map(≤5图) 0 个 / 大 map 11 个 |
| `stairs_pinhole_perimage` | 2 | 17/43 | 0.395 | [0.1435, 2895.2170] | [—, —] | 0 | 异常中小 map(≤5图) 5 个 / 大 map 12 个 |
| `stairs_pinhole_perimage` | 3 | 4/35 | 0.114 | [0.2844, 665823.0713] | [—, —] | 0 | 异常中小 map(≤5图) 0 个 / 大 map 4 个 |
| `stairs_pinhole_shared` | 1 | 1/2 | 0.143 | [0.6072, 15.4593] | [—, —] | 0 | map0(4图) f_ratio=15.459；其余 1 个 map 相机健康 |
| `stairs_pinhole_shared` | 2 | 1/2 | 0.103 | [0.6058, 15.3800] | [—, —] | 0 | map0(3图) f_ratio=15.380；其余 1 个 map 相机健康 |
| `stairs_pinhole_shared` | 3 | 1/3 | 0.111 | [0.4871, 23.2596] | [—, —] | 0 | map0(4图) f_ratio=23.260；其余 2 个 map 相机健康 |
| `stairs_radial_perimage` | 1 | 5/40 | 0.125 | [0.1667, 183.1455] | [-186.843, 17623.486] | 0 | 异常中小 map(≤5图) 2 个 / 大 map 3 个 |
| `stairs_radial_perimage` | 2 | 4/23 | 0.174 | [0.1067, 12.4292] | [-122.788, 0.526] | 0 | 异常中小 map(≤5图) 3 个 / 大 map 1 个 |
| `stairs_radial_perimage` | 3 | 5/27 | 0.185 | [0.1438, 17.1272] | [-198.980, 0.354] | 0 | 异常中小 map(≤5图) 2 个 / 大 map 3 个 |
| `stairs_radial_shared` | 1 | 1/2 | 0.069 | [0.5702, 2.2823] | [-3.662, -0.046] | 0 | map0(2图) f_ratio=2.282, k=-3.662；其余 1 个 map 相机健康 |
| `stairs_radial_shared` | 2 | 1/2 | 0.111 | [0.5688, 3.5007] | [-0.050, 3.920] | 0 | map0(3图) f_ratio=3.501, k=3.920；其余 1 个 map 相机健康 |
| `stairs_radial_shared` | 3 | 1/2 | 0.074 | [0.5582, 2.5255] | [-4.731, -0.054] | 0 | map0(2图) f_ratio=2.526, k=-4.731；其余 1 个 map 相机健康 |

- **shared 的收益**：6/6 次 shared 运行只有 1 个异常相机状态（均来自含 2–4 张图的最小 map 的共享相机）；含 24–27 张图的大 map 共享相机全部健康（pinhole f_ratio 0.487–0.607；radial f_ratio 0.558–0.570、k −0.046…−0.054）。异常图像加权占比从 pinhole 0.243±0.142 → 0.119±0.021、radial 0.161±0.032 → 0.085±0.023。
- **shared 的残余问题**：小 map（2–4 图）仍无法充分约束共享相机，pinhole 共享相机 f_ratio 漂到 15.4–23.3；radial 共享相机 f_ratio 2.28–3.50、k −4.73…+3.92（异常，但量级比 per-image 的 k 17,623 / −199 小 3–4 个数量级）。
- **per-image 的量级**：pinhole 单相机 f_ratio 可达 665,823（map0 17 图，rep3）或 17,687（rep1 9 图 map）；radial 单相机 k 达 +17,623.5 / −198.98（3 图小 map）以及 f_ratio 183.1；异常也出现在 20–38 图较大 map 的弱约束相机上（pinhole rep1 11/11 在 34 图 map；rep2 12/17 在 38 图 map）。所有运行无 NaN/Inf（nonfinite=0），但参数数值病态显著。

### 6.6 地图混合、碎片化与图聚类（stairs 为什么 score/clusterness 仍低）

- 12/12 次 stairs 图聚类 auto 均跳过：`best modularity=0.282–0.286 < 0.35; keeping COLMAP maps`，`enabled=False`、`applied=0`；因此提交场景 = COLMAP maps（overwrite），clusterness 由 maps 的场景纯度决定。
- 地图混合：pinhole per-image 3/3 次所有 map 均混合；pinhole shared 3/3 次所有 map 混合；radial per-image 3/3 次所有 map 混合；radial shared 仅 rep2 出现 1 个纯 `stairs_split_2` 的 3 图小 map（mixed 1/2），其余 2 次全混合。混合 map 数均值 pinhole 2.33→2.33、radial 2.33→1.67；总 map 数均值 2.33→2.33（pinhole）、2.33→2.00（radial）。**shared 没有从根本上减少碎片化或场景混叠**（pinhole 仍平均 2.33 maps，radial 仅多一次纯小 map，且图聚类依然跳过）。
- 碎片化/重叠：per-image 大 map 有 5–13 张重复图重叠（pinhole rep1 max overlap 8、13 dup；radial rep1 overlap 12、12 dup）；shared 重叠显著降低（pinhole 1/0/1 张；radial 0/0/0 张），但主要因为 shared 的 map 规模更小/结构更稳定，不代表图连通性改变（tvg 图结构由 RANSAC 决定，不随 BA 改变）。
- **clusterness 60% 的解释**：radial per-image rep1 有 3 个 map [3,22,15] 且 3/3 混合，但 metric 对两个 GT 场景分别 greedy 选了不同 user map（split_1→cluster1 10 图命中 6；split_2→cluster2 15 图命中 9），`clusterness=(6+9)/(10+15)=60%`；这是混合 map 比例不同造成的度量伪影，不是场景分离改善。该次 mAA=0 → score=0。它把 radial per-image clusterness 均值抬到 53.33±5.77；shared radial 为 50.00±0.00，低于均值但仍在 per-image 均值−1std（47.56）之上，故预注册 not_obviously_worse 通过。
- **score/mAA 为何仍极低**：stairs 两场景在所有 main map 中混叠，Horn 相似变换无法同时对齐两段楼梯的相机中心（阈值 0.05–0.5），且 mAA 每个场景每阈值有 `to_dec=3` 的漏检豁免、全局步长 0.556%；即使 shared 让 CAMERA 内参健康并偶尔多命中 3–4 个阈值（mAA 0.56–1.11%），也不改变混合结构。shared radial 3/3 次 score 非零（2.17/2.17/1.10）vs per-image radial 1/3 次（0/0/1.10），方向一致但幅度仅 1–2 个百分点。

### 6.7 跨配置主效应与解读

| 对比（描述性均值差） | score (pp) | mAA (pp) | 唯一注册 | maps | 异常相机 | 异常图像占比 |
|---|---:|---:|---:|---:|---:|---:|
| radial − pinhole @ per-image | 0.00 | 0.00 | -9.00 | 0.00 | -6.00 | -0.082 |
| radial − pinhole @ shared | -0.36 | -0.19 | -2.67 | -0.33 | 0.00 | -0.034 |
| shared − per-image @ pinhole | 1.81 | 0.93 | -4.67 | 0.00 | -9.67 | -0.124 |
| shared − per-image @ radial | 1.45 | 0.74 | 1.67 | -0.33 | -3.67 | -0.077 |

- **相机模型效应**：ETs（真实照片、稠密匹配）上 radial 相对 pinhole +21.12 pp score / +18.59 pp mAA（3+3 端到端），但 radial 有一次 49.28/32.69 低分支，std 8.20；stairs 上 camera model 效应可忽略/偏负（per-image 下两者 score/mAA 均值完全相同 0.37/0.19；shared 下 pinhole 2.17/1.11 vs radial 1.82/0.93，pinhole 略高但差距在噪声/离散台阶内），且 radial per-image 额外引入 k 无界漂移。
- **内参约束效应**：在 stairs 上 single_camera=True 是比换相机模型更有效的杠杆：显著降低异常相机状态数与异常图像占比、压低 f_ratio/k 极值 1–4 个数量级、加快 mapping（约 2–2.5×）并减少 LM 失败；radial shared 同时达到预注册 positive（异常/碎片化/混合下降 + score/mAA/唯一注册小升 + not_worse）；pinhole shared 健康与 score 改善但唯一注册下降超过 1std（35.00→30.33）而未达 positive。内参健康改善不自动转化为 mAA，因为 stairs 的主导失败是场景混叠。

---

## 7. 资源、清理与完整性

- **总 wall（脚本）**：234.72 s（3.91 min）；**mapping 合计**：212.05 s（18 次 attempt，均值 11.78 s/次）；DB 导入合计 8.61 s；RANSAC 合计 2.55 s；评分合计 1.73 s。
- **资源**：纯 CPU；`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、mapper `num_threads=4`；进程 RSS 峰值 157.5 MB；系统 CPU 平均约 10–15%、峰值 59.2%；进程 CPU 峰值 1087.0%（100% = 1 核，瞬时峰值，见下）；无 GPU、无 Kaggle 提交。
- **CPU 峰值说明（如实记录）**：进程 CPU 峰值约 10.9 核来自 `pycolmap.match_exhaustive` 默认 SIFT matcher 线程池（COLMAP 日志创建 17 个 SIFT CPU matcher 线程），不是 mapper；mapper `num_threads=4` 与 OMP/MKL=4 均已设置，单次 RANSAC 仅 0.17–0.54 s，进程平均 CPU 约 1.1–1.8 核。若后续要求严格 ≤4 核，应给 `match_exhaustive` 显式传 `num_threads=4`（本次为与 `run_local.py` 完全一致的默认调用未改）。
- **可选第 3 次重复决策**：{"elapsed_after_core_s": 199.54557639999985, "max_stairs_core_mapping_s": 12.792023599999993, "rule": {"core_repeats_per_stairs_config": 2, "optional_third_rep_condition": "elapsed_since_script_start_after_core_s <= 240 and max(stairs_core mapping_s) <= 30", "if_triggered": "append rep3 for all four stairs configs (interleaved in same fixed order)"}, "run_third_rep": true, "reason": "elapsed <= 240s and max stairs mapping <= 30s"} —— **实际触发并完成全部 4 个 stairs 配置第 3 次重复**（最终每配置 n=3，共 18 次有效 attempt）。
- **Worker 异常与重试审计**：最终完整调用共 0 次 worker 失败/重试（每次 attempt 独立子进程 + 新 DB；有效结果取首次成功运行）；hard_failures=0；详细日志尾部见 `EXP-027_results.json.worker_failures`。
- **首次调用失败与重跑审计（透明记录）**：第一次调用（2026-12-22T06:12:56Z 预注册后开始，in-process 模式）在完成 ETs 6 次与 stairs 3 次（约 110 s）后，于 attempt 10 `stairs__stairs_radial_shared__rep1` 的 `pycolmap.match_exhaustive` 中触发 COLMAP C++ abort（日志停在 `Matching block [1/2, 1/2]` 后 `*** Aborted`，整个 Python 进程退出、无法被 Python try/except 捕获；同一 DB 单独重跑 `match_exhaustive` 成功，属偶发 C++ 终止）。该次调用的所有部分产物未写入最终结果并在最终调用启动时清理；随后为每次 attempt 增加独立子进程隔离与最多 2 次新 DB 重试（假设、变量、重复数与预注册判据均未改变），从头完整重跑得到本报告结果（最终调用 18/18 attempt 一次通过、无重试）。含失败首次调用的总计算约 6–8 分钟，仅最终有效调用 wall 为 234.7 s。
- **清理**：每次 attempt 结束后立即删除其 DB/重建目录（colmap.db、rec/*.bin 等）并统计；合计删除 **135 个文件、71,352,633 B（68.05 MiB）**（含重试失败 attempt 的清理）。保留：`EXP-027_tmp/artifacts/` 每次有效 submission CSV（18 份）、`EXP-027_tmp/eval/` 临时评估 CSV（4 份）、`pre_registration.json`、`source_before.json`、`source_after.json`。
- **完整性**：实验前后对 `work/featureout/{ETs,stairs}`、`data/`、`run_local.py`、`third_party/{h5_to_db,database,metric}.py`、受保护学习文档与历史 EXP-023/025/026 结果文件做 size/mtime_ns/sha256 快照比较：**all_unchanged=True**；各目标明细见 `EXP-027_results.json.integrity`。

---

## 8. 判据结论、建议与局限（结果待讲解）

### 8.1 预注册判据结论

- **ETs**：**达到 positive（强）**。radial 3 次均值 58.51±8.20% / 41.67±8.01% 高于 pinhole 均值+1std 阈值 42.48 / 26.92；clusterness 恒 100%；唯一注册 21.00 vs 20.67 不差；radial 3/3 次单独超过阈值。虽有 1 次 49.28/32.69 低分支使端到端方差大于历史固定 DB 实验，但模型效应仍稳健。
- **stairs**：**达到 positive（任一策略）**（radial shared: True；pinhole shared: False）。shared 内参约束稳定减少相机参数异常（pinhole 10.67→1.00，radial 4.67→1.00；异常图像占比 pinhole 0.243→0.119，radial 0.161→0.085）并显著压低 f_ratio/k 极值；radial shared 同时 map 数 2.33→2.00、混合 map 2.33→1.67、唯一注册 26.00→27.67、score 0.37→1.82/mAA 0.19→0.93，且 not_obviously_worse 全部通过；pinhole shared score 0.37→2.17/mAA 0.19→1.11 且异常大降，但唯一注册均值 35.00→30.33 低于 per-image 均值−1std（32.00），按预注册规则**不算 positive**。stairs 的簇纯度/场景混叠未改善（12/12 图聚类跳过、11/12 全部 map 混合、clusterness 50%），score 绝对值仍 ≤2.17%，应理解为“参数健康度与轻微稳定性改善”，不是 stairs 精度突破。

### 8.2 建议（只建议，未改核心代码）

1. **ETs 类真实照片数据**：保留并可将 `simple-radial` 作为 ETs/真实照片类数据的首选候选（`run_local.py` 已有可选 `--camera-model simple-radial`，默认仍 `simple-pinhole`）。它是本次最稳健的算法增益，但需接受偶发低分支（49.28/32.69，ET 场景焦距分组）；若用于比赛提交可考虑对同配置做多随机种子/多分支选择或缓存+重复重建（本次未做、仅建议）。
2. **stairs 类重复结构/多场景数据**：优先做内参约束而非换 radial。建议后续在 `run_local.py`/h5_to_db 路径新增可选参数（如 `--single-camera` 或 `--intrinsics-policy {per-image,shared}`，默认保持 per-image 不影响当前行为），只在同分辨率数据上启用；同时注意 pinhole shared 会降低唯一注册均值（30.33 vs 35.00），且 shared 的 2–4 图小 map 相机仍会漂移（pinhole f_ratio 15–23；radial k ±4），下一步应与固定/冻结内参（`ba_refine_focal_length=False`/`ba_refine_extra_params=False`）、对 k 加边界/先验、提高 min_model_size 或场景分离联合测试。
3. **不要把 `simple-radial` 设为全数据集默认**：stairs 上 radial 无精度收益且 per-image 引入 k 无界漂移（+17,623 / −199）；共享约束可压住 k 到 ±4.7 但仍未解决混叠。全局默认保持 `simple-pinhole`，radial 作为数据/模型级选项，shared intrinsics 作为后续可选项候选。
4. **工程建议**：若严格限制 CPU 4 核，给 `pycolmap.match_exhaustive` 显式设置 `num_threads=4`（当前与 run_local 默认一致会短暂起 17 个 SIFT matcher 线程，瞬时 CPU 峰值 ~10.9 核）；每次 attempt 独立子进程隔离可防止 COLMAP 偶发 C++ abort 破坏整个实验（本次已实证必要）。

### 8.3 局限

- **样本量/随机性**：ETs n=3+3，stairs 每配置 n=3（预注册核心 2 次 + 条件触发第 3 次）；COLMAP 增量重建与 RANSAC 无固定种子，每次新鲜 DB+RANSAC 将 RANSAC 随机性纳入端到端方差。小样本 std 仅作噪声带近似；stairs pinhole per-image 的 35.00±3.00 注册均值使 shared 的 30.33 恰好跌破 32.00 阈值，若样本更多结论可能变化。
- **指标离散性/度量伪影**：stairs score/mAA 量级低且离散（每门槛 0.556%），单张图跨阈值即改变均值；clusterness 由 auto 图聚类与 best-scene 配对决定，radial per-image rep1 的 60% 为不同混合 map 配对的度量伪影；clusterness 输入 tvg 不随 BA 改变，故 shared 不会改变图结构，只能通过位姿/注册影响 mAA。
- **共享相机实现细节**：`single_camera=True` 在 h5_to_db 中所有图共用同一 camera_id/初始内参（要求同分辨率；ETs 多尺寸未测 shared）；COLMAP 多 map 时每个 Reconstruction 有自己的相机副本，shared 的异常相机状态数天然最多 = map 数（1–3），因此同时报告图片加权异常占比以公平对比。
- **异常阈值是人工诊断阈值**（`f_ratio < 0.3 或 > 1.5 或 |k| > 1`，同 EXP-025），不是 COLMAP 内部失败判据；诊断不改变位姿/提交；`|k| > 1` 对 shared radial 小 map（k 3.9–4.7）判异常，但量级远低于 per-image。LM fail 行数为 stderr 文本近似计数。
- **未测**：固定内参（冻结 f/k）、按场景共享相机、k 正则/边界、主点优化、其他相机模型（pinhole 4 参数、opencv）、其他特征/匹配器、其他数据集/隐藏集；只测 ETs 与 stairs 两个公开训练集，存在对公开集过拟合风险。
- **执行异常**：首次 in-process 调用因 COLMAP `match_exhaustive` 偶发 C++ abort 失败（部分产物丢弃，已改子进程隔离重跑）；最终调用 CPU 瞬时峰值超 4 核（RANSAC 默认线程池，已如实记录）；最终结果为第二次完整调用。

---

## 9. 产物与复现

- `work/experiments/EXP-027_camera_intrinsics_constraints.py`：主实验脚本（预注册、DB 导入/RANSAC/mapping、精确评分、聚合/判据、清理、完整性、日志/报告生成；`--rebuild-log` 可从 results JSON 重建日志）。
- `work/experiments/EXP-027_results.json`：完整结构化结果。
- `work/experiments/EXP-027_analysis.log`：人类可读日志。
- `work/experiments/EXP-027_report.md`：本报告。
- `work/experiments/EXP-027_tmp/`：小产物（submissions、eval CSV、预注册、before/after 快照）。

复现命令：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& .\tools\run_env.ps1 -W ignore -u work\experiments\EXP-027_camera_intrinsics_constraints.py
```

