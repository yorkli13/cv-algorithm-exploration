# EXP-030 报告：多重建模型对齐、合并与位姿共识（local model merging / pose consensus）

> 状态：**已完成，结果待讲解**。
> 日期：2026-12-22T08:23:09+00:00 → 2026-12-22T08:24:19+00:00｜项目：`E:\code\cv_practice\projects\imc2025`
> 目的：不依赖外部模型权重，在本地验证一个重建后处理算法：对同一数据集多次 COLMAP 重建的多个 map 用共享图片相机中心估计 Sim(3)（Umeyama + RANSAC）对齐，再对相机中心/旋转做合并与位姿共识，比较 merged 相对单次重建和 best-of-N 单次的覆盖率/位姿精度。
> 边界：纯 CPU（`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、mapper `num_threads=4`、`match_exhaustive` 的 `SiftMatchingOptions.num_threads=4`）；复用现有 `work/featureout/{ETs,stairs}` h5，不跑 GPU 特征/匹配；未提交 Kaggle；未修改核心代码、`learning/notes/`、`learning/PROGRESS.md`、`learning/experiments/INITIAL_REVIEW.md`、`learning/experiments/EXPERIMENT_SESSION.md`、`work/featureout/`、`data/`。

---

## 1. 结论摘要

### 1.1 ETs

- 单次 3 个 attempts（score / mAA / clusterness / 唯一注册(图聚类前) / maps）：
  - run0：score **40.00%**，mAA **25.00%**，clusterness **100.00%**，唯一注册 22/22（提交簇注册 19），maps 1 [22]
  - run1：score **42.42%**，mAA **26.92%**，clusterness **100.00%**，唯一注册 22/22（提交簇注册 19），maps 1 [22]
  - run2：score **40.00%**，mAA **25.00%**，clusterness **100.00%**，唯一注册 22/22（提交簇注册 19），maps 1 [22]
- best-of-N 单次（无 GT 规则：GT-free: select the single attempt maximizing (unique_registered_images_pre_graph, largest_map_size, -run_index)）：run0，score **40.00%** / mAA **25.00%** / clusterness **100.00%** / 唯一注册 22。
- **merged 主策略（median_center_chordal_R）**：score **40.00%** / mAA **25.00%** / clusterness **100.00%** / 唯一注册(图聚类前) **22**（提交簇注册 19，有限位姿行 22）。
- 对齐：3 个 map 中非参考 2 个，RANSAC 接受 **1**、排除 **1**；接受 map 的内点残差（归一化 ref_scale）中位/RMS p50=0.02963 / 0.04069(p90)；未做 RANSAC 的全共享拟合残差中位 p50=0.13668。
- 预注册判据：`positive_literal=False`，分类 **`alignment_valid_no_score_gain`**；merged − best-of-N：score +0.00 pp，mAA +0.00 pp，clusterness +0.00 pp，唯一注册 +0。

### 1.2 stairs

- 单次 3 个 attempts（score / mAA / clusterness / 唯一注册(图聚类前) / maps）：
  - run0：score **0.00%**，mAA **0.00%**，clusterness **50.00%**，唯一注册 28/51（提交簇注册 28），maps 2 [4, 25]
  - run1：score **3.23%**，mAA **1.67%**，clusterness **50.00%**，唯一注册 43/51（提交簇注册 43），maps 2 [3, 43]
  - run2：score **1.10%**，mAA **0.56%**，clusterness **50.00%**，唯一注册 28/51（提交簇注册 28），maps 2 [3, 25]
- best-of-N 单次（无 GT 规则：GT-free: select the single attempt maximizing (unique_registered_images_pre_graph, largest_map_size, -run_index)）：run1，score **3.23%** / mAA **1.67%** / clusterness **50.00%** / 唯一注册 43。
- **merged 主策略（median_center_chordal_R）**：score **0.00%** / mAA **0.00%** / clusterness **50.00%** / 唯一注册(图聚类前) **25**（提交簇注册 25，有限位姿行 25）。
- 对齐：6 个 map 中非参考 5 个，RANSAC 接受 **0**、排除 **5**；接受 map 的内点残差（归一化 ref_scale）中位/RMS p50=— / —(p90)；未做 RANSAC 的全共享拟合残差中位 p50=—。
- 预注册判据：`positive_literal=False`，分类 **`negative`**；merged − best-of-N：score -3.23 pp，mAA -1.67 pp，clusterness +0.00 pp，唯一注册 -18。

**总资源**：总 wall **70.2 s**，mapping 合计 **57.3 s**（6 次），RANSAC 合计 2.43 s，worker RSS 峰值 155.3 MB，父进程 RSS 峰值 114.5 MB；清理临时文件 35 个 / 27.85 MiB；受保护文件前后一致 **True**。

---

## 2. 预注册假设、预测与判据（任何 mapping 之前固定）

- 预注册写入 `EXP-030_tmp/pre_registration.json`，时间 UTC `2026-12-22T08:23:09+00:00`，运行中未修改。

### 2.1 假设与预测
- **H_ETs_expected**：ETs 4096 features, simple-pinhole per-image (same as EXP-023/025/027/028 baseline). Each fresh mapping run likely yields one main map with ~19-22 registered images (pinhole per-image has occasional low-coverage/focal-drift branch in EXP-023/025/027). Expect: shared cameras between attempts ~18-22, RANSAC Sim(3) alignment accepted with small residual (<2% of ref_scale); if all runs register 22/22 then merged coverage gain = 0. Pose consensus (median centers + chordal mean R) may reduce random pose error and slightly change mAA/score, but the dominant pinhole focal bias is systematic across runs, so accuracy gain is not guaranteed. clusterness with auto graph clustering should stay 100%. Prediction: alignment clearly effective; metric likely coverage-neutral, accuracy gain small/uncertain (could be negative).
- **H_stairs_expected**：stairs 2048 features, simple-pinhole per-image. Repeated runs are fragmented into 2-3 maps (sizes like [34,15,4] or [22,4]); maps are mostly mixed across the two GT scenes (EXP-025/027/028). Small maps may share <3 cameras with the reference largest map (excluded), and mixed maps may yield lower inlier fractions/larger normalized residuals than ETs. Merged coverage is a union of aligned maps only, so it can be smaller than the best single attempt's union across all its maps. Auto graph clustering should skip (best modularity ~0.284 < 0.35); merged uses single cluster0 -> clusterness 50%. score/mAA are near zero (discrete 0.556% per threshold). Prediction: RANSAC alignment accepts the large maps but merged score/mAA unchanged or slightly lower; expected classification negative or alignment-valid-no-score-gain, clusterness not worse.
- **zero_noise_note**：COLMAP incremental mapping and RANSAC are stochastic without fixed seed; single threshold hits can change score/mAA in discrete steps (ETs 1.923% global per hit; stairs 0.556%). Each attempt has its own fresh DB + RANSAC + mapping so the attempts are genuine independent reconstructions; conclusions use pre-registered criteria; no extra runs.

### 2.2 算法设计与固定配置
- **inputs**：existing work/featureout/{ETs,stairs} keypoints.h5 / descriptors.h5 / matches.h5 (read-only); no GPU feature extraction or matching.
- **input_configs**：
  - `ETs`：ETs: 4096 features, resize 1024, detection_threshold 0.01, ALIKED+LightGlue(exhaustive), min_matches=15
  - `stairs`：stairs: 2048 features, resize 1024, detection_threshold 0.01, ALIKED+LightGlue(exhaustive), min_matches=15
- **camera_model**：simple-pinhole, single_camera=False (one camera per image everywhere) to isolate the merge algorithm from camera-model tuning.
- **fixed_db**：One fixed DB per dataset in a temp dir for merged scene labels + reference DB stats: COLMAPDatabase.connect -> create_tables -> h5_to_db.add_keypoints(db, feature_dir, images_dir, '', 'simple-pinhole', False) -> add_matches -> commit -> pycolmap.match_exhaustive(db_path, sift_options=SiftMatchingOptions(num_threads=4)); auto graph clustering is computed on this fixed DB.
- **per_run_db**：Each of the 3 attempts independently builds its own fresh DB in its own temp dir from the h5 (same h5_to_db.add_keypoints + add_matches, simple-pinhole per-image), runs its own pycolmap.match_exhaustive(db_path, sift_options=SiftMatchingOptions(num_threads=4)), then pycolmap.incremental_mapping on that DB into its own rec/ dir. Thus every attempt is a fully independent RANSAC + mapping reconstruction (same end-to-end noise protocol as EXP-027 except match_exhaustive uses 4 threads per the local CPU constraint). Nothing about GPU features/matching is recomputed.
- **match_threads_note**：SiftMatchingOptions.num_threads=4 is set for both fixed DB and per-run match_exhaustive (EXP-028 showed default -1 spawns one matcher thread per logical core); this is a local resource constraint choice, not the algorithm variable.
- **mapping_runs**：3 independent pycolmap.incremental_mapping runs per dataset, sequential, one at a time; mapper options = IncrementalPipelineOptions() defaults + {"min_model_size": 3, "max_num_models": 25, "num_threads": 4}.
- **reference_selection**：reference reconstruction = largest map of run 0 (max n_images; tie lower map_order).
- **sim3_alignment**：
  - `min_shared_images`：3
  - `ransac_seed`：20261222
  - `ransac_max_iterations`：1000
  - `exhaustive_triplets_if_comb_le`：1000
  - `noncollinear_sin_min`：0.01
  - `inlier_threshold_rel`：0.05
  - `scale_bounds`：[1e-06, 1000000.0]
  - `ref_scale_definition`：median positive pairwise Euclidean distance between camera centers of the reference map (largest map of run 0)
  - `inlier_threshold_definition`：tau = 0.05 * ref_scale (Euclidean distance after Sim(3) mapping, reference-frame units)
  - `acceptance`：inliers >= 3 AND inlier_fraction >= 0.5 AND finite transform AND 1e-6 <= scale <= 1e6
  - `refit`：after best triplet, refit Umeyama on inliers and update inlier mask, 2 iterations + final refit on final mask
  - `triplet_check`：sin(angle at first vertex) > 0.01 in both source and reference coordinates (non-collinear, no duplicate points); Umeyama finite positive scale
  - `fail_reasons`：["insufficient_shared_images(<3)", "no_valid_triplet_or_model", "inliers_below_3", "inlier_fraction_below_0.5", "invalid_transform_or_scale"]
- **per_image_occurrence**：If an image appears in several aligned maps of the same attempt, use the occurrence from the largest aligned map of that attempt containing it (tie: lower map_order). Each aligned attempt contributes at most one center/rotation per image to the merge.
- **merge_strategies**：
  - `median_center_chordal_R`：MAIN: coordinate-wise median of aligned camera centers across aligned attempts + chordal L2 mean rotation (SVD projection of sum of aligned R onto SO(3)); t = -R c
  - `mean_center_chordal_R`：secondary: arithmetic mean of aligned camera centers + chordal L2 mean rotation; t = -R c
  - `medoid_pose`：secondary: pick aligned attempt occurrence whose center is closest to main median center; use its aligned c and R; t = -R c
- **pose_generation**：t = -R c (inverse of c = -R^T t) so c = -R^T t holds by construction; R orthogonal with det=+1 (validated: max |R^T R - I| < 1e-6 and ||c_back - c|| < 1e-6); no need to reuse raw t.
- **scene_labels**：
  - `ETs`：run_local-consistent auto graph clustering computed on the fixed reference DB (post-RANSAC two_view_geometries; same min_threshold=30, max_threshold=500, min_modularity=0.35). For each merged/aligned pose: cluster = graph_labels.get(image) (None -> outliers, pose kept if present, exactly run_local); no pose -> outliers NaN pose.
  - `stairs`：auto graph clustering on the fixed reference DB is expected to skip (best modularity < 0.35, as in EXP-004b/025/027). If it skips, merged submission assigns every merged-registered image to one merged scene cluster0 (single merged map semantics), unregistered -> outliers NaN. If auto unexpectedly returns labels, the same run_local rule as ETs is applied.
- **best_of_n_rule**：GT-free: select the single attempt maximizing (unique_registered_images_pre_graph, largest_map_size, -run_index)
- **evaluation**：third_party/metric.py full mode {"combo_mode": "harmonic", "inl_cf": 0, "strict_cf": -1, "skip_top_thresholds": 2, "to_dec": 3}; exact mAA/clusterness recomputation from metric.py primitives cross-checked with metric.score() raw score and verbose text; eval CSVs temporarily filtered to EXP-030_tmp/eval (data/ untouched).
- **execution_isolation**：Each mapping run is a fresh child Python process (same interpreter/env, pure CPU 4 threads) so a sporadic COLMAP C++ abort cannot kill the orchestration process. If a worker fails before producing valid output, its partial dir is deleted and the same run index is retried on a fresh copy of the pristine DB, max 2 retries (3 tries total); failures are recorded in results.worker_failures.

### 2.3 预注册判据与分类
- **coverage_gain**：merged unique_registered_images_pre_graph > max single attempt unique_registered_images_pre_graph (which equals best-of-N coverage under BEST_OF_N_RULE; integer >= +1 image)
- **accuracy_gain_vs_bestN**：(merged score > best-of-N score + 0.05 pp) OR (merged mAA > best-of-N mAA + 0.05 pp)
- **stable_accuracy_gain**：(merged score > max single attempt score + 0.05 pp) OR (merged mAA > max single attempt mAA + 0.05 pp)
- **clusterness_not_obviously_worse**：merged clusterness >= best-of-N clusterness - 5.0 pp AND merged clusterness >= max single attempt clusterness - 5.0 pp
- **positive_literal_rule**：clusterness_not_obviously_worse AND (coverage_gain OR stable_accuracy_gain)
- **classification**：positive_accuracy if positive_literal_rule and stable_accuracy_gain; positive_coverage_only if positive_literal_rule and not stable_accuracy_gain (coverage-only gain); alignment_valid_no_score_gain if not positive and no coverage/accuracy gain vs best-of-N and clusterness not worse and alignment_effective (>=1 non-reference map accepted) and merged coverage >= best-of-N coverage; else negative.  Criteria fixed before any mapping; no adjustment and no extra reruns to chase positives.
- **alignment_effective**：at least one non-reference map accepted by the RANSAC Sim(3) acceptance rule

---

## 3. 数据、输入与 DB/重建配置

| 数据集 | 输入配置 | 图像数 | GT 场景 | keypoints | kp/图 min | kp/图 max | stored pairs | total matches | SHA-256（前16） |
|---|---|---|---|---|---|---|---|---|---|
| ETs | ETs: 4096 features, resize 1024, detection_threshold 0.01, ALIKED+LightGlue(exhaustive), min_matches=15 | 22 | {"another_ET": 10, "ET": 9, "outliers": 3} | 89943 | 3927 | 4096 | 157 | 68914 | kp `a5b3f9aca75ede5b…` desc `00fb6835fed564f0…` match `022876f4ae21be7a…` |
| stairs | stairs: 2048 features, resize 1024, detection_threshold 0.01, ALIKED+LightGlue(exhaustive), min_matches=15 | 51 | {"stairs_split_1": 28, "stairs_split_2": 23} | 104448 | 2048 | 2048 | 566 | 37642 | kp `920d736d11fc209a…` desc `2f6ebfb3444dd67d…` match `42cb13809af008e2…` |

- 相机模型/内参：`simple-pinhole`（model 0，params [f, cx, cy]），`single_camera=False` 每图一台相机；所有数据/attempt 相同，用于隔离“多重建对齐合并”这一算法变量，不调相机模型/特征参数。
- 评分：`third_party/metric.py` full 模式 `{"combo_mode": "harmonic", "inl_cf": 0, "strict_cf": -1, "skip_top_thresholds": 2, "to_dec": 3}`；GT/threshold 过滤副本只在 `EXP-030_tmp/eval/`（与 `data/train_labels_{ETs,stairs}.csv`、`train_thresholds_{ETs,stairs}.csv` 字节一致：ETs True/True，stairs True/True）。

### 3.1 固定参考 DB（每数据集一份，仅用于 merged 图聚类标签与参考统计；不参与 per-run 重建）

| 数据集 | DB 相机数 | model 分布 | 被引用相机数 | DB 图像数 | 总 keypoints | 非零匹配对/总匹配 | tvg 非零对/总行, 总内点 | 导入 s | RANSAC s | match threads | 日志 matcher 线程行 | RANSAC 后 DB SHA-256 | 固定 DB 图聚类 auto |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ETs | 22 | {"0": 22} | 22 | 22 | 89943 | 157/68914 | 141/231 pairs, 67994 inliers | 0.17 | 0.172 | 4 | 4 | `39647da78431ae0e…` | graph clustering auto: threshold=74, scenes=2, outliers=3, modularity=0.474 |
| stairs | 51 | {"0": 51} | 51 | 51 | 104448 | 566/37642 | 455/1275 pairs, 29194 inliers | 1.14 | 0.432 | 4 | 4 | `1899e2122e94e949…` | graph clustering auto: best modularity=0.278 < 0.35; keeping COLMAP maps |

- 每个 run 的 worker 进程各自独立从 h5 建新 DB（`h5_to_db.add_keypoints(..., 'simple-pinhole', False)` + `add_matches`），各自运行 `pycolmap.match_exhaustive(db_path, sift_options=SiftMatchingOptions(num_threads=4))`，再在同一个新 DB 上运行 `pycolmap.incremental_mapping`（`min_model_size=3, max_num_models=25, num_threads=4`，其余 `IncrementalPipelineOptions` 默认），输出到自己的 `rec/`；映射后提取结果并立即删除该 run 的 DB/重建目录。因此 3 次 attempt 是完全独立的 RANSAC + mapping 重建（每次独立 DB 副本/输出，含 RANSAC 与 mapping 随机性，与 EXP-027 端到端噪声口径一致；仅把 match_exhaustive 线程限制为 4）。固定参考 DB 只用于 merged 结果的 auto 图聚类标签（ETs）以及对照统计，不参与任何 attempt 的重建。

### 3.2 3 次独立 mapping 运行概况

**ETs**

| 数据集 | run | maps | map 大小 | 混合 map 数 | 唯一注册(图聚类前) | 按 GT 场景注册 | 独立 RANSAC 后 tvg 非零对/总行 (内点) | 最大 map 重叠 | 多 map 重复图数 | 该 run DB 图聚类 auto | LM 失败行 | DB 导入 s | RANSAC s | mapping s | worker wall s | RSS max MB | worker CPU avg% | worker CPU max% | 已清理 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ETs | 0 | 1 | [22] | 1 | 22 | {"ET": 9, "another_ET": 10, "outliers": 3} | 143/231 (68031) | 0 | 0 | enabled=True, best_mod=0.474, thr=74, scenes=2, out=3, mod=0.474 | 61 | 0.18 | 0.18 | 17.24 | 17.61 | 152.8 | 167.7 | 369.1 | 4 / 4.7 MiB |
| ETs | 1 | 1 | [22] | 1 | 22 | {"ET": 9, "another_ET": 10, "outliers": 3} | 140/231 (67975) | 0 | 0 | enabled=True, best_mod=0.474, thr=74, scenes=2, out=3, mod=0.474 | 0 | 0.18 | 0.17 | 8.33 | 8.69 | 151.8 | 132.3 | 352.9 | 4 / 4.7 MiB |
| ETs | 2 | 1 | [22] | 1 | 22 | {"ET": 9, "another_ET": 10, "outliers": 3} | 142/231 (68018) | 0 | 0 | enabled=True, best_mod=0.474, thr=74, scenes=2, out=3, mod=0.474 | 13 | 0.17 | 0.17 | 12.51 | 12.86 | 155.3 | 133.7 | 353.7 | 4 / 4.7 MiB |

ETs 每个 map 细节：

| run | map_order | map_index | 图像数 | points3D | 平均重投影 px | 按 GT 场景计数 | 混合两主场景 | map 相机数 | 非有限位姿图数 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 22 | 7503 | 0.814 | {"another_ET": 10, "ET": 9, "outliers": 3} | 是 | 22 | 0 |
| 1 | 0 | 0 | 22 | 7542 | 0.812 | {"another_ET": 10, "ET": 9, "outliers": 3} | 是 | 22 | 0 |
| 2 | 0 | 0 | 22 | 7539 | 0.808 | {"another_ET": 10, "ET": 9, "outliers": 3} | 是 | 22 | 0 |

**stairs**

| 数据集 | run | maps | map 大小 | 混合 map 数 | 唯一注册(图聚类前) | 按 GT 场景注册 | 独立 RANSAC 后 tvg 非零对/总行 (内点) | 最大 map 重叠 | 多 map 重复图数 | 该 run DB 图聚类 auto | LM 失败行 | DB 导入 s | RANSAC s | mapping s | worker wall s | RSS max MB | worker CPU avg% | worker CPU max% | 已清理 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stairs | 0 | 2 | [4, 25] | 2 | 28 | {"stairs_split_1": 15, "stairs_split_2": 13} | 449/1275 (29028) | 1 | 1 | enabled=False, best_mod=0.286 | 95 | 1.14 | 0.43 | 6.47 | 8.07 | 123.9 | 118.5 | 499.8 | 7 / 3.1 MiB |
| stairs | 1 | 2 | [3, 43] | 2 | 43 | {"stairs_split_1": 22, "stairs_split_2": 21} | 456/1275 (29149) | 3 | 3 | enabled=False, best_mod=0.284 | 0 | 1.14 | 0.43 | 8.33 | 9.94 | 127.0 | 115.8 | 507.5 | 7 / 4.0 MiB |
| stairs | 2 | 2 | [3, 25] | 2 | 28 | {"stairs_split_1": 15, "stairs_split_2": 13} | 454/1275 (29106) | 0 | 0 | enabled=False, best_mod=0.284 | 73 | 1.15 | 0.44 | 4.46 | 6.08 | 121.1 | 126.3 | 497.8 | 7 / 3.1 MiB |

stairs 每个 map 细节：

| run | map_order | map_index | 图像数 | points3D | 平均重投影 px | 按 GT 场景计数 | 混合两主场景 | map 相机数 | 非有限位姿图数 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 4 | 323 | 0.777 | {"stairs_split_1": 2, "stairs_split_2": 2} | 是 | 4 | 0 |
| 0 | 1 | 1 | 25 | 1421 | 1.030 | {"stairs_split_1": 13, "stairs_split_2": 12} | 是 | 25 | 0 |
| 1 | 0 | 0 | 3 | 199 | 1.102 | {"stairs_split_1": 2, "stairs_split_2": 1} | 是 | 3 | 0 |
| 1 | 1 | 1 | 43 | 2915 | 1.043 | {"stairs_split_1": 22, "stairs_split_2": 21} | 是 | 43 | 0 |
| 2 | 0 | 0 | 3 | 66 | 1.111 | {"stairs_split_1": 2, "stairs_split_2": 1} | 是 | 3 | 0 |
| 2 | 1 | 1 | 25 | 1472 | 1.070 | {"stairs_split_1": 13, "stairs_split_2": 12} | 是 | 25 | 0 |

---

## 4. 算法：Sim(3) 对齐、RANSAC 与位姿合并

### 4.1 Sim(3) 估计（Umeyama / Kabsch）
- 对 map M 与参考 map R 的共享图片集合，取相机中心 `c = -R^T t`（世界→相机 R、t）。
- 求 `(s, R, t)` 使 `y_i ≈ s R x_i + t` 最小二乘（源 x = map M 中心，目标 y = 参考 map 中心）：
  - 中心化 `Xc, Yc`，算 `Σ = (1/n) Yc^T Xc` 与 `var_x = (1/n)Σ||Xc_i||²`；
  - SVD `Σ = U D V^T`，`S = diag(1,1,det(U)det(V^T))`，`R = U S V^T ∈ SO(3)`；
  - 尺度 `s = trace(D S) / var_x`（必须有限且 >0），平移 `t = μ_y - s R μ_x`。
- 对齐后的相机：`c' = s R c + t`，旋转 `R' = R_cam R^T`（world→camera 旋转按世界坐标旋转变换），并检验 `R'` 正交。
- 参考尺度 `ref_scale` = 参考 map（run0 最大 map）相机中心两两距离的中位数；归一化残差 = 欧氏距离误差 / ref_scale，因此阈值与不同 map 的任意尺度无关。

### 4.2 RANSAC 过滤错误对应
- 最少共享图 3；内点阈值 `tau = 0.05 × ref_scale`；固定随机种子 `20261222`。
- 采样：若 `C(n,3) <= 1000` 则穷举全部三点组合，否则固定种子随机抽 1000 个不重复三点组。
- 非共线检查：三点在源/目标坐标中 `sin(角) > 0.01` 且无重合点、Umeyama 尺度有限为正；退化三点组跳过并计数。
- 每个三点组拟合 Sim(3)，在全部共享图上算残差，按 `(内点数, -内点SSE)` 取最优；随后在内点上重拟合（2 轮 + 最终重拟合，按 tau 更新内点集）。
- 接受条件：inliers >= 3 AND inlier_fraction >= 0.5 AND finite transform AND 1e-6 <= scale <= 1e6；否则标记 `unaligned` 并记录原因，不参与合并。

### 4.3 合并与位姿共识
- 每张图片在每个 aligned attempt 内只取一个 occurrence：If an image appears in several aligned maps of the same attempt, use the occurrence from the largest aligned map of that attempt containing it (tie: lower map_order). Each aligned attempt contributes at most one center/rotation per image to the merge.
- 主策略 `median_center_chordal_R`：对所有 aligned attempts 的对齐中心取逐坐标中位数（对单一异常 attempt 鲁棒）+ 对齐旋转的弦 L2 均值（`sum(R_j)` SVD 投影回 SO(3)，退化/奇异时回退到中心离中位数最近的 occurrence 旋转）。
- 次策略 `mean_center_chordal_R`：中心改为算术均值（对照异常值鲁棒性）；`medoid_pose`：直接选中心最接近中位数的那个 occurrence 的 c 与 R。
- 位姿生成：由 `c = -R^T t` 反解 `t = -R c`（`R^T R = I`），所以 `c = -R^T t` 由构造精确成立；校验 R 有限、`max|R^T R - I| < 1e-6`、det=+1 且回代 `||-R^T t - c|| < 1e-6`。
- 场景标签规则：
  - **ETs**：run_local-consistent auto graph clustering computed on the fixed reference DB (post-RANSAC two_view_geometries; same min_threshold=30, max_threshold=500, min_modularity=0.35). For each merged/aligned pose: cluster = graph_labels.get(image) (None -> outliers, pose kept if present, exactly run_local); no pose -> outliers NaN pose.
  - **stairs**：auto graph clustering on the fixed reference DB is expected to skip (best modularity < 0.35, as in EXP-004b/025/027). If it skips, merged submission assigns every merged-registered image to one merged scene cluster0 (single merged map semantics), unregistered -> outliers NaN. If auto unexpectedly returns labels, the same run_local rule as ETs is applied.

---

## 5. 实验结果（按数据集）

### 5.1 ETs

#### 5.1.1 参考重建与对齐逐 map 结果

- 参考重建：run0 最大 map（`map_order=0`, `map_index=0`, 22 图，run0 map_sizes=[22]）。`ref_scale=5.84189`，`tau=0.292095`。

| run | map | map_idx | 图数 | 状态 | 原因 | 共享图 | 内点 | 内点率 | 内点中位 rel | 内点RMS rel | 全共享中位 rel | 全共享RMS rel | 无RANSAC中位 rel | 无RANSAC RMS rel | 尺度 s | R 旋转角° | |t|/ref_scale | RANSAC 采样/三点组/退化 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 22 | reference | reference_map_identity | 22 | 22 | 1.000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | — | — | — | reference_identity / trip=0 / degen=0 |
| 1 | 0 | 0 | 22 | accepted | accepted | 22 | 14 | 0.636 | 0.02963 | 0.02978 | 0.03526 | 0.44150 | 0.13668 | 0.41388 | 0.9767 | 5.49 | 0.071 | random_fixed_seed(max 1000 unique triplets) / trip=1000 / degen=0 |
| 2 | 0 | 0 | 22 | unaligned | inlier_fraction_below_0.5 | 22 | 10 | 0.455 | 0.00016 | 0.00018 | 0.50235 | 0.62886 | 0.38272 | 0.51042 | 1.1486 | 0.12 | 0.224 | random_fixed_seed(max 1000 unique triplets) / trip=1000 / degen=0 |

- 说明：“全共享/内点残差”是 RANSAC 重拟合后模型在共享相机中心上的残差；“无 RANSAC”是把全部共享图直接做一次 Umeyama 全共享拟合的残差（对齐前未过滤错误对应的基线）。对齐前两重建各自尺度/坐标独立，残差只能在对齐模型下定义。

| 共享相机残差（rel=误差/ref_scale） | n | p50 | p90 | p95 | max |
|---|---|---|---|---|---|
| RANSAC 内点（接受 map） | 14 | 0.02963 | 0.04069 | 0.04402 | 0.04613 |
| RANSAC 后全共享（含 outlier） | 22 | 0.03526 | 0.79820 | 1.13460 | 1.46266 |
| RANSAC 判为 outlier 的共享图 | 8 | 0.12386 | 1.24269 | 1.35268 | 1.46266 |
| 无 RANSAC 全共享拟合（对齐前基线） | 22 | 0.13668 | 0.65358 | 1.15244 | 1.23378 |

逐 map 的每个共享图片残差保存在 `EXP-030_results.json → datasets[ETs].alignment_summary.per_map_detail[*].per_shared`。

#### 5.1.2 合并覆盖、位姿分散度与策略

- 合并覆盖（图聚类前）：**22** 图；按 GT 场景 {"ET": 9, "another_ET": 10, "outliers": 3}；每图参与的 aligned attempt 数分布 `{"2": 22}`（single-attempt 图 0，multi-attempt 图 22）。
- 各 attempt 对齐后覆盖：{"0": {"n_covered": 22, "by_gt_scene": {"ET": 9, "another_ET": 10, "outliers": 3}}, "1": {"n_covered": 22, "by_gt_scene": {"ET": 9, "another_ET": 10, "outliers": 3}}, "2": {"n_covered": 0, "by_gt_scene": {"ET": 0, "another_ET": 0, "outliers": 0}}}
- 各 attempt 对齐 map 数/大小：{"0": {"n_maps_total": 1, "n_maps_aligned": 1, "aligned_map_orders": [0], "aligned_map_sizes": [22]}, "1": {"n_maps_total": 1, "n_maps_aligned": 1, "aligned_map_orders": [0], "aligned_map_sizes": [22]}, "2": {"n_maps_total": 1, "n_maps_aligned": 0, "aligned_map_orders": [], "aligned_map_sizes": []}}
- multi-attempt 图的对齐中心分散度 RMS/ref_scale：n=22, p50=0.01763, p90=0.39910, p95=0.56730, max=0.73133
- multi-attempt 图的对齐旋转分散度 RMS（°）：n=22, p50=2.7445, p90=7.2464, p95=17.5048, max=26.4983；最大值分散度 RMS：n=22, p50=2.7445, p90=7.2464, p95=17.5048, max=26.4983
- merged 中位数中心相对参考 map 中心的偏差 rel：n=22, p50=0.01763, p90=0.39910, p95=0.56730, max=0.73133
- 旋转弦均值回退次数：0；所有策略校验失败位姿数：0。

合并策略（同一批对齐 map 上比较）：

| 策略 | 唯一覆盖(图前) | 提交簇注册 | 有限位姿行 | score % | mAA % | clusterness % | 提交场景计数 | submission |
|---|---|---|---|---|---|---|---|---|
| median_center_chordal_R | 22 | 19 | 22 | 40.00 | 25.00 | 100.00 | {"outliers": 3, "cluster1": 9, "cluster0": 10} | work/experiments/EXP-030_tmp/artifacts/ETs__merged_median_center_chordal_R_submission.csv |
| mean_center_chordal_R | 22 | 19 | 22 | 40.00 | 25.00 | 100.00 | {"outliers": 3, "cluster1": 9, "cluster0": 10} | work/experiments/EXP-030_tmp/artifacts/ETs__merged_mean_center_chordal_R_submission.csv |
| medoid_pose | 22 | 19 | 22 | 17.54 | 9.62 | 100.00 | {"outliers": 3, "cluster1": 9, "cluster0": 10} | work/experiments/EXP-030_tmp/artifacts/ETs__merged_medoid_pose_submission.csv |

#### 5.1.3 指标对比：每次 attempt vs best-of-N vs merged

| 结果 | 唯一注册(图聚类前) | 提交簇注册 | 有限位姿行 | maps | map 大小 | score % | mAA % | clusterness % | 分场景 mAA / 阈值命中 |
|---|---|---|---|---|---|---|---|---|---|
| single run0 | 22 | 19 | 22 | 1 | [22] | 40.00 | 25.00 | 100.00 | ET→cluster1: 12.50% hits=[3, 3, 4, 5]; another_ET→cluster0: 35.71% hits=[4, 5, 6, 7] |
| single run1 | 22 | 19 | 22 | 1 | [22] | 42.42 | 26.92 | 100.00 | ET→cluster1: 12.50% hits=[3, 3, 4, 5]; another_ET→cluster0: 39.29% hits=[4, 6, 6, 7] |
| single run2 | 22 | 19 | 22 | 1 | [22] | 40.00 | 25.00 | 100.00 | ET→cluster1: 12.50% hits=[3, 3, 4, 5]; another_ET→cluster0: 35.71% hits=[4, 5, 6, 7] |
| best-of-N (run0) | 22 | 19 | 22 | 1 | [22] | 40.00 | 25.00 | 100.00 | ET→cluster1: 12.50% hits=[3, 3, 4, 5]; another_ET→cluster0: 35.71% hits=[4, 5, 6, 7] |
| merged [median_center_chordal_R] | 22 | 19 | 22 | — | — | 40.00 | 25.00 | 100.00 | ET→cluster1: 12.50% hits=[3, 3, 4, 5]; another_ET→cluster0: 35.71% hits=[4, 5, 6, 7] |
| merged [mean_center_chordal_R] | 22 | 19 | 22 | — | — | 40.00 | 25.00 | 100.00 | ET→cluster1: 12.50% hits=[3, 3, 4, 5]; another_ET→cluster0: 35.71% hits=[4, 5, 6, 7] |
| merged [medoid_pose] | 22 | 19 | 22 | — | — | 17.54 | 9.62 | 100.00 | ET→cluster1: 4.17% hits=[3, 3, 3, 4]; another_ET→cluster0: 14.29% hits=[3, 4, 4, 5] |

- 指标交叉校验：single 3/3 一致，merged 3/3 一致（精确重算 score 与 metric.score 差 <1e-6，mAA/clusterness 与 verbose 两位小数一致）。
- 诊断（非无 GT 选择器）：单次最高 score 42.42（run [1]），最高 mAA 26.92（run [1]），最高 clusterness 100.00，最高唯一注册 22。

#### 5.1.4 对齐/合并逐图诊断摘要

- 共 22 张覆盖图，前 12 张示例（完整逐图记录见 `EXP-030_results.json → datasets[ETs].merge_diagnostics.per_image`）：

| image | GT 场景(仅诊断) | k attempts | 参与 run | 中心分散 RMS rel | 旋转分散 RMS° | merged 中位中心 vs 参考 rel | 所选 (run→map_order/index/size) |
|---|---|---|---|---|---|---|---|
| outliers_out_et001.png | outliers | 2 | [0, 1] | 0.73133 | 26.498 | 0.73133 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |
| outliers_out_et003.png | outliers | 2 | [0, 1] | 0.43602 | 18.018 | 0.43602 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |
| outliers_out_et002.png | outliers | 2 | [0, 1] | 0.57421 | 7.746 | 0.57421 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |
| et_et007.png | ET | 2 | [0, 1] | 0.05705 | 1.855 | 0.05705 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |
| et_et003.png | ET | 2 | [0, 1] | 0.00794 | 1.851 | 0.00794 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |
| et_et006.png | ET | 2 | [0, 1] | 0.05131 | 1.856 | 0.05131 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |
| et_et001.png | ET | 2 | [0, 1] | 0.01544 | 1.851 | 0.01544 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |
| et_et004.png | ET | 2 | [0, 1] | 0.02306 | 1.843 | 0.02306 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |
| et_et002.png | ET | 2 | [0, 1] | 0.02145 | 1.851 | 0.02145 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |
| et_et008.png | ET | 2 | [0, 1] | 0.06681 | 1.851 | 0.06681 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |
| et_et005.png | ET | 2 | [0, 1] | 0.05127 | 1.856 | 0.05127 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |
| et_et000.png | ET | 2 | [0, 1] | 0.00902 | 1.853 | 0.00902 | {"0": {"map_order": 0, "map_index": 0, "map_size": 22}, "1": {"map_order": 0, "map_index": 0, "map_size": 22}} |

---

### 5.2 stairs

#### 5.2.1 参考重建与对齐逐 map 结果

- 参考重建：run0 最大 map（`map_order=1`, `map_index=1`, 25 图，run0 map_sizes=[4, 25]）。`ref_scale=1.81368`，`tau=0.0906839`。

| run | map | map_idx | 图数 | 状态 | 原因 | 共享图 | 内点 | 内点率 | 内点中位 rel | 内点RMS rel | 全共享中位 rel | 全共享RMS rel | 无RANSAC中位 rel | 无RANSAC RMS rel | 尺度 s | R 旋转角° | |t|/ref_scale | RANSAC 采样/三点组/退化 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 4 | unaligned | insufficient_shared_images(1<3) | 1 | 0 | 0.000 | — | — | — | — | — | — | — | — | — | None / trip=0 / degen=0 |
| 0 | 1 | 1 | 25 | reference | reference_map_identity | 25 | 25 | 1.000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | — | — | — | reference_identity / trip=0 / degen=0 |
| 1 | 0 | 0 | 3 | unaligned | insufficient_shared_images(0<3) | 0 | 0 | 0.000 | — | — | — | — | — | — | — | — | — | None / trip=0 / degen=0 |
| 1 | 1 | 1 | 43 | unaligned | inlier_fraction_below_0.5 | 25 | 6 | 0.240 | 0.01507 | 0.02105 | 0.58927 | 2.77913 | 0.98875 | 2.40567 | 0.3608 | 7.73 | 0.339 | random_fixed_seed(max 1000 unique triplets) / trip=1000 / degen=25 |
| 2 | 0 | 0 | 3 | unaligned | insufficient_shared_images(0<3) | 0 | 0 | 0.000 | — | — | — | — | — | — | — | — | — | None / trip=0 / degen=0 |
| 2 | 1 | 1 | 25 | unaligned | inlier_fraction_below_0.5 | 24 | 6 | 0.250 | 0.01419 | 0.01673 | 0.81817 | 3.13870 | 1.03376 | 2.44160 | 0.2731 | 27.24 | 0.329 | random_fixed_seed(max 1000 unique triplets) / trip=1000 / degen=13 |

- 说明：“全共享/内点残差”是 RANSAC 重拟合后模型在共享相机中心上的残差；“无 RANSAC”是把全部共享图直接做一次 Umeyama 全共享拟合的残差（对齐前未过滤错误对应的基线）。对齐前两重建各自尺度/坐标独立，残差只能在对齐模型下定义。

| 共享相机残差（rel=误差/ref_scale） | n | p50 | p90 | p95 | max |
|---|---|---|---|---|---|
| RANSAC 内点（接受 map） | 0 | — | — | — | — |
| RANSAC 后全共享（含 outlier） | 0 | — | — | — | — |
| RANSAC 判为 outlier 的共享图 | 0 | — | — | — | — |
| 无 RANSAC 全共享拟合（对齐前基线） | 0 | — | — | — | — |

逐 map 的每个共享图片残差保存在 `EXP-030_results.json → datasets[stairs].alignment_summary.per_map_detail[*].per_shared`。

#### 5.2.2 合并覆盖、位姿分散度与策略

- 合并覆盖（图聚类前）：**25** 图；按 GT 场景 {"stairs_split_1": 13, "stairs_split_2": 12}；每图参与的 aligned attempt 数分布 `{"1": 25}`（single-attempt 图 25，multi-attempt 图 0）。
- 各 attempt 对齐后覆盖：{"0": {"n_covered": 25, "by_gt_scene": {"stairs_split_1": 13, "stairs_split_2": 12}}, "1": {"n_covered": 0, "by_gt_scene": {"stairs_split_1": 0, "stairs_split_2": 0}}, "2": {"n_covered": 0, "by_gt_scene": {"stairs_split_1": 0, "stairs_split_2": 0}}}
- 各 attempt 对齐 map 数/大小：{"0": {"n_maps_total": 2, "n_maps_aligned": 1, "aligned_map_orders": [1], "aligned_map_sizes": [25]}, "1": {"n_maps_total": 2, "n_maps_aligned": 0, "aligned_map_orders": [], "aligned_map_sizes": []}, "2": {"n_maps_total": 2, "n_maps_aligned": 0, "aligned_map_orders": [], "aligned_map_sizes": []}}
- multi-attempt 图的对齐中心分散度 RMS/ref_scale：n=0
- multi-attempt 图的对齐旋转分散度 RMS（°）：n=0；最大值分散度 RMS：n=0
- merged 中位数中心相对参考 map 中心的偏差 rel：n=25, p50=0.00000, p90=0.00000, p95=0.00000, max=0.00000
- 旋转弦均值回退次数：0；所有策略校验失败位姿数：0。

合并策略（同一批对齐 map 上比较）：

| 策略 | 唯一覆盖(图前) | 提交簇注册 | 有限位姿行 | score % | mAA % | clusterness % | 提交场景计数 | submission |
|---|---|---|---|---|---|---|---|---|
| median_center_chordal_R | 25 | 25 | 25 | 0.00 | 0.00 | 50.00 | {"cluster0": 25, "outliers": 26} | work/experiments/EXP-030_tmp/artifacts/stairs__merged_median_center_chordal_R_submission.csv |
| mean_center_chordal_R | 25 | 25 | 25 | 0.00 | 0.00 | 50.00 | {"cluster0": 25, "outliers": 26} | work/experiments/EXP-030_tmp/artifacts/stairs__merged_mean_center_chordal_R_submission.csv |
| medoid_pose | 25 | 25 | 25 | 0.00 | 0.00 | 50.00 | {"cluster0": 25, "outliers": 26} | work/experiments/EXP-030_tmp/artifacts/stairs__merged_medoid_pose_submission.csv |

#### 5.2.3 指标对比：每次 attempt vs best-of-N vs merged

| 结果 | 唯一注册(图聚类前) | 提交簇注册 | 有限位姿行 | maps | map 大小 | score % | mAA % | clusterness % | 分场景 mAA / 阈值命中 |
|---|---|---|---|---|---|---|---|---|---|
| single run0 | 28 | 28 | 28 | 2 | [4, 25] | 0.00 | 0.00 | 50.00 | stairs_split_1→cluster1: 0.00% hits=[3, 3, 3, 3]; stairs_split_2→cluster1: 0.00% hits=[0, 1, 3, 3] |
| single run1 | 43 | 43 | 43 | 2 | [3, 43] | 3.23 | 1.67 | 50.00 | stairs_split_1→cluster1: 2.00% hits=[3, 3, 4, 4]; stairs_split_2→cluster1: 1.25% hits=[3, 3, 3, 4] |
| single run2 | 28 | 28 | 28 | 2 | [3, 25] | 1.10 | 0.56 | 50.00 | stairs_split_1→cluster1: 1.00% hits=[1, 2, 3, 4]; stairs_split_2→cluster1: 0.00% hits=[1, 2, 3, 3] |
| best-of-N (run1) | 43 | 43 | 43 | 2 | [3, 43] | 3.23 | 1.67 | 50.00 | stairs_split_1→cluster1: 2.00% hits=[3, 3, 4, 4]; stairs_split_2→cluster1: 1.25% hits=[3, 3, 3, 4] |
| merged [median_center_chordal_R] | 25 | 25 | 25 | — | — | 0.00 | 0.00 | 50.00 | stairs_split_1→cluster0: 0.00% hits=[3, 3, 3, 3]; stairs_split_2→cluster0: 0.00% hits=[0, 1, 3, 3] |
| merged [mean_center_chordal_R] | 25 | 25 | 25 | — | — | 0.00 | 0.00 | 50.00 | stairs_split_1→cluster0: 0.00% hits=[3, 3, 3, 3]; stairs_split_2→cluster0: 0.00% hits=[0, 1, 3, 3] |
| merged [medoid_pose] | 25 | 25 | 25 | — | — | 0.00 | 0.00 | 50.00 | stairs_split_1→cluster0: 0.00% hits=[3, 3, 3, 3]; stairs_split_2→cluster0: 0.00% hits=[0, 1, 3, 3] |

- 指标交叉校验：single 3/3 一致，merged 3/3 一致（精确重算 score 与 metric.score 差 <1e-6，mAA/clusterness 与 verbose 两位小数一致）。
- 诊断（非无 GT 选择器）：单次最高 score 3.23（run [1]），最高 mAA 1.67（run [1]），最高 clusterness 50.00，最高唯一注册 43。

#### 5.2.4 对齐/合并逐图诊断摘要

- 共 25 张覆盖图，前 12 张示例（完整逐图记录见 `EXP-030_results.json → datasets[stairs].merge_diagnostics.per_image`）：

| image | GT 场景(仅诊断) | k attempts | 参与 run | 中心分散 RMS rel | 旋转分散 RMS° | merged 中位中心 vs 参考 rel | 所选 (run→map_order/index/size) |
|---|---|---|---|---|---|---|---|
| stairs_split_1_1710453963274.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |
| stairs_split_1_1710453947066.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |
| stairs_split_1_1710453985484.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |
| stairs_split_1_1710453901046.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |
| stairs_split_1_1710453704934.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |
| stairs_split_1_1710453675921.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |
| stairs_split_1_1710453606287.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |
| stairs_split_1_1710453990286.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |
| stairs_split_1_1710453663515.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |
| stairs_split_1_1710453626698.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |
| stairs_split_1_1710453643106.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |
| stairs_split_1_1710453612890.png | stairs_split_1 | 1 | [0] | 0.00000 | 0.000 | 0.00000 | {"0": {"map_order": 1, "map_index": 1, "map_size": 25}} |

---

## 6. 预注册判据核对与分类

| 数据集 | merged score/mAA/cluster | bestN score | bestN mAA | bestN cluster | merged 唯一注册 | max single 唯一注册 | Δ merged−bestN (score/mAA/cluster pp) | coverage_gain | accuracy_gain_bestN | stable_accuracy_gain | clusterness_not_worse | alignment_effective | positive_literal | classification |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ETs | 40.00 / 25.00 / 100.00 | 40.0 | 25.0 | 100.0 | 22 | 22 | +0.00 / +0.00 / +0.00 | False | False | False | True | True | False | alignment_valid_no_score_gain |
| stairs | 0.00 / 0.00 / 50.00 | 3.225806451612903 | 1.6666666666666667 | 50.0 | 25 | 43 | -3.23 / -1.67 / +0.00 | False | False | False | True | False | False | negative |

- **ETs**：classification = **alignment_valid_no_score_gain**。预注册字面正结果判据 = **False**；merged−best-of-N 差值：score +0.00 pp、mAA +0.00 pp、clusterness +0.00 pp、唯一注册 +0；merged−单次最高分：score -2.42 pp、mAA -1.92 pp。
  - 对齐证据：非参考 map 2 个，接受 1，排除 1；接受 map 内点残差中位 0.02963、p90 0.04069；未过滤全共享拟合中位 0.13668。
- **stairs**：classification = **negative**。预注册字面正结果判据 = **False**；merged−best-of-N 差值：score -3.23 pp、mAA -1.67 pp、clusterness +0.00 pp、唯一注册 -18；merged−单次最高分：score -3.23 pp、mAA -1.67 pp。
  - 对齐证据：非参考 map 5 个，接受 0，排除 5；接受 map 内点残差中位 —、p90 —；未过滤全共享拟合中位 —。

---

## 7. 资源、清理与完整性

- **总 wall（脚本）**：70.16 s（1.17 min）；**mapping 合计**：57.34 s（6 次：ETs 38.07 s / stairs 19.27 s）；固定 DB 导入 1.31 s + RANSAC 0.60 s；6 次 worker 独立 DB 导入合计 3.94 s、独立 RANSAC 合计 1.82 s（全部 RANSAC 合计 2.426 s）；分析/评估合计 1.67 s。
- **CPU/RSS**：纯 CPU 4 线程；`OMP_NUM_THREADS`/`MKL_NUM_THREADS`=4，mapper `num_threads=4`，`match_exhaustive` 使用 `SiftMatchingOptions.num_threads=4`（固定 DB RANSAC 日志 matcher 线程创建行：ETs 4、stairs 4；每次 worker RANSAC 日志各 4）；worker RSS 峰值 155.3 MB、父进程 RSS 峰值 114.5 MB；worker CPU 均值最高 167.7%、瞬时峰值最高 507.5%；父进程 CPU 平均 8.3%、峰值 500.2%，系统 CPU 峰值 33.7%。
- **清理**：每次 worker 结束立即删除自己的 DB/重建目录，固定参考 DB 在对应数据集 worker 完成后删除；累计删除 **35 文件 / 29205351 B（27.85 MiB）**。保留小产物：12 份 submission CSV、`EXP-030_tmp/eval/`（4 个临时过滤 CSV + eval_info.json）、预注册、before/after 快照、COLMAP 日志（小文本）和结果 JSON/report/log。
- **Worker 异常/重试**：worker 失败 0 次，硬失败 0 次；每个 run 独立子进程 + 独立全新 DB（最多 3 次尝试，详细见 `EXP-030_results.json.worker_failures`）。
- **调用历史**：第 1 次调用在 `prepare_inputs` 的 h5 统计阶段因已关闭的 h5py 句柄取 descriptor dtype 报错退出，尚未建 DB/未做任何 mapping。第 2 次调用完成了 6 次 mapping 并写出结果 JSON，但 (a) 报告生成处 f-string 花括号转义错误；(b) 事后代码审计发现合并位姿生成把 `c=-R^T t` 的逆写成了 `t=-R^T c`（正确应为 `t=-R c`），导致第 2 次的 merged submission 相机中心被额外旋转、merged 指标无效（单次 attempt 指标和对齐中心诊断不受影响）。已修正并加入回代校验 `||-R^T t - c|| < 1e-6`，丢弃第 2 次产物。第 3 次调用（47.6 s）使用“共享固定 pristine DB 复制给 3 次 mapping”的旧输入协议，结果发现 3 次 stairs mapping 逐位相同、ETs 仅差 4e-4（同分支），多重建无差异、merge 只能做恒等对齐，无法检验共识算法；因此在第 4 次调用前 **仅修改输入噪声协议**：每次 attempt 从 h5 独立建新 DB + 独立 match_exhaustive(num_threads=4) + 独立 mapping（即本报告 §2/§3 描述的协议，属于已批准方案中“h5_to_db + match_exhaustive / 独立 DB 副本”的选项），假设、对齐/合并算法、阈值、预注册判据均未改变。第 3 次结果丢弃；本报告与结果来自第 4 次最终调用。预注册文件在各次完整调用开始时、任何 DB/mapping 之前写入。
- **完整性**：实验前后对 `work/featureout/{ETs,stairs}`、`data/`、`run_local.py`、`third_party/{h5_to_db,database,metric}.py`、`learning/notes/`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW.md,EXPERIMENT_SESSION.md,EXPERIMENT_LOG.md}` 及历史 EXP-023/025/026/027/028/029 结果/报告做 size/mtime_ns/SHA-256 快照比较：**all_unchanged = True**（21 个目标）。脚本未修改 `EXPERIMENT_LOG.md`（该表由父会话在实验完成后单独追加 EXP-030 行）。

---

## 8. 讨论、局限与结论（结果待讲解）

### 8.1 观察与解释
- **ETs**：对齐接受 1/2 个非参考 map；merged 覆盖 22 图（best-of-N 单次覆盖 22，单次最高 22）；merged 主策略 score/mAA/clusterness = 40.00% / 25.00% / 100.00%；分类 `alignment_valid_no_score_gain`。
  - 被排除 map 及原因：run2/map0(22图, shared=22, inlier_fraction_below_0.5)
  - 位姿共识强度：multi-attempt 图 22 张，中心分散 RMS/ref_scale p50=0.01763、p90=0.39910；旋转分散 RMS p50=2.7445°、p90=7.2464°。
- **stairs**：对齐接受 0/5 个非参考 map；merged 覆盖 25 图（best-of-N 单次覆盖 43，单次最高 43）；merged 主策略 score/mAA/clusterness = 0.00% / 0.00% / 50.00%；分类 `negative`。
  - 被排除 map 及原因：run0/map0(4图, shared=1, insufficient_shared_images(1<3)); run1/map0(3图, shared=0, insufficient_shared_images(0<3)); run1/map1(43图, shared=25, inlier_fraction_below_0.5); run2/map0(3图, shared=0, insufficient_shared_images(0<3)); run2/map1(25图, shared=24, inlier_fraction_below_0.5)
  - 位姿共识强度：multi-attempt 图 0 张，中心分散 RMS/ref_scale p50=—、p90=—；旋转分散 RMS p50=—°、p90=—°。
- **ETs 观察解释**：3 次独立 attempt 均注册 22/22、1 map，覆盖率没有可合并增量。RANSAC 对 run1→run0 接受（共享 22、内点 14=63.6%，尺度 0.9767、旋转 5.49°、内点中位残差 0.0296 rel；但 8 张共享图残差远超阈值、最大 1.46 rel），对 run2→run0 拒绝（内点 10=45.5% < 0.5 阈值）。主策略 merged 只用 run0+run1 两个对齐 attempt；逐坐标中位数在仅有 2 个 attempt 时退化为两者均值，无法剔除 run1 的 8 张非内点相机，因此部分图中心分散高达 0.40–0.73 rel；但最终阈值命中与 run0 完全相同（score 40.00 / mAA 25.00 / clusterness 100），未超过单次最高分 run1（42.42 / 26.92）；`medoid_pose` 直接选单个 attempt 的旋转/中心，继承了 run1 错位，mAA 降到 9.62%，说明“按中心最近选一个 occurrence”不如 median/mean 中心 + 旋转弦均值稳健。分类为 `alignment_valid_no_score_gain`（对齐成功但无分数收益、覆盖无增益、clusterness 不降）。
- **stairs 观察解释**：3 次独立 attempt 分别注册 28 / 43 / 28 图、均 2 个 map 且全部混合两 GT 场景（clusterness 锁 50%）；run1 最大 map 43 图、唯一注册最高（best-of-N=run1，score 3.23 / mAA 1.67）。以 run0 的 25 图最大 map 为参考，5 个非参考 map 全部被拒：3 个小 map 与参考共享 0–1 图（不足 3）；run1 43 图 map 与 run2 25 图 map 分别共享 25/24 图但 RANSAC 仅 6 个内点（0.24/0.25 < 0.5），全共享残差中位 0.59–0.82 rel，说明混合/弱几何 map 之间相机中心不存在一致的全局 Sim(3)。merged 因此退化为参考 run0 最大 map 的 25 图（score 0 / mAA 0 / clusterness 50），比 best-of-N 少 18 张覆盖、score −3.23 pp / mAA −1.67 pp，分类 `negative`。
- **算法结论（待讲解）**：Umeyama+RANSAC 能正确处理“同场景、高内点率”的 Sim(3) 对齐；但本实验也暴露了仅用相机中心 RANSAC 的边界：(1) 内点率阈值 0.5 会接受“部分对齐”的 map（如 ETs run1 只有 14/22 内点），这些 map 的非内点相机会污染后续合并，而 2 个 attempt 的中位数无法抵抗 1 个坏 attempt；(2) 混合场景/弱约束 map（stairs）无法通过全局 Sim(3) 内点检验，被全部排除后合并覆盖反而低于最佳单次 attempt；(3) 合并策略本身不修正场景混叠，stairs clusterness 仍由结构锁定 50%。

### 8.2 局限
- 每个数据集只有 3 次独立 attempt（RANSAC + mapping 端到端），样本小；COLMAP RANSAC/mapping 无固定种子，单张图跨过 mAA 阈值即可让 score/mAA 跳动离散台阶（ETs 每命中 1.923% 全局，stairs 每命中 0.556% 全局）；因此分类基于预注册判据与对齐残差证据，不追加重跑。
- 3 次 attempt 各自从 h5 建全新 DB + 独立 RANSAC + 独立 mapping，因此方差是端到端方差（含 RANSAC 随机性），与 EXP-027 口径一致；但 3 个样本的均值/方差估计本身噪声大。
- 对齐只使用共享图片的相机中心做 Sim(3)（Umeyama）；旋转来自对齐变换 `R_cam R_M^T` 与弦均值，并未用 3D 点/重投影误差进一步精化，也未做全局 pose graph/BA 联合优化；因此不能修正场景内部系统性形变或建图漂移。
- 合并只纳入与参考 map 共享≥3 图且内点率≥0.5 的已对齐 map；小 map/弱重叠 map 被排除，因此 merged 覆盖率不一定超过单次 attempt 对所有 map 的并集（stairs 尤其可能）。
- stairs 的 auto 图聚类在固定参考 DB 上跳过（modularity < 0.35），merged 统一赋单簇 cluster0：clusterness 被结构锁定 50%，不改变跨场景混叠根因（与 EXP-004b/011/025/027 一致）；对 stairs 的评测没有隐藏标签偏差，报告同时给出逐图/逐场景覆盖。
- 相机模型固定 `simple-pinhole` per-image（隔离算法变量）；pinhole per-image 在 ETs 有偶发低覆盖/焦距漂移分支（EXP-023/025/027），stairs 碎片化与相机病态会引入 map 结构波动；结论不外推到 simple-radial / shared intrinsics。
- 形状/旋转平均仅做主策略/两个对照（median vs mean vs medoid），未穷举其他鲁棒平均（如 Weiszfeld/RANSAC 平均/按内点率加权）；阈值 tau=5%、内点率 0.5 等均为预注册固定值，未调参。

### 8.3 产物与复现
- `work/experiments/EXP-030_multirecon_merge.py`：主脚本（预注册、固定参考 DB + 每 attempt 独立 DB/RANSAC/mapping 的子进程隔离、Sim(3)+RANSAC、合并/评估、完整性/清理、log/report 生成；`--rebuild-log` 可从 results JSON 重建 log/report）。
- `work/experiments/EXP-030_results.json`：完整结构化结果（逐 run map 位姿、逐 map 对齐变换/逐共享图残差、逐图合并诊断、全部指标与判据、资源/完整性/清理）。
- `work/experiments/EXP-030_analysis.log`：人类可读分析日志。
- `work/experiments/EXP-030_report.md`：本报告。
- `work/experiments/EXP-030_tmp/`：小产物（预注册、eval CSV、12 份 submissions、COLMAP 日志、before/after 快照）。

复现命令：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& .\tools\run_env.ps1 -W ignore -u work\experiments\EXP-030_multirecon_merge.py
```

