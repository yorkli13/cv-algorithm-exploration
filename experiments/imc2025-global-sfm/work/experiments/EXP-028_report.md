# EXP-028 报告：shared intrinsics（`--single-camera`）接入 `run_local.py`、ETs/stairs 端到端验证与 CPU 线程调查

> 状态：**已完成，结果待讲解**。
> 日期：2026-12-22T07:15:07+00:00｜项目：`E:\code\cv_practice\projects\imc2025`
> 目的：把 shared intrinsics（`single_camera=True`）作为可选参数接入 `run_local.py`（默认关闭、行为不变），在 ETs（4096）与 stairs（2048）上验证与 `--camera-model` 的组合；调查并验证 `pycolmap.match_exhaustive` 内部线程导致 CPU 瞬时峰值的问题。
> 边界：仅修改 `run_local.py`（新增 `--single-camera` flag 及传参）；未修改 `third_party/*`、`learning/notes/`、`learning/PROGRESS.md`、`learning/experiments/INITIAL_REVIEW.md`、`learning/experiments/EXPERIMENT_SESSION.md`、`work/featureout/`、`data/`；未提交 Kaggle。

---

## 0. 结论摘要

1. **接入完成（最小 diff）**：`run_local.py` 新增 `--single-camera`（`action='store_true'`，默认 `False`）并在 DB 导入处把 `args.single_camera` 传给 `h5_to_db.add_keypoints(..., args.camera_model, args.single_camera)`；diff +9/-1 行，SHA-256 `7225e533e5a0…` → `4244624bcb3f…`（39735→40085 B）。默认不传时 `single_camera=False`、`camera_model='simple-pinhole'`，与改前一致。
2. **功能与回归通过**：单元检查 `True`（19 项 bool）；默认小运行改前/改后结构回归 `True`（normalized 关键日志逐行一致 `True`、0 条 `[cache]`、输出文件集一致 `True`、h5 逐位一致 `True`、total matches 3061/3061、DB 相机 8/8 台 model 0、相机表与非相机表哈希一致 `True/True`）。`--help`、非法 `--camera-model`（6/6 exit 2）、`--single-camera` 与 `--camera-model` 组合解析全部通过。
3. **缓存不受影响且跨配置复用**：feature/match cache key 在 `camera_model × single_camera` 4 组合下逐字符相同、字段中不含 `camera_model`/`single_camera`；ETs 4096 keys 与 EXP-015/026 参考一致（`01d80f3bec1f83d1…` / `f2f633c394a22461…`）。JSON 中 stairs keys 见 §3。所有 16 次端到端 `run_local.py` 运行均 feature+match **HIT**（verify_copy），无 ALIKED/LightGlue 模型加载标记，h5 与静态 `work/featureout` 逐位一致，缓存条目保持 1F/1M。
4. **端到端结果（详见 §4/§5）**：ETs（4096，cache HIT，CPU4，GPU pace 1.0）pinhole per-image 40.00 ± 0.00% / mAA 25.00 ± 0.00%；radial per-image 59.36 ± 5.38% / 42.31 ± 5.44%；radial shared 23.73 ± 0.00% / 13.46 ± 0.00%；pinhole shared 20.69 ± 0.00% / 11.54 ± 0.00%。radial shared 在 ETs 上**明显劣于** radial per-image（ETs 图像有 5 种分辨率，共享相机取首图 360×640/f=768，12/22 张尺寸不匹配 → 22/22 可注册但位姿精度/mAA 显著下降），ETs 判据未通过。stairs 四配置（每配置 n=2）见 §5 表：shared 大幅降低异常相机状态数、pinhole f_ratio 极值与 mapping 耗时，但本集成样本中 shared 唯一注册下降、LM 失败行增多、radial shared 在小 map 上 f/k 漂移更大，stairs 预注册判据未通过（与 EXP-027 非集成 n=3 结果不同，属随机分支/样本差异，如实记录）。
5. **CPU 线程发现与验证**：`pycolmap 3.11.1` 的 `match_exhaustive` 接受 `sift_options=SiftMatchingOptions()`，其中 `num_threads` 默认 `-1`（=逻辑核数 16），实测日志出现 16 条 `Creating SIFT CPU feature matcher`，即使 `OMP/MKL=4` + `mapper.num_threads=4`，该 ~0.08 s 验证步骤仍可让进程 CPU 瞬时达到 **996%**（2 次均值）。传 `num_threads=4` 后 matcher 线程降为 4、CPU 峰值均值降至 **516%**（降 48.2%）、tvg 行数一致（231）、总内点数相对差 0.052%。**注意**：预注册字面要求“非零对计数逐次相同”未满足（默认 141/145 vs 限制 142/141；同配置默认重复本身就在 141–145 波动，属于 RANSAC 随机性；补充探针显示 `set_random_seed(42)` 也不使验证逐对确定），按字面严格判据 False；运行性/安全性判据（线程 4、CPU 下降、tvg 行数一致、内点总数差 ≤2%、集成 wrapper 通过）为 **True**。
6. **预注册判据**：功能回归 **True**；ETs **False**（radial>pinhole 通过，radial shared 不劣于 radial per-image 未通过）；stairs **False**；CPU 线程限制运行性判据 **True** / 字面严格判据 **False**（见 §6）。未达项如实记录，未调整判据或追加刷分运行。
7. **资源与完整性**：默认回归（冷启动含 GPU）GPU 峰值最高 38.0%（<80%）；E2E 缓存 HIT 运行 GPU 峰值最高 4.0%（仅 torch/CUDA 上下文残余，<80%，guard 未触发）；核心阶段 wall 合计约 284.4 s（unit 7.5 s、seed 2.4 s、default 13.5 s、e2e 220.4 s、threads 40.6 s；不含阶段间人工汇总/修复，预注册写入 2026-12-22T07:01:23+00:00）；保护文件/featureout/data 哈希前后一致 **True**；清理临时大文件（实测/估算）约 188 个 / 1059.95 MiB。

---

## 1. 原理与设计

### 1.1 shared intrinsics（`single_camera`）原理
- 默认（`single_camera=False`）：`h5_to_db.add_keypoints` 为每张图调用 `create_camera`，创建 N 台独立相机（N=图像数），每台相机的焦距/畸变在 BA 中独立优化。对于不同真实相机/不同分辨率（ETs）这符合物理；但对于同相机同分辨率多视角（stairs），弱约束的小 map 或碎片 map 上单相机参数会病态漂移（EXP-025/027：f_ratio 上限可达 665,823，radial k 达 +17,623/−199）。
- `single_camera=True`（新参数 `--single-camera`）：`add_keypoints` 只在第一张图创建 **1 台相机**，所有 `images.camera_id` 指向它；COLMAP 在 BA/重建中对各 map 共享这 1 组内参（pinhole 3 参数，radial 4 参数）。它把内参自由度从 N 个压到 1 个，降低病态但仍允许全局焦距/畸变偏移；**不改变特征/匹配/tvg 图**，因此不会解决 stairs 的跨场景混叠。
- 注意：`h5_to_db` 共享相机尺寸/焦距取自 h5 中第一张图；stairs 全部 1280×1024，适合；ETs 有 5 种分辨率（262×450、344×500、300×300、480×640×9、360×640×10），shared 相机在 ETs 上并非物理同相机，仅作为预注册的集成压力测试并如实记录。

### 1.2 `run_local.py` 改动
```diff
--- run_local_before.py
+++ run_local.py
@@ -589,4 +589,11 @@
              "Does not affect feature/match cache keys.",
     )
+    p.add_argument(
+        "--single-camera",
+        action="store_true",
+        help="Share a single COLMAP camera across all images (single_camera=True in "
+             "h5_to_db.add_keypoints; default: False, one camera per image). "
+             "Does not affect feature/match cache keys.",
+    )
     return p.parse_args()
 
@@ -891,5 +898,6 @@
     db = COLMAPDatabase.connect(database_path)
     db.create_tables()
-    fname_to_id = add_keypoints(db, feature_dir, images_dir, "", args.camera_model, False)
+    fname_to_id = add_keypoints(db, feature_dir, images_dir, "", args.camera_model,
+                                args.single_camera)
     add_matches(db, feature_dir, fname_to_id)
     db.commit()
```
- `--single-camera` 为布尔 flag（`action='store_true'`，默认 `False`）；不传时 DB 导入与改前完全一致。`camera_model`/`single_camera` 均只影响 DB/重建，不进入 `_build_feature_key_fields` / `_build_match_key_fields`。

### 1.3 端到端验证设计
- 预注册：`work/experiments/EXP-028_tmp/pre_registration.json`（记录时间 2026-12-22T07:01:23+00:00，在任何 mapping 运行之前写入，未修改）。
- 输入：只读复用 `work/featureout/{ETs(4096),stairs(2048)}` 的 h5；为走真实 `run_local.py --cache-dir` 路径且不重跑 GPU，用 `run_local` 自己的 key 函数与 `_store_cache_entry` 以静态 h5 预置缓存条目（manifest 格式与原缓存一致）。所有 e2e 运行都是 `run_local.py` 子进程、独立 `--workdir`、独立新 DB、`--clean --skip-score`，日志验证 feature/match **HIT**。
- 配置：ETs 4096/resize1024/min_matches15/auto(0.35)/CPU4/pace1.0；stairs 2048 同其余。每组 `run_local.py` 参数：`pinhole_perimage`=不传新 flag（默认路径）；`pinhole_shared`=`--single-camera`；`radial_perimage`=`--camera-model simple-radial`；`radial_shared`=两者组合。
- 运行计划：ETs 核心 rep1 四配置（pinhole_perimage, radial_perimage, radial_shared, pinhole_shared）；stairs 每配置 2 次（rep1+rep2，交错顺序 pinhole_perimage, pinhole_shared, radial_perimage, radial_shared）；可选 ETs rep2 预注册规则触发结果：`{"rule": "after core runs, run ETs rep2 for all 4 configs iff all core runs succeeded AND elapsed_since_e2e_start_s <= 210 AND max core ETs reconstruction_s <= 40", "elapsed_core_s": 163.85138180000104, "max_core_ets_reconstruction_s": 18.2, "all_core_succeeded": true, "run_ets_rep2": true}`。
- 每次运行由父进程监控：系统 CPU、进程树 CPU/RSS（0.1 s 采样）、nvidia-smi GPU 利用率/显存（约 0.4 s 采样），GPU≥80% 连续 3 次则终止；`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`，`--cpu-threads 4`。子进程失败（非零退出/无 submission）时以全新 workdir 最多重试 2 次并记录。
- 评分：复制 submission 到 `EXP-028_tmp/artifacts/`，用 `third_party/metric.py` full 模式（harmonic, inl_cf=0, strict_cf=-1, skip_top_thresholds=2, to_dec=3）评分并用 metric.py 底层函数精确重算 mAA/clusterness 交叉校验；评估 CSV 从 `data/train_labels.csv`/`train_thresholds.csv` 只读过滤到 `EXP-028_tmp/eval/`（不写 `data/`）。
- 相机诊断：直接读取 `run_local` 生成的 DB（初始相机 model/params）与 `colmap_rec_aliked/<map>/`（pycolmap.Reconstruction 最终相机/位姿/points3D/重投影）；`f_ratio = 最终 f / 该 camera_id 初始 f`；异常相机状态定义（沿用 EXP-025/027）：非有限参数 或 `f_ratio<0.3` 或 `f_ratio>1.5` 或（radial 且 `|k|>1.0`）。

## 2. 单元检查与默认回归

### 2.1 单元/接口/缓存 key 检查
- 全部 bool 检查通过：**True**。默认解析改前 vs 改后仅多 `single_camera=False`；`--single-camera`→True；`--camera-model simple-radial --single-camera` 组合正确；非法 `--camera-model` 值 6/6 exit 2；`--help` exit 0 且包含 `--camera-model {simple-pinhole,simple-radial}` 与 `--single-camera`。
- 源码核对 `run_local` 调用：`db, feature_dir, images_dir, "", args.camera_model, args.single_camera`；`detect_aliked`/`match_with_lightglue` 源码哈希不变：`True`。
- 缓存 key（`camera_model × single_camera` 四组合逐字符一致、JSON 字段不含新参数，ETs 4096 与 EXP-015/026 参考一致）：

| 数据集 | feature key（前 16） | match key（前 16） | 4 组合一致 | 字段不含 camera_model/single_camera | 与参考一致 |
|---|---|---|---|---|---|
| ETs | `01d80f3bec1f83d1…` | `f2f633c394a22461…` | True | True | True |
| stairs | `5e3628156b3cf702…` | `20b6544507f39bd2…` | True | True | None |

- `h5_to_db.add_keypoints` DB 导入单元检查（独立临时 DB，并入 matches；检查相机数/模型/参数个数/radial k 初值/图像 camera_id 引用）：

| DB 名称 | 预期相机数 | 实测相机数 | model_ids | 引用相机数 | 参数长度 | k 初值 | keypoints | matches(非零对/总数) | ok |
|---|---:|---:|---|---:|---|---:|---:|---|---|
| `ETs__simple-pinhole__single_False` | 22 | 22 | {'0': 22} | 22 | [3] | None | 89943 | 157/68914 | True |
| `ETs__simple-pinhole__single_True` | 1 | 1 | {'0': 1} | 1 | [3] | None | 89943 | 157/68914 | True |
| `ETs__simple-radial__single_False` | 22 | 22 | {'2': 22} | 22 | [4] | [0.1] | 89943 | 157/68914 | True |
| `ETs__simple-radial__single_True` | 1 | 1 | {'2': 1} | 1 | [4] | [0.1] | 89943 | 157/68914 | True |
| `stairs__simple-pinhole__single_False` | 51 | 51 | {'0': 51} | 51 | [3] | None | 104448 | 566/37642 | True |
| `stairs__simple-pinhole__single_True` | 1 | 1 | {'0': 1} | 1 | [3] | None | 104448 | 566/37642 | True |
| `stairs__simple-radial__single_False` | 51 | 51 | {'2': 51} | 51 | [4] | [0.1] | 104448 | 566/37642 | True |
| `stairs__simple-radial__single_True` | 1 | 1 | {'2': 1} | 1 | [4] | [0.1] | 104448 | 566/37642 | True |

### 2.2 默认回归（不传 `--camera-model`/`--single-camera`/`--cache-dir`）
- 命令：ETs `--num-features 1024 --resize-to 1024 --min-matches 15 --max-images 8 --cluster-mode auto --min-modularity 0.35 --cpu-threads 4 --gpu-pace 1.0 --clean --skip-score`，改前副本（`EXP-028_tmp/run_local_before.py`）vs 改后 `run_local.py`。

| 检查项 | 改前 | 改后 | 一致 |
|---|---|---|---|
| normalized 关键日志行数 / 逐行相等 | 10 | 10 | True |
| `[cache]` 行数 | 0 | 0 | True |
| 输出文件集合（workdir 相对） | 8 | 8 | True |
| `keypoints.h5` SHA-256 | `8d82294e95598e80…` | `8d82294e95598e80…` | True |
| `descriptors.h5` SHA-256 | `0f990ae012af9b0c…` | `0f990ae012af9b0c…` | True |
| `matches.h5` SHA-256 | `0f521e3140a070a5…` | `0f521e3140a070a5…` | True |
| total matches | 3061 | 3061 | True |
| DB 相机数 / model counts | 8 / {'0': 8} | 8 / {'0': 8} | ✅ |
| DB cameras 表哈希一致 | — | — | True |
| DB images/keypoints/matches 表哈希一致 | — | — | True |
| 注册（按 GT 场景）/ maps | {'ET': 5, 'another_ET': 0, 'outliers': 1} / [6] | {'ET': 5, 'another_ET': 0, 'outliers': 1} / [6] | 结构一致 |
| 提交场景计数 | `{'cluster0': 6, 'outliers': 2}` | `{'cluster0': 6, 'outliers': 2}` | True |

- **默认回归结构判据：True**。RANSAC/COLMAP 随机部分（tvg 内点/submission 位姿字节）不作为逐位回归目标（与 EXP-006/026 口径一致）。

## 3. 缓存预置与跨配置复用

- 缓存条目（`EXP-028_tmp/cache`）由只读静态 h5 经 `run_local._store_cache_entry` 生成并 `_validate_cache_entry` 校验有效；所有 e2e 运行复用同一缓存（跨 pinhole/radial × per-image/shared）。

| 数据集 | 静态源 h5 SHA-256（前 16） | cached feature_key | cached match_key | keypoints / matches | 运行后缓存条目数 | 所有 e2e feature/match HIT |
|---|---|---|---|---|---|---|
| ETs | kp `a5b3f9aca75ede5b…` desc `00fb6835fed564f0…` match `022876f4ae21be7a…` | `01d80f3bec1f83d1…` | `f2f633c394a22461…` | 89943 / 68914 | 1 feature + 1 match（条目数不变=True） | True |
| stairs | kp `920d736d11fc209a…` desc `2f6ebfb3444dd67d…` match `42cb13809af008e2…` | `5e3628156b3cf702…` | `20b6544507f39bd2…` | 104448 / 37642 | 1 feature + 1 match（条目数不变=True） | True |

- 跨配置检查：keypoints/matches 内容与 h5 哈希在四配置间一致；`images` 表 `camera_id` 在 per-image（22/51 个引用）与 shared（全部引用 camera 1，1 个引用）之间按设计不同，不纳入跨配置内容不变量。
  - `{"ETs": {"db_keypoints_matches_content_identical_across_configs": true, "db_content_values": [[22, 89943, 231, 68914, 157]], "h5_sha256_identical_across_runs": true, "log_total_matches": [68914], "expected_total_matches": 68914, "expected_keypoints_total": 89943, "images_vs_cameras_used": [[22, 1], [22, 22]], "note": "images.camera_id intentionally differs between per-image and shared (shared all reference camera_id=1), so image rows with camera_id are not used as cross-config invariant; keypoints/matches content and h5 are."}, "stairs": {"db_keypoints_matches_content_identical_across_configs": true, "db_content_values": [[51, 104448, 1275, 37642, 566]], "h5_sha256_identical_across_runs": true, "log_total_matches": [37642], "expected_total_matches": 37642, "expected_keypoints_total": 104448, "images_vs_cameras_used": [[51, 1], [51, 51]], "note": "images.camera_id intentionally differs between per-image and shared (shared all reference camera_id=1), so image rows with camera_id are not used as cross-config invariant; keypoints/matches content and h5 are."}}`

## 4. ETs 端到端结果

### 4.1 逐次结果

| 配置 | rep | score (%) | mAA (%) | clusterness (%) | 唯一注册 | maps [大小] | 混合 map | 异常相机/状态 | f_ratio 范围 | k 范围 | LM 失败行 | mapping (s) | wall (s) | 缓存 F/M | 提交场景 |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|---:|---|---|
| `pinhole_perimage` | 1 | 40.00 | 25.00 | 100.00 | 22/22 | 1 [22] | 1 | 0/22 | [0.315, 1.490] | — | 0 | 10.00 | 13.27 | HIT/HIT | `{'cluster0': 10, 'cluster1': 9, 'outliers': 3}` |
| `radial_perimage` | 1 | 55.56 | 38.46 | 100.00 | 20/22 | 1 [20] | 1 | 1/20 | [0.298, 0.871] | [-0.174, 0.022] | 1 | 18.20 | 21.42 | HIT/HIT | `{'cluster0': 10, 'cluster1': 9, 'outliers': 3}` |
| `radial_shared` | 1 | 23.73 | 13.46 | 100.00 | 22/22 | 1 [22] | 1 | 0/1 | [0.803, 0.803] | [-0.052, -0.052] | 0 | 8.80 | 11.99 | HIT/HIT | `{'cluster0': 10, 'cluster1': 9, 'outliers': 3}` |
| `pinhole_shared` | 1 | 20.69 | 11.54 | 100.00 | 22/22 | 1 [22] | 1 | 0/1 | [0.801, 0.801] | — | 0 | 8.10 | 11.16 | HIT/HIT | `{'cluster0': 10, 'cluster1': 9, 'outliers': 3}` |
| `pinhole_perimage` | 2 | 40.00 | 25.00 | 100.00 | 21/22 | 1 [21] | 1 | 1/21 | [0.698, 3.072] | — | 83 | 15.80 | 19.02 | HIT/HIT | `{'cluster0': 10, 'cluster1': 9, 'outliers': 3}` |
| `radial_perimage` | 2 | 63.16 | 46.15 | 100.00 | 21/22 | 1 [21] | 1 | 0/21 | [0.709, 1.222] | [-0.774, 0.300] | 0 | 10.90 | 14.20 | HIT/HIT | `{'cluster0': 10, 'cluster1': 9, 'outliers': 3}` |
| `radial_shared` | 2 | 23.73 | 13.46 | 100.00 | 22/22 | 1 [22] | 1 | 0/1 | [0.800, 0.800] | [-0.050, -0.050] | 0 | 9.00 | 12.14 | HIT/HIT | `{'cluster0': 10, 'cluster1': 9, 'outliers': 3}` |
| `pinhole_shared` | 2 | 20.69 | 11.54 | 100.00 | 22/22 | 1 [22] | 1 | 0/1 | [0.801, 0.801] | — | 0 | 7.60 | 10.69 | HIT/HIT | `{'cluster0': 10, 'cluster1': 9, 'outliers': 3}` |

- 所有 ETs 运行缓存均为 feature HIT + match HIT（verify_copy 0.07 s / 0.01 s），无 ALIKED/LightGlue 模型加载标记；h5 与静态源逐位一致。
### 4.2 ETs 汇总（均值 ± 样本标准差）

| 配置 | n | score (%) | mAA (%) | clusterness (%) | 唯一注册 | maps [大小] | 混合 map | 异常相机/状态 | 异常图像占比 | DB 相机数/模型 | 全局 f_ratio 范围 | 全局 k 范围 | LM 失败行（总） | mapping (s) |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|---|---|---:|---:|
| `pinhole_perimage` | 2 | 40.00 ± 0.00 | 25.00 ± 0.00 | 100.00 ± 0.00 | 21.50 ± 0.71 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.50 ± 0.71 | 0.024 ± 0.034 | 22 台 {'0': 22} | [0.315, 3.072] | — | 83 | 12.90 ± 4.10 |
| `radial_perimage` | 2 | 59.36 ± 5.38 | 42.31 ± 5.44 | 100.00 ± 0.00 | 20.50 ± 0.71 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.50 ± 0.71 | 0.025 ± 0.035 | 22 台 {'2': 22} | [0.298, 1.222] | [-0.774, 0.300] | 1 | 14.55 ± 5.16 |
| `radial_shared` | 2 | 23.73 ± 0.00 | 13.46 ± 0.00 | 100.00 ± 0.00 | 22.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.000 ± 0.000 | 1 台 {'2': 1} | [0.800, 0.803] | [-0.052, -0.050] | 0 | 8.90 ± 0.14 |
| `pinhole_shared` | 2 | 20.69 ± 0.00 | 11.54 ± 0.00 | 100.00 ± 0.00 | 22.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.000 ± 0.000 | 1 台 {'0': 1} | [0.801, 0.801] | — | 0 | 7.85 ± 0.35 |

### 4.3 ETs 相机/位姿细节与判据
- 逐次分场景 mAA / 命中数：
  - `ETs__pinhole_perimage__rep1`：score 40.00% / mAA 25.00% / clust 100.00%；场景 ET→cluster1 hits=[3, 3, 4, 5] mAA=12.50%；another_ET→cluster0 hits=[4, 5, 6, 7] mAA=35.71%
  - `ETs__radial_perimage__rep1`：score 55.56% / mAA 38.46% / clust 100.00%；场景 ET→cluster1 hits=[3, 3, 4, 5] mAA=12.50%；another_ET→cluster0 hits=[6, 6, 8, 9] mAA=60.71%
  - `ETs__radial_shared__rep1`：score 23.73% / mAA 13.46% / clust 100.00%；场景 ET→cluster1 hits=[2, 3, 4, 5] mAA=12.50%；another_ET→cluster0 hits=[3, 3, 4, 6] mAA=14.29%
  - `ETs__pinhole_shared__rep1`：score 20.69% / mAA 11.54% / clust 100.00%；场景 ET→cluster1 hits=[1, 2, 4, 5] mAA=12.50%；another_ET→cluster0 hits=[3, 3, 4, 5] mAA=10.71%
  - `ETs__pinhole_perimage__rep2`：score 40.00% / mAA 25.00% / clust 100.00%；场景 ET→cluster1 hits=[3, 3, 4, 5] mAA=12.50%；another_ET→cluster0 hits=[4, 5, 6, 7] mAA=35.71%
  - `ETs__radial_perimage__rep2`：score 63.16% / mAA 46.15% / clust 100.00%；场景 ET→cluster1 hits=[3, 4, 5, 8] mAA=33.33%；another_ET→cluster0 hits=[6, 6, 7, 9] mAA=57.14%
  - `ETs__radial_shared__rep2`：score 23.73% / mAA 13.46% / clust 100.00%；场景 ET→cluster1 hits=[2, 3, 4, 5] mAA=12.50%；another_ET→cluster0 hits=[3, 3, 4, 6] mAA=14.29%
  - `ETs__pinhole_shared__rep2`：score 20.69% / mAA 11.54% / clust 100.00%；场景 ET→cluster1 hits=[1, 2, 4, 5] mAA=12.50%；another_ET→cluster0 hits=[3, 3, 4, 5] mAA=10.71%
- ETs shared 相机实际 DB 尺寸/参数（第一个 image 的尺寸；与其余图像尺寸不一致数量）：`{"db_camera_width_height": [360, 640], "db_camera_params": [768.0, 180.0, 320.0, 0.1], "first_image_name": "another_et_another_et001.png", "first_image_size": [360, 640], "images_with_size_mismatch_vs_shared_camera": 12, "distinct_image_sizes": [[262, 450], [300, 300], [344, 500], [360, 640], [480, 640]]}`。这是 shared intrinsics 在 ETs 多分辨率数据上的固有限制，不是接入问题。
- 判据（§预注册）：`radial_vs_pinhole=True`（radial−pinhole：score 19.36 pp，mAA 17.31 pp）；`radial_shared_vs_radial_perimage=False`（shared−perimage：score -35.63 pp，mAA -28.85 pp，clusterness 100.00 vs 100.00，唯一注册 22.00 vs 20.50；容忍阈值 ±5 pp / ±1 图）；**ETs 判据=False**。

## 5. stairs 端到端结果

### 5.1 逐次结果：指标/注册/地图/混合/场景

| 配置 | rep | score (%) | mAA (%) | clusterness (%) | 唯一注册 (按GT场景) | maps [大小] | 混合 map 数 | 图聚类 auto | 3D 点（各 map） | 重投影 px（各 map） | 提交场景 |
|---|---:|---:|---:|---:|---|---|---:|---|---|---|---|
| `pinhole_perimage` | 1 | 2.174 | 1.111 | 50.00 | 43/51 (stairs_split_1=21, stairs_split_2=22) | 2 [43, 4] | 2 | skipped best_mod=0.282<0.35 | [3334, 162] | [1.03, 0.923] | `{'cluster1': 43, 'outliers': 8}` |
| `pinhole_shared` | 1 | 1.099 | 0.556 | 50.00 | 45/51 (stairs_split_1=23, stairs_split_2=22) | 2 [26, 25] | 2 | skipped best_mod=0.284<0.35 | [2507, 1526] | [1.046, 1.063] | `{'cluster0': 20, 'cluster1': 25, 'outliers': 6}` |
| `radial_perimage` | 1 | 0.000 | 0.000 | 50.00 | 46/51 (stairs_split_1=23, stairs_split_2=23) | 2 [21, 26] | 2 | skipped best_mod=0.284<0.35 | [2281, 1511] | [0.993, 1.027] | `{'cluster0': 20, 'cluster1': 26, 'outliers': 5}` |
| `radial_shared` | 1 | 0.000 | 0.000 | 50.00 | 27/51 (stairs_split_1=14, stairs_split_2=13) | 2 [25, 2] | 2 | skipped best_mod=0.283<0.35 | [1461, 135] | [1.058, 1.206] | `{'cluster0': 2, 'cluster1': 25, 'outliers': 24}` |
| `pinhole_perimage` | 2 | 0.000 | 0.000 | 50.00 | 45/51 (stairs_split_1=22, stairs_split_2=23) | 3 [22, 25, 5] | 3 | skipped best_mod=0.277<0.35 | [2392, 1402, 134] | [0.996, 1.105, 1.149] | `{'cluster1': 20, 'cluster2': 25, 'outliers': 6}` |
| `pinhole_shared` | 2 | 0.000 | 0.000 | 50.00 | 27/51 (stairs_split_1=15, stairs_split_2=12) | 2 [24, 3] | 2 | skipped best_mod=0.284<0.35 | [1503, 56] | [1.049, 1.07] | `{'cluster0': 3, 'cluster1': 24, 'outliers': 24}` |
| `radial_perimage` | 2 | 1.099 | 0.556 | 50.00 | 42/51 (stairs_split_1=20, stairs_split_2=22) | 2 [19, 26] | 2 | skipped best_mod=0.285<0.35 | [1624, 1404] | [1.104, 1.01] | `{'cluster0': 16, 'cluster1': 26, 'outliers': 9}` |
| `radial_shared` | 2 | 0.000 | 0.000 | 50.00 | 31/51 (stairs_split_1=16, stairs_split_2=15) | 3 [25, 6, 2] | 3 | skipped best_mod=0.284<0.35 | [1550, 332, 93] | [1.079, 1.269, 1.252] | `{'cluster1': 25, 'cluster2': 6, 'outliers': 20}` |

### 5.2 逐次结果：相机异常/耗时/资源/缓存

| 配置 | rep | 异常相机/状态 | 异常图像占比 | 非有限 | f_ratio 范围 | k 范围 | f<0.3 / f>1.5 / log2>1 | |k|>1 / |k|>10 | LM 失败行 | DB 相机/引用 | RANSAC (s) | mapping (s) | wall (s) | 缓存 | GPU avg/max (%) | 进程 CPU avg/max (%) | RSS max (MB) |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| `pinhole_perimage` | 1 | 5/47 | 0.106 | 0 | [0.345, 135.122] | — | 0 / 5 / 18 | 0 / 0 | 299 | 51/51 | 0.200 | 12.00 | 16.46 | HIT/HIT | 3.66/4.00 | 111.0/1467.9 | 616.5 |
| `pinhole_shared` | 1 | 0/2 | 0.000 | 0 | [0.536, 0.604] | — | 0 / 0 / 0 | 0 / 0 | 442 | 1/1 | 0.200 | 7.90 | 11.23 | HIT/HIT | 3.46/4.00 | 116.9/1598.8 | 614.0 |
| `radial_perimage` | 1 | 4/47 | 0.085 | 0 | [0.200, 0.858] | [-0.545, 0.177] | 4 / 0 / 14 | 0 / 0 | 0 | 51/51 | 0.200 | 17.80 | 22.27 | HIT/HIT | 3.47/4.00 | 110.0/1925.2 | 616.1 |
| `radial_shared` | 1 | 1/2 | 0.074 | 0 | [0.556, 2.755] | [-5.607, -0.060] | 0 / 1 / 1 | 1 / 0 | 91 | 1/1 | 0.200 | 3.40 | 6.76 | HIT/HIT | 3.35/4.00 | 129.1/1688.4 | 609.4 |
| `pinhole_perimage` | 2 | 9/52 | 0.173 | 0 | [0.211, 522.002] | — | 3 / 6 / 20 | 0 / 0 | 39 | 51/51 | 0.200 | 10.90 | 15.30 | HIT/HIT | 3.57/4.00 | 113.6/1866.1 | 614.6 |
| `pinhole_shared` | 2 | 1/2 | 0.111 | 0 | [0.613, 13.801] | — | 0 / 1 / 1 | 0 / 0 | 21 | 1/1 | 0.200 | 3.40 | 6.77 | HIT/HIT | 3.49/4.00 | 126.7/1611.8 | 609.9 |
| `radial_perimage` | 2 | 4/45 | 0.089 | 0 | [0.129, 1.251] | [-0.500, 2.023] | 3 / 0 / 19 | 1 / 0 | 32 | 51/51 | 0.200 | 9.00 | 13.46 | HIT/HIT | 3.19/4.00 | 116.2/1905.1 | 610.9 |
| `radial_shared` | 2 | 2/3 | 0.242 | 0 | [0.552, 6.508] | [-14.977, 6.331] | 0 / 2 / 2 | 2 / 1 | 522 | 1/1 | 0.200 | 7.80 | 11.24 | HIT/HIT | 3.87/4.00 | 120.4/1950.5 | 610.5 |

- 所有 stairs 运行缓存均为 feature HIT + match HIT（verify_copy 0.09 s / 0.02 s），无 ALIKED/LightGlue 模型加载标记；h5 与静态源逐位一致。LM 失败行为 COLMAP 日志中 `Linear solver failure ... dense Cholesky factorization` 的行数（仅告警，不等于重建失败）。
### 5.3 stairs 配置汇总（均值 ± 样本标准差）

| 配置 | n | score (%) | mAA (%) | clusterness (%) | 唯一注册 | maps | 混合 map | 异常相机 | 异常图像占比 | 全局 f_ratio 范围 | 全局 k 范围 | LM 失败行（总） | mapping (s) | wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `pinhole_perimage` | 2 | 1.087 ± 1.537 | 0.556 ± 0.786 | 50.00 ± 0.00 | 44.00 ± 1.41 | 2.50 ± 0.71 | 2.50 ± 0.71 | 7.00 ± 2.83 | 0.140 ± 0.047 | [0.211, 522.002] | — | 338 | 11.45 ± 0.78 | 15.88 ± 0.82 |
| `pinhole_shared` | 2 | 0.549 ± 0.777 | 0.278 ± 0.393 | 50.00 ± 0.00 | 36.00 ± 12.73 | 2.00 ± 0.00 | 2.00 ± 0.00 | 0.50 ± 0.71 | 0.056 ± 0.079 | [0.536, 13.801] | — | 463 | 5.65 ± 3.18 | 9.00 ± 3.15 |
| `radial_perimage` | 2 | 0.549 ± 0.777 | 0.278 ± 0.393 | 50.00 ± 0.00 | 44.00 ± 2.83 | 2.00 ± 0.00 | 2.00 ± 0.00 | 4.00 ± 0.00 | 0.087 ± 0.003 | [0.129, 1.251] | [-0.545, 2.023] | 32 | 13.40 ± 6.22 | 17.87 ± 6.23 |
| `radial_shared` | 2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 50.00 ± 0.00 | 29.00 ± 2.83 | 2.50 ± 0.71 | 2.50 ± 0.71 | 1.50 ± 0.71 | 0.158 ± 0.119 | [0.552, 6.508] | [-14.977, 6.331] | 613 | 5.60 ± 3.11 | 9.00 ± 3.17 |

### 5.4 stairs 相机参数异常详情（逐 map/异常相机）

- `stairs__pinhole_perimage__rep1`（相机策略/共享信息：`per-image (each image own camera)`）: map0: id11 n_img=1 f_ratio=7.782 k=— scenes=stairs_split_1；map1: id9 n_img=1 f_ratio=135.122 k=— scenes=stairs_split_1；map1: id13 n_img=1 f_ratio=12.932 k=— scenes=stairs_split_1；map1: id23 n_img=1 f_ratio=6.766 k=— scenes=stairs_split_1；map1: id35 n_img=1 f_ratio=76.241 k=— scenes=stairs_split_2
- `stairs__pinhole_shared__rep1`（相机策略/共享信息：`{"db_camera_width_height": [1280, 1024], "db_camera_params": [1536.0, 640.0, 512.0], "first_image_name": "stairs_split_1_1710453576271.png", "first_image_size": [1280, 1024], "images_with_size_mismatch_vs_shared_camera": 0, "distinct_image_sizes": [[1280, 1024]]}`）: 无异常相机
- `stairs__radial_perimage__rep1`（相机策略/共享信息：`per-image (each image own camera)`）: map1: id11 n_img=1 f_ratio=0.296 k=0.132 scenes=stairs_split_1；map1: id3 n_img=1 f_ratio=0.200 k=-0.043 scenes=stairs_split_1；map1: id4 n_img=1 f_ratio=0.297 k=-0.072 scenes=stairs_split_1；map1: id7 n_img=1 f_ratio=0.234 k=-0.184 scenes=stairs_split_1
- `stairs__radial_shared__rep1`（相机策略/共享信息：`{"db_camera_width_height": [1280, 1024], "db_camera_params": [1536.0, 640.0, 512.0, 0.1], "first_image_name": "stairs_split_1_1710453576271.png", "first_image_size": [1280, 1024], "images_with_size_mismatch_vs_shared_camera": 0, "distinct_image_sizes": [[1280, 1024]]}`）: map1: id1 n_img=2 f_ratio=2.755 k=-5.607 scenes=stairs_split_1,stairs_split_2
- `stairs__pinhole_perimage__rep2`（相机策略/共享信息：`per-image (each image own camera)`）: map0: id9 n_img=1 f_ratio=1.541 k=— scenes=stairs_split_1；map0: id25 n_img=1 f_ratio=0.211 k=— scenes=stairs_split_1；map1: id4 n_img=1 f_ratio=0.253 k=— scenes=stairs_split_1；map1: id32 n_img=1 f_ratio=0.240 k=— scenes=stairs_split_2；map2: id9 n_img=1 f_ratio=16.410 k=— scenes=stairs_split_1；map2: id13 n_img=1 f_ratio=2.062 k=— scenes=stairs_split_1；map2: id23 n_img=1 f_ratio=522.002 k=— scenes=stairs_split_1；map2: id35 n_img=1 f_ratio=5.664 k=— scenes=stairs_split_2；map2: id44 n_img=1 f_ratio=2.185 k=— scenes=stairs_split_2
- `stairs__pinhole_shared__rep2`（相机策略/共享信息：`{"db_camera_width_height": [1280, 1024], "db_camera_params": [1536.0, 640.0, 512.0], "first_image_name": "stairs_split_1_1710453576271.png", "first_image_size": [1280, 1024], "images_with_size_mismatch_vs_shared_camera": 0, "distinct_image_sizes": [[1280, 1024]]}`）: map1: id1 n_img=3 f_ratio=13.801 k=— scenes=stairs_split_1,stairs_split_2
- `stairs__radial_perimage__rep2`（相机策略/共享信息：`per-image (each image own camera)`）: map0: id25 n_img=1 f_ratio=0.129 k=0.028 scenes=stairs_split_1；map0: id24 n_img=1 f_ratio=1.250 k=2.023 scenes=stairs_split_1；map1: id30 n_img=1 f_ratio=0.235 k=-0.029 scenes=stairs_split_2；map1: id40 n_img=1 f_ratio=0.177 k=-0.007 scenes=stairs_split_2
- `stairs__radial_shared__rep2`（相机策略/共享信息：`{"db_camera_width_height": [1280, 1024], "db_camera_params": [1536.0, 640.0, 512.0, 0.1], "first_image_name": "stairs_split_1_1710453576271.png", "first_image_size": [1280, 1024], "images_with_size_mismatch_vs_shared_camera": 0, "distinct_image_sizes": [[1280, 1024]]}`）: map1: id1 n_img=6 f_ratio=3.967 k=6.331 scenes=stairs_split_1,stairs_split_2；map2: id1 n_img=2 f_ratio=6.508 k=-14.977 scenes=stairs_split_1,stairs_split_2

### 5.5 stairs 预注册判据核对（shared vs per-image，同模型）

| 模型 | n(per/shared) | R 稳定下降 | H 健康/提速 | N 不明显变差 | positive | 均值差 shared−per：score / mAA / 注册 / 异常相机 / 异常占比 / maps / 混合 / LM / mapping(s) |
|---|---:|---|---|---|---|---|
| `simple-pinhole` | 2/2 | True {'mean_abnormal_shared_lt_per': True, 'max_shared_le_mean_per': True, 'mean_frac_shared_lt_per': True, 'f_ratio_max_shared_lt_per': True, 'k_max_abs_shared_lt_per': True} | False {'mapping_mean_s': [11.45, 5.65], 'total_lm_failures': [338, 463]} | False {'score_ok': True, 'mAA_ok': True, 'clusterness_ok': True, 'unique_registered_ok': False} (tol={'score_pp': 1.5371886547533644, 'mAA_pp': 1.5, 'clusterness_pp': 5.0, 'unique_registered': 2.0}) | **False** | -0.538 / -0.278 / -8.00 / -6.50 / -0.084 / -0.50 / -0.50 / +125 / -5.80 |
| `simple-radial` | 2/2 | False {'mean_abnormal_shared_lt_per': True, 'max_shared_le_mean_per': True, 'mean_frac_shared_lt_per': False, 'f_ratio_max_shared_lt_per': False, 'k_max_abs_shared_lt_per': False} | False {'mapping_mean_s': [13.4, 5.6], 'total_lm_failures': [32, 613]} | False {'score_ok': True, 'mAA_ok': True, 'clusterness_ok': True, 'unique_registered_ok': False} (tol={'score_pp': 1.5, 'mAA_pp': 1.5, 'clusterness_pp': 5.0, 'unique_registered': 2.8284271247461903}) | **False** | -0.549 / -0.278 / -15.00 / -2.50 / +0.071 / +0.50 / +0.50 / +581 / -7.80 |

- 全局范围：`{"simple-pinhole": {"perimage_f_ratio": [0.2112528324167298, 522.0021746823953], "shared_f_ratio": [0.5361444589899859, 13.801485234391658], "perimage_k": [null, null], "shared_k": [null, null]}, "simple-radial": {"perimage_f_ratio": [0.12895483551882828, 1.250725943517349], "shared_f_ratio": [0.55226649345836, 6.5083928285053645], "perimage_k": [-0.5448491403962903, 2.0225583365195434], "shared_k": [-14.976698596994469, 6.331115638592522]}}`
- **stairs 判据（任一模型 positive）：False**。本集成样本与 EXP-027（非集成、每配置 n=3）的差异：本样本 radial shared 的 map 数 2.50±0.71（per-image 2.00±0.00）、异常图像占比 0.158±0.119（per-image 0.087±0.003）、f_ratio 最大 6.51（per-image 1.25）、|k| 最大 14.98（per-image 2.02）、LM 失败行 613（per-image 32）、唯一注册 29.0（per-image 44.0）；pinhole shared 唯一注册 36.0（per-image 44.0）、LM 失败 463（per-image 338）。因此预注册 R/H/N 均未通过（pinhole 仅 R 通过，N/H 失败；radial 全部失败）。图聚类 auto 在 stairs 上均按 `min_modularity=0.35` 跳过（best_mod 0.277–0.285）；shared intrinsics 不改变 tvg 图结构，故不解决跨场景混叠（clusterness 恒 50%、score ≤2.2%）。

## 6. CPU 线程问题：`pycolmap.match_exhaustive`

### 6.1 API 检查
- `pycolmap 3.11.1`；签名：`match_exhaustive(database_path: str, sift_options: pycolmap._core.SiftMatchingOptions = SiftMatchingOptions(), matching_options: pycolmap._core.ExhaustiveMatchingOptions = ExhaustiveMatchingOptions(), verification_options: pycolmap._core.TwoViewGeometryOptions = TwoViewGeometryOptions(), device: pycolmap._core.Device = <Device.auto: -1>) -> None`
- `SiftMatchingOptions` 字段：`['cross_check', 'gpu_index', 'guided_matching', 'max_distance', 'max_num_matches', 'max_ratio', 'mergedict', 'num_threads', 'summary', 'todict']`，`num_threads` 默认 **-1**（-1=自动使用逻辑核数，本机 `os.cpu_count()=16`）。`ExhaustiveMatchingOptions` 字段仅 `['block_size', 'mergedict', 'summary', 'todict']`（无 num_threads）；线程控制入口是 `sift_options=SiftMatchingOptions(num_threads=N)`。`OMP/MKL/OPENBLAS/NUMEXPR=4` 不约束 COLMAP 自己的 C++ thread pool。
- 资源约束环境变量：所有被监控的 `run_local` 子进程统一由 orchestrator 设置 `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`、`--cpu-threads 4`、`--gpu-pace 1.0`（API 探针父进程自身环境读到 {'OMP_NUM_THREADS': None, 'MKL_NUM_THREADS': None, 'OPENBLAS_NUM_THREADS': None, 'NUMEXPR_NUM_THREADS': None}，不影响结论）；`run_local.py` 的 `--cpu-threads` 只设置 `torch.set_num_threads` 与 `mapper_options.num_threads`，不作用于 `pycolmap.match_exhaustive` 默认调用（因此默认集成运行的 `[RANSAC/verification]` 阶段仍会短暂创建 16 个 SIFT matcher 线程，进程 CPU 瞬时峰值在 E2E 中实测最高 1950%）。

### 6.2 独立小测试（新 ETs DB，默认 vs num_threads=4 vs 1，各 2 次）

| 配置（num_threads） | repeat | matcher 线程日志行数 | 进程 CPU max (%) | RANSAC/验证耗时 (s) | tvg rows | tvg 非零对 | tvg 总内点 |
|---|---:|---:|---:|---:|---:|---:|---:|
| -1 | 1 | 16 | 974.9 | 0.085 | 231 | 141 | 68011 |
| 4 | 1 | 4 | 534.2 | 0.168 | 231 | 142 | 68034 |
| 1 | 1 | 1 | 203.1 | 0.595 | 231 | 140 | 67989 |
| -1 | 2 | 16 | 1017.4 | 0.085 | 231 | 145 | 68076 |
| 4 | 2 | 4 | 497.2 | 0.177 | 231 | 141 | 67982 |
| 1 | 2 | 1 | 203.2 | 0.586 | 231 | 140 | 67989 |

- 汇总：默认 matcher 行数均值 16.0、CPU max 均值 996.1%；num_threads=4 为 [4, 4] 行、CPU max 均值 515.7%（降低 48.2%）；num_threads=1 为 [1, 1] 行、203.1%。
- 结果一致性：default vs t4 tvg rows 相同 `True`；非零对逐次完全相同 `False`（default [141, 145] vs t4 [142, 141]；两次默认重复本身即 141 vs 145，说明非零对计数 ±1–2 由 RANSAC 随机性决定，与线程数无关）；总内点相对差 0.052%（≤2%）。运行性/安全性判据通过：**True**；预注册字面“非零对计数逐次相同”严格判据：**False**（未满足，原因见上）。

### 6.3 集成验证（实验脚本 wrapper 给 match_exhaustive 传 num_threads=4；未改 `run_local.py`）

- `stairs_radial_shared`：rc=0 wall=8.00 s，缓存 {'event': 'HIT', 'key_prefix': '5e3628156b3cf702', 'tail': 'keypoints=104448 images=51 verify_copy=0.09s', 'keypoints': 104448, 'images': 51, 'time_s': 0.09, 'time_kind': 'verify_copy'}/{'event': 'HIT', 'key_prefix': '20b6544507f39bd2', 'tail': 'total_matches=37642 stored_pairs=566 verify_copy=0.02s', 'total_matches': 37642, 'stored_pairs': 566, 'time_s': 0.02, 'time_kind': 'verify_copy'}，score 1.10%，mAA 0.56%，clusterness 50.00%，唯一注册 39，maps [39, 2]，进程 CPU max 568.8%，检查通过 True。
  - 对比默认核心运行：CPU max 1688.4% → 568.8%（lower=True）；RANSAC 默认 0.200 s → 限制 0.400 s；wall 6.76 → 8.00 s；score 0.00 → 1.10；mAA 0.00 → 0.56；注册 27 → 39。
- `ets_radial_shared`：rc=0 wall=28.16 s，缓存 {'event': 'HIT', 'key_prefix': '01d80f3bec1f83d1', 'tail': 'keypoints=89943 images=22 verify_copy=0.07s', 'keypoints': 89943, 'images': 22, 'time_s': 0.07, 'time_kind': 'verify_copy'}/{'event': 'HIT', 'key_prefix': 'f2f633c394a22461', 'tail': 'total_matches=68914 stored_pairs=157 verify_copy=0.01s', 'total_matches': 68914, 'stored_pairs': 157, 'time_s': 0.01, 'time_kind': 'verify_copy'}，score 29.51%，mAA 17.31%，clusterness 100.00%，唯一注册 21，maps [21]，进程 CPU max 405.4%，检查通过 True。
  - 对比默认核心运行：CPU max 694.9% → 405.4%（lower=True）；RANSAC 默认 0.100 s → 限制 0.200 s；wall 11.99 → 28.16 s；score 23.73 → 29.51；mAA 13.46 → 17.31；注册 22 → 21。
- 集成判据通过：**True**；CPU 线程运行性总判据：**True**；预注册字面严格总判据：**False**（仅因非零对逐次相同这一项受 RANSAC 随机性影响为 False）。

### 6.4 结论与建议
- 根因：COLMAP 的 `match_exhaustive` 在 `SiftMatchingOptions.num_threads=-1` 时按硬件并发度启动 SIFT CPU matcher 线程池（本机 os.cpu_count()=16，日志 16 条创建行；EXP-027 日志记为 17 条，可能含主线程或日志口径），进程瞬时峰值 ~1000%，与 `OMP_NUM_THREADS=4` / `mapper.num_threads=4` 无关；即使 DB 中已导入 matches（无 SIFT 描述子），该步骤仍初始化线程池并做 ~0.08 s 的两视图几何验证/匹配流程。
- 可安全限制：调用 `pycolmap.match_exhaustive(db_path, sift_options=so)` 其中 `so = pycolmap.SiftMatchingOptions(); so.num_threads = 4`。验证后 matcher 线程 4、CPU 峰值明显下降（注意主线程+采样瞬时仍可能略高于 400%，属短时重叠）、结果在 RANSAC 噪声内一致、集成 wrapper 端到端成功。
- 因为 EXP-028 允许的核心改动仅限 `--single-camera` 接入，本次**没有**修改 `run_local.py` 中的 `match_exhaustive` 默认调用；建议下一批经批准后在 `run_local.py` 中增加可选开关（例如 `--match-threads`，默认保持现状或显式设 `args.cpu_threads`，并同步更新缓存/实验口径）以严格满足 4 核约束。

## 7. 资源、耗时与清理

| 运行组 | 次数 | wall 合计 (s) | 最大单次 wall (s) | GPU 峰值 max (%) | 进程 CPU max (%) | RSS max (MB) | GPU guard 触发 |
|---|---:|---:|---:|---:|---:|---:|---|
| 默认回归（改前+改后小运行） | 2 | 11.58 | 5.80 | 38.0 | 402.1 | 2153.7 | False |
| E2E 全部（ETs+stairs） | 16 | 217.40 | 22.27 | 4.0 | 1950.5 | 644.2 | False |
| E2E ETs | 8 | 113.89 | 21.42 | 4.0 | 980.3 | 644.2 | False |
| E2E stairs | 8 | 103.51 | 22.27 | 4.0 | 1950.5 | 616.5 | False |
| 线程限制集成 wrapper | 2 | 36.16 | 28.16 | 4.0 | 568.8 | 627.1 | False |

- 预注册写入时间 2026-12-22T07:01:23+00:00；finalize 时间 2026-12-22T07:15:07+00:00；e2e 阶段 elapsed 220.4 s。
- 每次运行后立即清理 workdir（h5 副本/DB/重建）；finalize 清理缓存/线程测试临时文件。以下是按运行记录汇总的清理量（实测+少量估算，详见 `EXP-028_results.json.cleanup`）：
  - `work/experiments/EXP-028_tmp/runs/<run_id> (per-run workdirs: h5 copies/DB/rec)`: 158 文件, 896371332 B (854.85 MiB) — deleted immediately after analyzing each of the 16 e2e runs (sum of worker cleanup_attempt)
  - `work/experiments/EXP-028_tmp/runs/thread_limited_* (2 wrapper run workdirs)`: 19 文件, 111848445 B (106.67 MiB) — deleted immediately after analyzing the 2 integrated thread-limit runs
  - `work/experiments/EXP-028_tmp/cache (seeded cache: 2 features + 2 matches entries + README)`: 11 文件, 103213392 B (98.43 MiB) — h5 payload bytes equal read-only static featureout h5 copies; +~4KB manifests/README estimate
  - 补充：default_before/default_after small-run workdirs were deleted at end of default phase (not separately byte-measured; ~9 MB total)
  - 补充：exploration probe/ and seedprobe/ temporary DBs/logs were removed at finalize (not separately byte-measured; ~18 MB estimated)
- 合计清理（实测/估算）**188** 文件 / **1111433169** B（1059.95 MiB）；保留于 `EXP-028_tmp/` 的小产物 81 个 / 2.55 MiB（日志、监控 JSON、18 份 submission 副本、eval CSV、预注册/单元/诊断 JSON、before 副本）。
- 完整性核对：
  - 原始保护目标（`work/featureout/{ETs,stairs}`、`data/`、`third_party/{h5_to_db,database,metric}.py`、`learning/notes/`、`learning/{PROGRESS.md,experiments/INITIAL_REVIEW.md,experiments/EXPERIMENT_SESSION.md}`）在实验前后 size/mtime_ns/SHA-256 全部一致：**True**（10 个目标）。
  - 额外检查（不在初始快照内、实验前已存在的历史文件 `EXP-026_results.json`、`EXP-027_results.json`、`EXP-027_report.md`）：mtime 均早于实验开始快照 **True**，未被实验写入（详情见 `integrity.extra_targets_not_in_initial_snapshot`）。
  - `run_local.py`：`7225e533e5a00b052109c77f31e0ba8e7d39c591cd1318c65b8262038542eefe` → `4244624bcb3f3b85a72af2ba7e8ee11d87d34817ca8fa731e25b285d6e80c88b`（唯一允许的核心改动，仅加 `--single-camera` 参数与传参；改前副本保留在 `EXP-028_tmp/run_local_before.py`）。
  - `learning/experiments/EXPERIMENT_LOG.md` 仅追加 EXP-028 一行；未改其他文件；无 Kaggle 提交。
- GPU 约束：所有运行 GPU 峰值均 <80%（guard 未触发）；缓存 HIT 的 e2e 运行 GPU 无特征/匹配计算（仅导入 torch 的上下文残余）；同一时间只有一个 run 子进程。

## 8. 预注册判据核对与结论

| 判据 | 结果 | 说明 |
|---|---|---|
| 功能回归（默认行为一致/新参数生效/DB 相机共享与模型正确/cache key 不受影响/缓存跨配置复用/默认回归） | **True** | 单元 True；默认结构回归 True；e2e 全部 cache HIT/h5 一致/相机检查/评分一致 True/True/True/True |
| ETs：radial 优于 pinhole；radial+shared 不明显劣于 radial per-image | **False** | radial_vs_pinhole=True；radial_shared_not_worse=False |
| stairs：shared vs per-image 降低异常相机/f_ratio/k 极值、减少碎片化或耗时/LM 失败，且唯一注册/score/mAA 不明显变差 | **False** | simple-pinhole: positive=False (R=True, H=False, N=False)；simple-radial: positive=False (R=False, H=False, N=False) |
| CPU 线程限制扩展验证（运行性：线程4/CPU降/tvg行一致/内点差≤2%/集成wrapper） | **True** | standalone_operational=True，integrated=True |
| CPU 线程预注册字面严格判据（额外要求非零对计数逐次相同） | **False** | 未满足：default 非零对 [141,145] vs t4 [142,141]；同配置默认重复也波动，RANSAC 非确定性所致 |

### 8.1 结论与建议
- `run_local.py` 的 `--single-camera` 接入在功能与缓存层面完全正确且默认行为不变；`--camera-model {simple-pinhole,simple-radial}` × `--single-camera` 四组合在 ETs 与 stairs 均通过真实 `run_local.py` + cache HIT 端到端运行，DB/重建相机共享与模型符合预期，评分用 metric.py 精确计算且逐次交叉校验一致。
- ETs：radial 相对 pinhole 的增益与 EXP-023/025/027 一致；但 ETs 图像有 5 种不同分辨率，`--single-camera` 把第一张图的相机尺寸/焦距共享给所有图，物理上不适配，结果与异常相机表现见 §4.3；如需在 ETs 使用 shared 需按相同相机/分辨率分组（或先统一 resize 到同一尺寸），当前不建议全局启用。
- stairs：本集成样本（每配置 n=2）中 shared intrinsics 一致地降低了异常相机状态数（pinhole 7.0→0.5，radial 4.0→1.5）、pinhole 的 f_ratio 极值（522→13.8）并缩短 mapping（pinhole 11.45→5.65 s，radial 13.40→5.60 s）；但**未复现 EXP-027 的 radial shared 正结果**：本样本 shared 的唯一注册更低（pinhole 44→36，radial 44→29）、LM 失败行更多（pinhole 338→463，radial 32→613）、radial shared 在小 map 上 f_ratio/k 漂移更大（f_ratio 1.25→6.51，|k| 2.02→14.98），score/mAA 无提升。预注册 stairs 判据（任一模型）**未通过**；建议保留 `--single-camera` 为可选参数，仅在确认同相机同分辨率数据上使用，并把“重复次数更大（如 n≥5）+ 固定随机性/控制 RANSAC 方差”的预注册复验作为后续，不根据单批正或负结果调参。
- CPU 线程：问题来自 `match_exhaustive` 默认 `SiftMatchingOptions.num_threads=-1` 按硬件并发度启动的 16 个 SIFT matcher 线程（本机逻辑核数 16；EXP-027 日志记为 17 条线程创建）；`num_threads=4` 可安全将线程降至 4、CPU 峰值降 ~48%，tvg 行数一致、总内点数差 0.05%（RANSAC 随机性使非零对数 ±1–2，不能作逐对一致判据）。建议经批准后在 `run_local.py` 暴露可选 match 线程参数（默认不变）以严格满足本地 ≤4 核约束。
- 改动文件：`run_local.py`（仅 `--single-camera` 参数与传参）；`learning/experiments/EXPERIMENT_LOG.md` 追加 EXP-028 一行；新增 `work/experiments/EXP-028_shared_intrinsics_integration.py`、`EXP-028_results.json`、`EXP-028_analysis.log`、`EXP-028_report.md`、`EXP-028_tmp/`（小产物）。未改其他受保护文件。

### 8.2 局限
- COLMAP 增量重建与 RANSAC 无固定随机种子；stairs 每配置 n=2、ETs 四配置均 n=2（预注册可选 rep2 规则触发）。小样本方差大（stairs radial/pinhole shared 注册 std 达 12.73/2.83，radial shared 唯一注册两次为 27/31），预注册判据按原口径如实判定，不追加刷正。
- 缓存为用静态 h5 经 `run_local` 自身 `_store_cache_entry` 预置（真实 HIT），未重跑 GPU 特征/提取/匹配冷启动（已在 EXP-015/026 验证冷热缓存与 h5 一致性）；默认回归小运行仍实际跑了 GPU 冷特征/匹配。
- 相机异常阈值（f_ratio<0.3/1.5, |k|>1）是诊断阈值，非 COLMAP 失败判据；ETs shared 的多分辨率失配是数据属性。stairs 中共享相机按 map 计异常状态数天然更少（每 map 最多 1 个），因此同时报告图像加权异常占比，但小 map 共享相机仍可病态（本样本 radial shared rep2 6 图 map f_ratio=3.97/k=6.33、2 图 map f_ratio=6.51/k=−14.98）。
- 线程集成验证通过实验 wrapper 完成，未改 `run_local.py` 的 `match_exhaustive` 调用；默认集成运行在 0.08–0.4 s 验证阶段仍会出现 16 线程的瞬时 CPU 峰值（已实测记录，非持续负载；进程 CPU 峰值最高 1950%，但平均仅 ~1.1–1.9 核）。

**最终一句话结论**：`--single-camera` 已最小接入 `run_local.py` 且默认回归/缓存（跨 4 配置全部 HIT）/DB/重建检查全部通过（功能判据 **True**）；ETs 判据 **False**（radial 优于 pinhole 通过，但 shared 在 ETs 多分辨率数据上明显变差）、stairs 判据 **False**（本集成样本 shared 降异常状态/耗时但唯一注册与 LM 失败变差，未复现 EXP-027 正结果）、CPU 线程运行性判据 **True** / 字面严格判据 **False**；核心新发现是 `pycolmap.match_exhaustive` 默认按硬件核数启动 16 个 SIFT matcher 线程导致瞬时 CPU 峰值 ~1000%，传 `SiftMatchingOptions(num_threads=4)` 可降至 4 线程、峰值下降 ~48% 且结果在 RANSAC 噪声内一致。
