# EXP-015 报告：config-aware 特征/匹配缓存接入 `run_local.py` 与端到端验证

> 状态：**已完成，结果待讲解**。
> 日期：2026-12-21（本地时区）｜项目：`E:\code\cv_practice\projects\imc2025`
> 目的：把 EXP-014 设计的配置感知特征/匹配缓存落到 `run_local.py`，默认关闭、默认行为不变；在 ETs 上验证冷启动、热缓存、两类失效与默认路径回归。**未提交 Kaggle、未改 `data/`、未改 `learning/notes/` 或其他核心文件。**
> 核心文件改动：仅 `run_local.py`（新增可选 `--cache-dir` 缓存逻辑；最终 SHA-256 `d0a32f45383e3f21b514008463085c2a3469dc59ef76f13fa680b3ae4d8551f8`，39,441 B；EXP-014 原版为 `7dce3e4c…`，17,038 B）。
> 实验产物：`work/experiments/EXP-015_cache_integration.py`、`EXP-015_validation.log`、`EXP-015_results.json`、本报告；`EXP-015_tmp/` 保留少量日志/JSON/缓存 manifest（205.74 MiB 大文件已清理）；`EXPERIMENT_LOG.md` 追加 EXP-015 一行。

---

## 0. 结论摘要

1. **缓存接口已接入 `run_local.py`**：新增 `--cache-dir`（默认 `None`，不传时缓存完全关闭）。`cache_dir/features/<feature_key>/` 存 `keypoints.h5`、`descriptors.h5`、`manifest.json`；`cache_dir/matches/<match_key>/` 存 `matches.h5`、`manifest.json`。key 为分层、配置感知的 canonical-JSON SHA-256；命中做 manifest + size + 全量 SHA-256 + h5 结构/统计校验后复制到当前 `feature_dir`；写入用同卷临时目录 + manifest + 校验 + 原子 rename；损坏/异常自动 fallback 到正常计算并 warning。
2. **Case 1 Cold vs Case 2 Warm（ETs，2048 特征，`min_matches=15`，`gpu_pace=1.0`，CPU 4 线程）**：
   - Cold：**32.184 s**（特征提取 1.9 s + LightGlue 匹配 11.1 s + RANSAC 0.1 s + 重建 15.8 s，GPU 两阶段占 40.4% wall），40,992 matches / 203 stored pairs。
   - Warm：**8.699 s**（特征 0.1 s = 校验+复制，匹配 0.0 s = 校验+复制，RANSAC 0.1 s，重建 5.2 s），40,992 matches；**省 23.485 s（72.97%），加速 3.70×**。
   - Warm 日志明确 `feature HIT` + `match HIT`（key 前缀 `0ee6e74e8e85cd88` / `59c69b9f1fd89709`）；日志无 ALIKED tqdm、无 LightGlue tqdm、无 `Loaded LightGlue model`。GPU 利用率均值/峰值 **6.18% / 7.0%**（空闲基线；Cold 为 13.94% / 37.0%），峰值显存 1,718 MiB（Cold 4,803 MiB），进程 RSS 峰值 626.7 MB（Cold 2,191.8 MB）。
3. **Case 3 失效 A（只改 `--min-matches 45`）**：`feature HIT`（同 feature key `0ee6e74e…`，0.1 s）+ **`match MISS reason=not_found`**（新 match key 前缀 `5d39e950c761cca1`，LightGlue 11.3 s，未重跑 ALIKED）；总耗时 **19.868 s**；缓存从 1F/1M 变为 1F/2M；新条目 38,101 matches / 101 pairs（所有 pair ≥45）。
4. **Case 4 失效 B（只改 `--num-features 4096`）**：`feature MISS`（新 key 前缀 `01d80f3bec1f83d1`，ALIKED 2.0 s）+ `match MISS`（新 key 前缀 `f2f633c394a22461`，LightGlue 22.5 s）；总耗时 **36.148 s**；缓存变为 2F/3M；89,943 keypoints、68,914 matches / 157 pairs。**该冷启动输出的 `keypoints.h5/descriptors.h5/matches.h5` SHA-256 与 EXP-014 静态 `work/featureout/ETs`（4096）逐位一致**。
5. **正确性全部通过**：Case 1/2 的 `keypoints.h5`、`descriptors.h5`、`matches.h5` 逐位相同（SHA-256 相等），且等于缓存条目实际文件哈希；DB 导入后的 images=22、keypoints=45,056、matches=40,992 完全一致；h5 结构/索引/最小匹配数检查全部通过；Case 1/2 的 `colmap.db` 字节和 submission 浮点字节不同（RANSAC 内点总数 39,022 vs 39,029；COLMAP 随机性，与 EXP-014 结论一致），但两者场景聚类汇总一致（`cluster0=10, cluster1=9, outliers=3`，注册 22/22）。单元测试确认 key 对配置/顺序/设备/pair 变化敏感、损坏与统计/字段篡改被拒绝并被重写修复，`cache_dir` 落在 `feature_dir` 内时自动禁用。
6. **默认路径回归通过**：`--help` 出现 `--cache-dir` 且说明默认关闭、`parse_args()` 默认 `cache_dir is None`；修改前（原版 `run_local.py`）与修改后（不传 `--cache-dir`）的小运行（ETs，`--max-images 8 --num-features 1024`）normalized 日志结构完全一致、`[cache]` 行数为 0、输出文件集合一致、三个 h5 哈希逐位一致、total matches 均为 3,061、submission 汇总一致（字节因 COLMAP 随机性不同）。
7. **资源与隔离**：所有 case GPU 峰值 37%/7%/38%/50%，均 **<80%** 且未触发 monitor GPU guard；OMP/MKL=4、CPU4 线程、`gpu_pace=1.0`。`work/featureout/{ETs,stairs}` 与 `data/train_*.csv` 在验证前后 SHA-256/size/mtime 全部未变，且 `work/featureout` 与 EXP-014 静态哈希一致；无 Kaggle 提交。

---

## 1. 实现（`run_local.py`）

### 1.1 接口与默认路径

- 新增参数：`--cache-dir`（默认 `None`）；未新增开关/模式。**只有传 `--cache-dir` 才启用缓存**；不传时 `_cache_open` 不被调用、不打印任何 `[cache]` 行，`detect_aliked` 与 `match_with_lightglue` 的调用和打印顺序保持原样。
- 原函数内部仅把硬编码值提取为常量以便 key 与执行共用：`DETECTION_THRESHOLD = 0.01`、`LIGHTGLUE_WIDTH_CONFIDENCE = -1`、`LIGHTGLUE_DEPTH_CONFIDENCE = -1`，以及 `_matcher_conf(device)`（`mp = "cuda" in str(device)`）。语义与默认值不变（默认回归 h5 逐位一致）。
- 新代码全部为可选分支：`_cache_open` / `_cache_*` / `CacheStore` / `_build_*_key_fields` / `_h5_*_stats` / `_validate_cache_entry` / `_atomic_copy` / `_store_cache_entry`，`run()` 中在 `t0` 计时块内按 `cache_store is not None` 分支调用，不改变下游 `import_into_colmap`、`add_keypoints/add_matches`、`pycolmap.match_exhaustive`、`incremental_mapping`、图聚类与写回代码。
- 缓存日志（仅缓存开启时）：
  - `[cache] enabled dir=<cache-dir>`
  - `[cache] feature key=<16 hex>... keygen=…s` → `HIT`/`MISS` →（miss 计算后）`STORED`
  - `[cache] match key=<16 hex>... keygen=…s` → `HIT`/`MISS` →（miss 计算后）`STORED`
  - 原有 `feature detection …s`、`feature matching …s, total matches …`、RANSAC、reconstruction 打印保持不变；缓存开启时 `feature detection`/`feature matching` 计时包含查找、校验、复制或（miss 时）计算+写缓存。

### 1.2 分层 config-aware key（SHA-256 of canonical JSON）

`_canonical_json_bytes` 使用 `sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False`。**feature key** 字段：

| 字段 | 内容 |
|---|---|
| `schema_version` / `stage` | `imc-cache-v1` / `features` |
| `dataset` | 数据集名（`ETs`） |
| `ordered_images` + `image_manifest_sha256` | **有序**图片清单：每张 `{name(basename), size, mtime_ns, sha256(内容)}`；清单 SHA-256 与列表一起进入 key（顺序变化即失效） |
| `num_features` / `resize_to` / `detection_threshold` | 2048/4096、1024、0.01 |
| `device_type` / `device` | `cuda`/`cpu` 与设备字符串（影响数值与运行路径） |
| `model` | `ALIKED`、`lightglue.aliked.ALIKED`、`model_name=aliked-n16`、缓存权重 `aliked-n16.pth` 的 size 与 SHA-256（本机 `5be87048…`，2,738,091 B） |
| `detector_code_sha256` | `inspect.getsource(detect_aliked)` 的 SHA-256 |
| `dependency_versions` | lightglue 0.0、kornia 0.8.2、torch 2.12.0、h5py 3.12.1、numpy 2.2.5 |

**match key** 字段：

| 字段 | 内容 |
|---|---|
| `schema_version` / `stage` / `dataset` | `imc-cache-v1` / `matches` / `ETs` |
| `feature_key` | 上游 feature key（特征配置变化必然使 match key 变化） |
| `min_matches` | 15 / 45 |
| `matcher` | `kornia.feature.LightGlueMatcher`、backbone `aliked`、config `{width_confidence:-1, depth_confidence:-1, mp:true}`、`device="cuda"`、`device_type="cuda"` |
| `pairs` | `kind="exhaustive"`、`count=231`、`pair_list_sha256`（按 `index_pairs` 顺序记录 `[i, j, basename_i, basename_j]` 的 canonical SHA-256；未来 shortlist 可直接传入不同 `index_pairs`/`pair_kind`） |
| `matcher_code_sha256` | `inspect.getsource(match_with_lightglue)` 的 SHA-256 |
| `dependency_versions` | 同 feature 层（matcher 相关库版本） |

- 不进入 key、仅写入 manifest provenance 的运行参数：`workdir/feature_dir/cache_dir`、`cpu_threads`、`gpu_pace`、`cluster_mode`、`min_modularity`、`map_selection`、`skip_score`（这些不改变特征/匹配内容）。
- `pair_list_sha256` 本次为 `6c7cc1a200e20998eeabc68c5298479b4b93a991c7cff6a5e17c0cceb4b910d4`（231 个有序 pair）。
- 实测 key：

| 阶段 | 配置 | 完整 key | 前缀 |
|---|---|---|---|
| feature | 2048, resize 1024, thr 0.01 | `0ee6e74e8e85cd88ba9ed718acf4940b51a3f514d47370150d2c03f4f3ae7e38` | `0ee6e74e8e85cd88` |
| feature | 4096, resize 1024, thr 0.01 | `01d80f3bec1f83d1fad0a88da3acffcd766c06f342e5e6d4b4b7027d55bb8111` | `01d80f3bec1f83d1` |
| match | F1 + min_matches 15 | `59c69b9f1fd89709ddeaf68d81cc5138a9c57d7d5333f690597bd7d4d6cd45c8` | `59c69b9f1fd89709` |
| match | F1 + min_matches 45 | `5d39e950c761cca1add34d930fbd1aea368a6326cb87a1ea19d40160a5205bd8` | `5d39e950c761cca1` |
| match | F2 + min_matches 15 | `f2f633c394a22461f8c8c778e60f9d8e0fd833a0cbf70a217a56694c592a294c` | `f2f633c394a22461` |

### 1.3 目录、manifest 与原子写

```text
<cache-dir>/
  README.txt
  features/<feature_key>/{keypoints.h5, descriptors.h5, manifest.json}
  matches/<match_key>/{matches.h5, manifest.json}
  quarantine/<stage>/<key>-<ms>-<pid>    # 仅重写无效条目时产生
```

- `manifest.json` 记录：`schema_version`、`stage`、`key`、`key_fields`（完整 key 输入，含 ordered images 指纹/ALIKED 权重哈希/依赖版本等）、`created_at`（UTC ISO）、`created_by`（脚本名、`run_local.py` SHA-256、Python 版本）、`provenance`、`dependencies`（含 python 3.10.20、pycolmap 3.11.1）、`outputs`（每个输出文件 `size` + `sha256`）、`stats`（特征：`n_images`、`total_keypoints`、`total_descriptors`、per-image min/max、dims/dtypes、`image_keys_order`；匹配：`stored_pairs`、`total_matches`、per-pair min/max、dtype）。
- 校验（命中前）：目录/`manifest.json` 存在且可解析；`schema_version/stage/key` 匹配；`manifest.key_fields == 当前 key_fields` 且其 canonical SHA-256 == key；每个输出文件存在、size 匹配、**全量 SHA-256** 匹配；`stats` 必需字段存在且与 h5 实际结构/统计交叉核对（`_h5_feature_stats` / `_h5_match_stats`）。任一失败返回 reason，按 miss 重新计算并重写缓存。
- 命中材料化：校验通过后把缓存文件经 `_atomic_copy`（同目录临时文件 + `os.replace`）复制到当前 `feature_dir`，并再次核对复制后目标 size/SHA-256；任何复制错误返回 `materialize_failed:...`，fallback 到正常 `detect_aliked`/`match_with_lightglue`（覆盖写入）。因此 `feature_dir` 始终具备后续 DB/COLMAP 所需的 h5 文件，下游流程与默认路径完全一致。
- miss 写入：`_store_cache_entry` 在 `cache` 同卷创建 `.tmp-<stage>-<key12>-<pid>-<uuid>`，复制输出、计算 size/SHA-256 与统计、写 manifest，再用 `_validate_cache_entry` 校验 staging，最后 `os.replace(tmp_dir, final_dir)` 原子发布。若 final 已存在且有效则保留已有条目；若 final 存在但无效，先移到 `quarantine/<stage>/…` 再原子替换。
- 错误回退：`_cache_open`、key 构造、查找/校验/复制、统计、写缓存全部有 try/except：失败打印 `WARNING: ...` 并走正常计算（不崩）。`_cache_open` 若发现 `cache_dir` 位于 `feature_dir` 内（或等于）会拒绝启用缓存并 warning，避免与 `--clean` 语义冲突；`--clean` 仍只清理当前 `feature_dir`，不触碰独立 `cache_dir`。
- 默认路径保持：`_cache_open` 只在 `args.cache_dir` 为真时调用；不传时 `feature_dir` 清理/创建、`detect_aliked`、`match_with_lightglue` 和输出与原来一致（见 §5）。

---

## 2. 验证设置

- 数据与配置：ETs（22 图，231 exhaustive pairs）；`--resize-to 1024 --cluster-mode auto --min-modularity 0.35 --cpu-threads 4 --gpu-pace 1.0 --clean --skip-score`；各 case 独立 `--workdir work/experiments/EXP-015_tmp/<case>`；共享 `--cache-dir work/experiments/EXP-015_tmp/cache`（Case 1 前清空）。Case 1/2/3 特征 2048（匹配阈值 15/15/45）；Case 4 特征 4096、阈值 15；全部 `--clean --skip-score`。
- 监控：复用 `work/experiments/EXP-012_monitor.py`（`--sample-interval 0.5`，`--gpu-util-abort 80 --gpu-abort-samples 3`，`--timeout 240`），通过 `tools/run_env.ps1` 启动；`OMP_NUM_THREADS=MKL_NUM_THREADS=4`；wall = monitor `elapsed_s`（PowerShell/Python 入口→退出，含 startup/exit；与 EXP-014 口径一致），阶段时间来自 `run_local.py` 打印 + monitor 事件时间戳片段。
- 环境：Python 3.10.20 / Windows；torch 2.12.0、kornia 0.8.2、lightglue 0.0、h5py 3.12.1、numpy 2.2.5（dist 元数据）、pycolmap 3.11.1、psutil 7.2.2；`run_local.py` 最终 SHA-256 `d0a32f45…`。
- 验证脚本：`work/experiments/EXP-015_cache_integration.py` 提供 `run` / `analyze` / `all` / `cleanup`；本次最终运行命令为 `tools\run_env.ps1 -W ignore::FutureWarning -u work\experiments\EXP-015_cache_integration.py all`（先 `run` 顺序执行 Case 1–4 + 默认回归，`analyze` 汇总并运行进程内 unit checks）。
- 默认回归基线：在修改 `run_local.py` **之前**，用原版跑 `--dataset ETs --num-features 1024 --resize-to 1024 --min-matches 15 --max-images 8 --cluster-mode auto --min-modularity 0.35 --cpu-threads 4 --gpu-pace 1.0 --clean --skip-score --workdir …/default_before`（`default_before`，7.131 s，6/8 注册，3061 matches）；修改后以同参数/新 workdir 跑 `default_after`（不传 `--cache-dir`）。

---

## 3. 端到端结果（最终受控运行）

### 3.1 总表

| Case | 配置变化 | wall (s) | 打印阶段时间 (s)：detect / match / RANSAC / recon | 缓存事件（key 前缀） | 总匹配 / pair / keypoints | 注册 / 图聚类 | GPU avg/max (%) | CPU avg/max (%) | RSS max (MB) |
|---|---|---:|---|---|---|---:|---|---:|---:|---:|
| Case 1 Cold | 2048, min15, 空缓存 | **32.184** | 1.9 / 11.1 / 0.1 / 15.8 | feature **MISS** `0ee6e74e…`→STORED; match **MISS** `59c69b9f…`→STORED | 40,992 / 203 / 45,056 | 22/22; th80, scenes2, out3, mod .436 | 13.94 / 37.0 | 10.83 / 25.5 | 2,191.8 |
| Case 2 Warm | 同 Case 1，新 workdir | **8.699** | 0.1 / 0.0 / 0.1 / 5.2 | feature **HIT** `0ee6e74e…`; match **HIT** `59c69b9f…` | 40,992 / 203 / 45,056 | 22/22; th79, scenes2, out3, mod .436 | 6.18 / 7.0 | 11.32 / 21.7 | 626.7 |
| Case 3 Inval A | 只改 min_matches 45 | **19.868** | 0.1 / 11.3 / 0.1 / 5.1 | feature **HIT** `0ee6e74e…`; match **MISS** `5d39e950…`→STORED | 38,101 / 101 / 45,056 | 22/22; th80, scenes2, out3, mod .469 | 21.13 / 38.0 | 9.80 / 18.8 | 1,504.2 |
| Case 4 Inval B | 只改 num_features 4096 | **36.148** | 2.0 / 22.5 / 0.1 / 8.3 | feature **MISS** `01d80f3b…`→STORED; match **MISS** `f2f633c3…`→STORED | 68,914 / 157 / 89,943 | 22/22; th74, scenes2, out3, mod .474 | 30.76 / 50.0 | 12.51 / 26.4 | 2,182.2 |
| 默认回归 | 无 `--cache-dir`，max-images 8, 1024 | 6.087（基线 7.131） | 1.2 / 1.2 / 0.0 / 0.3 | 无 `[cache]` 行（OFF/OFF） | 3,061 / 27 / 8,192 | 6/8; 保留 COLMAP maps | 11.67 / 32.0 | 12.40 / 22.0 | 2,160.3 |

- Case 1→2：**32.184 → 8.699 s，节省 23.485 s（72.97%），加速 3.70×**。Cold 的特征+匹配 GPU 阶段 wall 约 13.0 s（1.9+11.1），Warm 仅 0.1 s（缓存校验+复制）即跳过两阶段；剩余主要是导入/DB/RANSAC ~0.5 s 与 COLMAP 重建。
- Warm 事件时间戳分段（monitor `line_events`）：startup→dataset 2.142 s，pairs→feature 完成 0.053 s，feature→match 完成 0.119 s，match→imported 0.262 s，imported→RANSAC 0.078 s，**RANSAC→reconstruction 完成 5.161 s**，reconstruction→wrote 0.012 s，wrote→退出 0.872 s（合计约 8.699 s）。可见 warm 实际剩余时间的 **~59%（5.2/8.7 s）是 COLMAP 重建**，cache 命中/复制仅约 0.17 s。
- Cold 事件分段：startup 2.097 s，pairs→feature 完成 1.932 s，feature→match 完成 11.185 s，match→imported 0.265 s，imported→RANSAC 0.079 s，RANSAC→recon 完成 15.753 s，post 0.011 s，退出 0.862 s。
- **重建方差提醒**：最终运行 Warm 重建落在 5.2 s 的快分支；开发期间同配置一次早期验证曾落在 18.6 s 慢分支（warm wall ≈21.9 s）。因此 3.70×/72.97% 是本次最终受控运行的结果，不应外推为稳定保证；确定性结论是“特征提取 + LightGlue 两阶段被跳过，剩余时间由 DB/RANSAC 与随机重建主导”。（早期观察未包含在最终结果 JSON 中，仅作为工程提醒。）

### 3.2 日志证据（`EXP-015_validation.log` 同源）

**Case 1 Cold**
```text
[cache] enabled dir=work/experiments/EXP-015_tmp/cache
[cache] feature key=0ee6e74e8e85cd88... keygen=0.01s
[cache] feature MISS key=0ee6e74e8e85cd88... reason=not_found
[cache] feature STORED key=0ee6e74e8e85cd88... keypoints=45056 images=22 compute=1.87s store=0.05s
feature detection 1.9s
[cache] match key=59c69b9f1fd89709... keygen=0.00s
[cache] match MISS key=59c69b9f1fd89709... reason=not_found
[cache] match STORED key=59c69b9f1fd89709... total_matches=40992 stored_pairs=203 compute=11.05s store=0.02s
feature matching 11.1s, total matches 40992
```
**Case 2 Warm**（无 ALIKED/LightGlue tqdm，无 `Loaded LightGlue model`）
```text
[cache] feature key=0ee6e74e8e85cd88... keygen=0.01s
[cache] feature HIT key=0ee6e74e8e85cd88... keypoints=45056 images=22 verify_copy=0.04s
feature detection 0.1s
[cache] match key=59c69b9f1fd89709... keygen=0.00s
[cache] match HIT key=59c69b9f1fd89709... total_matches=40992 stored_pairs=203 verify_copy=0.01s
feature matching 0.0s, total matches 40992
```
**Case 3 Invalidation A**（只重匹配）
```text
[cache] feature HIT key=0ee6e74e8e85cd88... keypoints=45056 images=22 verify_copy=0.04s
feature detection 0.1s
[cache] match key=5d39e950c761cca1... keygen=0.00s
[cache] match MISS key=5d39e950c761cca1... reason=not_found
[cache] match STORED key=5d39e950c761cca1... total_matches=38101 stored_pairs=101 compute=11.28s store=0.01s
feature matching 11.3s, total matches 38101
```
**Case 4 Invalidation B**（特征+匹配均重算）
```text
[cache] feature key=01d80f3bec1f83d1... keygen=0.01s
[cache] feature MISS key=01d80f3bec1f83d1... reason=not_found
[cache] feature STORED key=01d80f3bec1f83d1... keypoints=89943 images=22 compute=1.96s store=0.08s
feature detection 2.0s
[cache] match key=f2f633c394a22461... keygen=0.00s
[cache] match MISS key=f2f633c394a22461... reason=not_found
[cache] match STORED key=f2f633c394a22461... total_matches=68914 stored_pairs=157 compute=22.44s store=0.02s
feature matching 22.5s, total matches 68914
```

### 3.3 缓存目录演化

| 时点 | features 条目数 | matches 条目数 | 新增（前缀） |
|---|---:|---:|---|
| Case 1 Cold 后 | 1 | 1 | F `0ee6e74e…`、M `59c69b9f…` |
| Case 2 Warm 后 | 1 | 1 | 无（两 HIT，命中只读/复制，不重写缓存） |
| Case 3 后 | 1 | 2 | 仅新 M `5d39e950…`（feature HIT 复用） |
| Case 4 后 | 2 | 3 | 新 F `01d80f3b…` + 新 M `f2f633c3…` |
| 默认回归后 | 2 | 3 | 无（无 `--cache-dir`） |

- 每个缓存条目均通过 manifest + size + 全量 SHA-256 校验；`cache_final` 中所有 `outputs[...].matches_manifest == true`。最终 2 个 feature 条目 + 3 个 match 条目均保存在 `EXP-015_results.json.cache_final`；其 manifest 原件（含完整 `key_fields`/ordered images 指纹/provenance）已复制保留到 `work/experiments/EXP-015_tmp/cache_manifests/`（5 个 manifest + README，共约 23 KB）。

---

## 4. 正确性与数据一致性

### 4.1 逐位哈希与结构统计

| 文件 / 指标 | Case 1 Cold | Case 2 Warm | 缓存条目（F1 / M1） | 结论 |
|---|---|---|---|---|
| `keypoints.h5` (2048) | 370,688 B `500db9151034a34502d98eefa4269defdfe3b3de4437fdf744b3940b743bde96` | 同左 | F1 同左 | 逐位一致 |
| `descriptors.h5` (2048) | 23,078,912 B `4b3d4584ab80a2f6d3bda4f54962a8a1c2dcffe2618e1d03140533601e16aac3` | 同左 | F1 同左 | 逐位一致 |
| `matches.h5` (2048, min15) | 755,040 B `4f91f5ac4a8b5775dbd667a0d4facfd51517437f159d2e083167265cebb5495a` | 同左 | M1 同左 | 逐位一致 |
| 总 keypoints / 每图 | 45,056；全部 2048（22 图） | 同左 | stats 同左 | 一致 |
| matches：stored pairs / total / min-median-max | 203 / 40,992 / 15–44–1,405 | 同左 | stats 同左 | 一致 |
| DB 导入：images / keypoints_total / matches_total | 22 / 45,056 / 40,992 | 22 / 45,056 / 40,992 | — | 完全一致 |
| DB two-view inliers total（RANSAC 后） | 39,022 | 39,029 | — | 轻微随机差（非缓存差异） |
| `colmap.db` SHA-256 / `submission_ETs.csv` SHA-256 | `a68b45c7…` / `d6df932b…` | 不同（重建/位姿浮点随机） | — | 见 §4.2 |
| 注册 / 图聚类 / submission 场景汇总 | 22/22；th80, scenes2, out3, mod .436；`cluster0=10, cluster1=9, outliers=3` | 22/22；th79, scenes2, out3, mod .436；`cluster0=10, cluster1=9, outliers=3` | — | 定性/汇总一致 |

- Case 1/2 的 h5 结构检查（脚本 `inspect_h5`）全部通过：22 图 keys 与 train_labels ETs 集合一致；`keypoints.h5`/`descriptors.h5` key 集、行数一致；dims `[2]`/`[128]`；dtype `float32`；matches dtype `int64`；无低于 `min_matches` 的 pair、无负索引/越界索引/重复无序 pair。
- Case 3（min_matches=45）：`keypoints.h5`/`descriptors.h5` 与 Case 1 完全相同（feature HIT）；`matches.h5` 667,672 B `51877d6e769534f319f9599f3e74f2a2374916e80ba9a2f1dd3e1928f6c6abdd`，38,101 matches / 101 stored pairs，per-pair min=45、median=215、max=1,405；DB matches=38,101。
- Case 4（4096）：`keypoints.h5` 729,784 B `a5b3f9aca75ede5b693c6d5ece6b120b06ff8b8e7718649757f53f6151c98758`；`descriptors.h5` 46,061,056 B `00fb6835fed564f03a663442c0ad46062750f6dbab5e127ca553404411ac92e0`；`matches.h5` 1,182,704 B `022876f4ae21be7ada4fb94d900f7d1e7daa647b2c5e435220bfc4fdc87c80f5`；均与 EXP-014 记录的静态 `work/featureout/ETs`（4096）**逐位一致**；89,943 keypoints、68,914 matches / 157 pairs（per-pair min15/median53/max2681）；DB images=22、keypoints=89,943、matches=68,914。说明当前环境/代码冷启动可复现 EXP-014 静态特征/匹配，也反证缓存没有污染或改写特征/匹配结果。
- 源/数据保护：`source_before.json` 与 `source_after.json` 比较，`work/featureout/{ETs,stairs}` 的 `keypoints.h5/descriptors.h5/matches.h5/colmap.db` 与 `data/train_labels*.csv`/`train_thresholds*.csv` 的 SHA-256/size/mtime 全部未变；且 `work/featureout` 8 个文件哈希与 EXP-014 静态记录全部一致；`work/featureout/colmap.db` 未被任何运行改动。

### 4.2 随机性与“结果一致”的口径

- `run_local.py` 的 DB 导入/图聚类/写回是确定的，但 `pycolmap.match_exhaustive`（RANSAC 两视图几何验证）和 `incremental_mapping` 是随机的。Case 1/2 输入 h5 逐位相同，但：
  - `colmap.db` 字节哈希不同，two-view inlier 总数 39,022 vs 39,029（~0.02% 级波动）；两张表 images/cameras/keypoints_total/matches_total 完全相同；
  - submission 浮点字节不同（RANSAC/重建位姿微差），但场景计数汇总完全一致（`cluster0=10, cluster1=9, outliers=3`，19 张非离群，注册 22/22）。
- 这与 EXP-014 已量化的结论一致：**缓存只保证特征/匹配逐位一致；重建/RANSAC 的随机性不可归因于缓存，也不应作为缓存正确性失败。** 因此脚本把 `case1_case2_colmap_db_exact_equal` 与 `case1_case2_submission_exact_equal` 记录在 `correctness.stochastic_observations` 而不纳入必需的 `all_checks_pass`；必需的 bitwise h5、DB 计数、总匹配数、key 关系、HIT/MISS 流程均通过。
- Submission 语义说明：`scene=outliers` 仅表示 `cluster=None`（例如图聚类未覆盖但已在 COLMAP map 注册的图），其 `rotation_matrix/translation_vector` 仍可保留 COLMAP 位姿而非 `nan`（Case 1/2/3/4 均有此情况）；这是原 `run_local.py` 的既有行为，验证只记录不修改。

### 4.3 单元测试（进程内，`unit_checks`）

| 类别 | 检查 | 结果 |
|---|---|---|
| 默认参数 | `parse_args()`（空 argv）`cache_dir is None` | ✅ |
| feature key 敏感性 | 改 `num_features` / `resize_to` / `dataset` / 反转图片顺序 均使 key 变化；必需字段与 `detection_threshold=0.01`、ALIKED 权重 SHA-256 存在 | ✅ |
| match key 敏感性 | 改 `min_matches` / `device=cuda→cpu`（`mp` true→false）/ `feature_key` / 截短 pair 列表 均使 key 变化；matcher config、231 pair 数存在 | ✅ |
| 缓存 key_fields 可复算 | `sha256(canonical(key_fields)) == key` | ✅（命中校验路径） |
| 文件损坏/修复 | 篡改缓存 `keypoints.h5` 同 size 字节 → `sha256_mismatch:keypoints.h5` 拒用、不复制；重新计算写入后校验通过，坏条目进入 `quarantine/features/` | ✅ |
| manifest 统计/字段篡改 | 改 `stats.total_matches` → `stats_mismatch:total_matches`；改 `key_fields` → `key_fields_mismatch`；重写均恢复有效 | ✅ |
| 匹配缓存损坏 | 给 `matches.h5` 追加 1 字节 → `size_mismatch:matches.h5` 拒用；重写恢复 | ✅ |
| `--clean` 保护 | `cache_dir = feature_dir/cache` 时 `_cache_open` 返回 `None` 且不创建目录，捕获 warning `inside feature_dir` | ✅ |

Unit checks 全部通过；`all_unit_checks_pass=True`。

---

## 5. 默认路径回归（不传 `--cache-dir`）

- `--help`：退出码 0，出现 `--cache-dir CACHE_DIR`，说明含 `disabled by default`；`parse_args()` 默认 `cache_dir=None`。
- 修改前原版 `run_local.py`（EXP-014 哈希 `7dce3e4c…`）跑 `default_before`：wall 7.131 s，3061 matches，6/8 注册，1 map。修改后最终版跑 `default_after`（无缓存参数）：wall 6.087 s，3061 matches，6/8 注册，1 map。
- 对比结果（`default_path`）：
  - 关键日志行（dataset/pairs/feature detection/feature matching/imported/RANSAC/reconstruction/registered/graph clustering/wrote）**归一化结构完全一致**；`[cache]` 行数前后均为 **0**。
  - 输出文件集合完全一致：`featureout/ETs/{keypoints.h5,descriptors.h5,matches.h5,colmap.db}`、`featureout/ETs/colmap_rec_aliked/0/{cameras.bin,images.bin,points3D.bin}`、`submission_ETs.csv`。
  - h5 逐位一致：`keypoints.h5` `8d82294e…`、`descriptors.h5` `0f990ae0…`、`matches.h5` `0f521e31…`（修改前后 SHA-256 相等）；total matches 均为 3,061。
  - submission 汇总一致（8 行；`outliers=2, cluster0=6`；注册 6/8），浮点字节不同 `c3948689…` vs `a0238b42…`（COLMAP 随机性，非缓存/参数逻辑变化）。
- 结论：不传 `--cache-dir` 时旧路径行为、日志/输出格式和特征/匹配结果未受影响；唯一可见接口变化是 `--help` 增加可选 `--cache-dir`。

---

## 6. 资源使用与约束

| Case | 采样数(0.5s) | CPU 系统 avg/max (%) | RSS max (MB) | GPU util avg/max/min (%) | VRAM max (MiB) | GPU guard |
|---|---:|---:|---:|---|---:|---|
| Case 1 Cold | 63 | 10.83 / 25.5 | 2,191.8 | 13.94 / 37.0 / 0.0 | 4,803 | 未触发 |
| Case 2 Warm | 17 | 11.32 / 21.7 | 626.7 | 6.18 / 7.0 / 6.0 | 1,718 | 未触发 |
| Case 3 Inval A | 39 | 9.80 / 18.8 | 1,504.2 | 21.13 / 38.0 / 5.0 | 2,108 | 未触发 |
| Case 4 Inval B | 71 | 12.51 / 26.4 | 2,182.2 | 30.76 / 50.0 / 5.0 | 4,703 | 未触发 |
| 默认回归 | 12 | 12.40 / 22.0 | 2,160.3 | 11.67 / 32.0 / 6.0 | 4,750 | 未触发 |

- 所有 case GPU 利用率峰值最高 50.0%，远低于 80%；Warm 只有空闲基线活动（6–7%，显存 1,718 MiB 接近/低于本机空闲基线），没有模型加载/LightGlue 调用（日志无 `Loaded LightGlue model`、无 tqdm）。
- 线程环境：`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`--cpu-threads 4`；`--gpu-pace 1.0`。同一时间仅运行一个 case。
- Cold/Case4 的 CPU 系统占用峰值仅 25–26%，因为 GPU 阶段含 pacing 休眠，整体负载低；Warm RSS 约 0.63 GB（Cold 约 2.19 GB，不含 ALIKED/LightGlue 模型与 CUDA context）。
- 时间预算：最终 `run` 顺序执行 5 个 case 的累计 monitor wall 为 32.184 + 8.699 + 19.868 + 36.148 + 6.087 = **102.986 s**（约 1.7 min）；加上 monitor/分析/单元测试/清理总执行约 2–3 分钟，满足 3–4 分钟目标。

---

## 7. 发现的问题、细节与工程结论

1. **命中路径的完整校验成本很低但非零**：Warm 中 feature 校验+复制 0.04 s（45056×[2]+45056×128 float32，23.4 MB h5）、match 校验+复制 0.01 s；总计 <0.2 s（含 keygen 0.01 s + 两次材料化）。对 ETs 规模缓存收益（跳过 13 s GPU 阶段）远大于开销；N=1300 时需要重新评估全量 SHA-256 成本（EXP-014 估算 45–55 MiB 约 0.06 s，N=1300 特征可达数 GiB，需配额/可选 fast verify）。
2. **h5 key 顺序的新发现/对 EXP-014 推断的修正**：本次冷启动 `run_local.py` 按 `train_labels` 顺序写 h5，但读回 `list(h5.keys())` 时仍是**字典序**（Case 1/4 实读 keys 均为 alpha 顺序）；且 Case 4（4096，未排序 train_labels 顺序）的 h5 文件与 EXP-014 静态 `featureout/ETs` **逐位相同**。这说明 EXP-014 观察到的“静态 h5 key 字母序”主要是 h5py 默认 root group 迭代顺序（`track_order=False`）的结果，而非当时推断的“静态流程单独按名排序”。**工程处理不变且更稳妥**：feature key 仍显式纳入**有序 train_labels 图片清单 + 内容指纹**（顺序变化 key 变化，单元测试已证）；match key 纳入**有序 pair 列表 hash**（含索引+文件名），因此不依赖 h5 读取顺序，也不会误用不同遍历顺序/子集/短列表配置。
3. **Warm 剩余时间由重建主导**：最终 warm 8.699 s 中 5.2 s 为 COLMAP 重建（约 60%），加上 startup 2.14 s / exit 0.87 s / DB+RANSAC 0.47 s；若只重复运行同配置，缓存收益上限受重建随机分支支配（早期观测曾见 18.6 s 重建）。**下一步若要稳定的 3–5× 迭代加速，需要复用/控制重建中间态（固定 maps 的 attempt 缓存、重建预算/重试策略），而不是继续压缩特征/匹配缓存。**
4. **`--clean` 与缓存隔离**：`--clean` 仍只清理 `<workdir>/featureout/<dataset>`；独立 `--cache-dir` 不受影响（Case 2/3/4 每次 `--clean` + 新 workdir 后仍 HIT 即是实测证据）。若用户误把 `cache_dir` 放到 `feature_dir` 内，`_cache_open` 会 warning 并禁用缓存而非改变 `--clean` 语义或误用脏数据。
5. **配置变化自动失效已验证**：`min_matches` 变化仅使 match key 变化（Case 3: F HIT / M MISS）；`num_features` 变化使 feature key 变化并级联 match key 变化（Case 4: F MISS / M MISS）。`--resize_to`、`detection_threshold`、图片顺序/内容指纹、device、ALIKED 权重/库版本、pair 列表、matcher 配置/代码哈希均在 key 中（单元测试覆盖其中关键项）。
6. **数据/缓存未被污染**：所有 case 使用 `EXP-015_tmp` 下的独立 workdir；`work/featureout` 与 `data/*.csv` 前后哈希/mtime 完全不变；`--skip-score` 避免写 `data/train_labels_*`。缓存命中时只读缓存条目（不修改 manifest/缓存文件），miss 才在 staging 目录写新条目后原子 rename。

### 限制

- 每个 case 仅 1 次最终受控运行；COLMAP 增量重建随机性会使 wall 与注册/图阈值在运行间波动（尤其 Warm 的快/慢分支），因此加速比应结合 GPU 阶段跳过时间与重建方差解读，不能当作稳定均值。
- 未实现 LRU/配额淘汰与过期 `.tmp` 自动清理；当前只按 key 累积，需要手动清理或后续加配额。
- 命中校验始终全量 SHA-256 + h5 统计扫描，没有 `fast` 模式；小数据集合适，N=1300 需再评估。
- key 含精确 `device` 字符串、ALIKED 权重哈希与库版本；跨 GPU/驱动/包版本会保守 miss（安全但复用率降低）。
- 损坏/统计篡改/字段篡改/重写自愈与 `--clean` 保护通过进程内单元测试覆盖；未单独再跑一个“损坏缓存 + 完整 pipeline”的 GPU 端到端 case（为节省时间预算）；但相同校验/重写函数已在 `run_local.py` 中直接调用并有单元测试证据。
- 未做 Kaggle/隐藏测试集验证；本地缓存目录与隐藏测试数据持久化问题不在本实验范围。

---

## 8. 产物、清理与复现

**产物（`work/experiments/`）**

- `EXP-015_cache_integration.py`（验证/汇总脚本，78,894 B，SHA-256 `441ea518ea49fb883196fc81e47cfee4bb387c5db81f741551c27a22cf5e7e2f`）
- `EXP-015_validation.log`（可读验证日志，含每个 case 的阶段/资源/缓存日志、哈希/统计、正确性/单元/默认/保护结果）
- `EXP-015_results.json`（完整结构化结果：环境、provenance、case 结果、timings、cache_final/evolution、correctness、unit_checks、default_path、source_guard、observations、anomalies、limitations、cleanup）
- `EXP-015_report.md`（本文件）
- `EXP-015_tmp/`：大文件已清理（**删除 61 个文件，205.74 MiB**，含 cache、各 case `featureout`/`colmap.db`/重建产物/submission）；保留 **31 个小文件，约 538 KB**：各 case 的 `run.log`、`monitor_summary.json`、`monitor_cli_output.txt`、`cache_snapshot_after.json`、`source_before/after.json`、`run_commands.json`、`cache_manifests/`（5 个 manifest + README）以及 `default_before` 基线日志/摘要。
- `learning/experiments/EXPERIMENT_LOG.md`：追加 EXP-015 一行（状态“已完成，结果待讲解”）。

**最终复现命令（项目根目录，PowerShell；一次一个 case；脚本 `all` 会自动顺序运行 + 分析）**

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& tools\run_env.ps1 -W ignore::FutureWarning -u work\experiments\EXP-015_cache_integration.py all
# 需要仅重算分析（保留已运行产物时）：
& tools\run_env.ps1 -W ignore::FutureWarning -u work\experiments\EXP-015_cache_integration.py analyze
# 清理大文件（保留日志/JSON/manifest；会更新 results.cleanup）：
& tools\run_env.ps1 -W ignore::FutureWarning -u work\experiments\EXP-015_cache_integration.py cleanup
```

**示例：单独运行带缓存 pipeline（Case 2 Warm 等价命令）**

```powershell
& tools\run_env.ps1 -W ignore::FutureWarning -u run_local.py `
  --dataset ETs --num-features 2048 --resize-to 1024 --min-matches 15 `
  --cluster-mode auto --min-modularity 0.35 --cpu-threads 4 --gpu-pace 1.0 `
  --clean --skip-score `
  --cache-dir work\experiments\EXP-015_tmp\cache `
  --workdir work\experiments\EXP-015_tmp\case2_warm
```

> 注：`EXP-015_results.json`/`EXP-015_validation.log` 为最终代码（`run_local.py` SHA-256 `d0a32f45…`）下 `all` 运行的最终结果；`EXP-015_cache_integration.py` 在运行后未再修改。实验期间未提交 Kaggle、未触碰 `data/`、未修改 `learning/notes/`、`learning/PROGRESS.md`、`learning/experiments/INITIAL_REVIEW.md`、`learning/experiments/EXPERIMENT_SESSION.md` 或其他核心文件。
