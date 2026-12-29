# EXP-026 报告：Task A 本地离线特征/匹配/重建模型可行性探测 + Task B `--camera-model` 接入 `run_local.py` 与端到端验证

> 状态：**已完成，结果待讲解**。
> 日期：2026-12-22（本地时区，UTC+8）｜项目：`E:\code\cv_practice\projects\imc2025`
> 目的：Task A 只读盘点当前本地离线环境可直接使用的特征/匹配/重建模型权重与 CLI，避免盲目大下载；Task B 将 EXP-023/025 已验证的 `simple-radial` 相机模型以可选参数 `--camera-model` 接入 `run_local.py`，默认保持 `simple-pinhole`/原行为不变，并在 ETs 4096 特征上做 Cold/Warm 端到端验证。
> 边界：未提交 Kaggle；未修改 `third_party/*`、`learning/notes/`、`learning/PROGRESS.md`、`learning/experiments/INITIAL_REVIEW.md`、`learning/experiments/EXPERIMENT_SESSION.md`、`work/featureout/`、`data/`；只修改 `run_local.py`（+可选 `--camera-model` 与调用传递）、写入 `work/experiments/EXP-026_*`、追加 `learning/experiments/EXPERIMENT_LOG.md` 一行 EXP-026。实验前后受保护文件与 `data/`、`work/featureout/` 的 size/mtime/sha256 全部一致。

---

## 0. 结论摘要

1. **Task A（本地离线能力）**：当前离线环境**可用的特征/匹配组合只有 ALIKED（`aliked-n16.pth`）+ LightGlue-ALIKED（`aliked_lightglue_v0-1_arxiv.pth`）**——正是 `run_local.py` 当前 baseline 所用权重，均在 `~/.cache/torch/hub/checkpoints` 中且校验可读（另有 kagglehub 重复副本）。**SIFT（OpenCV，无需权重）可用**，可配传统描述子匹配，但 **SIFT+LightGlue 的权重缺失**。**SuperPoint、DISK、DoGHardNet/其他 LightGlue 配对、GIM、MASt3R/DUSt3R/CROCO、VGGT 均不能在当前离线环境直接替换运行**（缺权重/缺包/缺 `transformers`/无 HF 缓存）；**GLOMAP、COLMAP CLI、OpenMVG、OpenMVS 均无可用 CLI 或包**（只有 `pycolmap 3.11.1` Python 绑定提供 `incremental_mapping`/`match_exhaustive` 等，重建模型替换只能走 pycolmap API，且本机无 cmake/ninja/MSVC cl 编译链）。未运行任何替代模型实验；离线可试的候选（ALIKED+LightGlue 变体、SIFT+传统匹配、ALIKED+最近邻）留待下一批。
2. **Task B 接入完成且默认回归通过（C1 ✅）**：`run_local.py` 仅新增可选参数 `--camera-model {simple-pinhole,simple-radial}`（默认 `simple-pinhole`）并把 DB 导入的硬编码 `"simple-pinhole"` 替换为 `args.camera_model`（diff：+8/−1 行；39,441→39,735 B；SHA-256 `d0a32f45…`→`7225e533…`）。不传参数时旧版（改前副本）与新版默认小运行（ETs, `--max-images 8`, 1024 特征）的 normalized 关键日志 11 行完全一致、`[cache]` 行数均为 0、输出文件集合一致、三个 h5 逐位一致、total matches 均 3,061、DB 相机均 8 台 model 0、6/8 注册、1 map、确定性 DB 表哈希一致。单元检查 16/16 通过；非法 `--camera-model` 值（`opencv`/`pinhole`/`simple_pinhole`/`radial`/`SIMPLE-RADIAL`/空串）均被 argparse 以 exit code 2 拒绝。**camera model 不进入 feature/match 缓存 key**：pinhole/radial 两种设置下计算出的 4096 key 完全相同，且与 EXP-015 Case 4 的 `01d80f3b…`（feature）/`f2f633c3…`（match）逐字符一致；`detect_aliked`/`match_with_lightglue` 源码哈希不变。
3. **Warm radial 缓存命中且结果正确（C2 ✅）**：Case 3（`--camera-model simple-radial`，复用 Case 1 缓存）日志明确 `feature HIT`（`01d80f3bec1f83d1…`，verify_copy 0.07 s）与 `match HIT`（`f2f633c394a22461…`，verify_copy 0.01 s），**无任何 ALIKED/LightGlue tqdm 或 `Loaded LightGlue model`**；缓存条目保持 1 feature / 1 match（quarantine 0）；三个 case 的 `keypoints.h5`/`descriptors.h5`/`matches.h5` 逐位相同并与静态 `work/featureout/ETs` 4096 参考哈希一致（`a5b3f9ac…` / `00fb6835…` / `022876f4…`）；Case 3 的 DB 22 台相机全部 model 2 `simple-radial`（4 参数，k 初值 0.1），重建结果相机全部 `SIMPLE_RADIAL`，而 images/keypoints/nonzero_matches 表哈希与 Case 1 完全相同（仅相机表不同）。Case 2（显式 `simple-pinhole`）同样双 HIT，DB/重建相机均为 `SIMPLE_PINHOLE`。
4. **端到端性能与指标（ETs 4096，GPU pace 1.0，CPU 4 线程，`--skip-score` 后离线精确评分）**：
   - **Case 1 Cold + 默认（不传 `--camera-model` → simple-pinhole）**：wall **41.301 s**（detect 2.1 + match 20.3 + RANSAC 0.1 + recon 15.4 s；F/M 均 MISS→STORED，compute 1.96 s / 20.28 s）；**score 42.42% / mAA 26.92% / clusterness 100% / 22/22 注册 / 1 map**；GPU avg/max 19.8/53.0%，VRAM 4,264 MiB，RSS 2,180 MB。
   - **Case 2 Warm + 显式 simple-pinhole**：wall **11.348 s**（0.1 + 0.0 + 0.1 + 8.1 s；F/M HIT）；score **42.42% / mAA 26.92% / 100% / 22/22 / 1 map**；GPU max 2.0%（空闲级），VRAM 1,297 MiB，RSS 644 MB。Cold→Warm 省 29.95 s（72.5%，3.64×）。
   - **Case 3 Warm + simple-radial**：wall **14.185 s**（0.1 + 0.0 + 0.1 + 10.8 s；F/M HIT，无模型加载）；score **49.28% / mAA 32.69% / clusterness 100% / 22/22 / 1 map**；GPU max 1.0%（低于空闲基线 4.6% 均值），VRAM 1,282 MiB（空闲基线约 1,233 MiB），RSS 635 MB。
5. **预注册判据：C1 ✅、C2 ✅、C3 ❌ → 整体未全部通过（如实记录）**。Case 3 radial 相对 Case 1 pinhole 为 **+6.85 pp score / +5.77 pp mAA / clusterness 持平 100%**，**未达到预注册的“score 提升 >10 pp（且 mAA >10 pp）”**，且 **低于 EXP-023/025 历史 radial 5 次运行区间（score 59.46–63.16 / mAA 42.31–46.15）**与 EXP-023 radial 均值±3std 带（score [58.78, 65.10] / mAA [41.54, 48.20]）。本单次 radial 运行 22/22 全部注册、1 map、DB/重建相机与 h5 均正确，但 **ET 场景 mAA 0%**（命中 [2,3,3,3]，允许 3 个漏检 → 全部不计分；another_ET 60.71%，命中 [6,6,8,9]），ET 场景 9 台相机焦距分成两组（`et_et000–004` f≈277–309、f_ratio 0.36–0.40，`et_et005–008` f≈631–642、f_ratio 0.82–0.84）造成相机中心形状偏差，points3D 6,574 少于历史 radial（约 7,580）与 pinhole（7,482/7,555），重投影 0.784 px。没有证据表明这是接入错误（h5 逐位一致、DB 模型/重建相机正确、mapper 选项与 EXP-023/025 相同、无 LM 失败、C1/C2 全部通过），更符合 COLMAP 单次增量重建随机分支；但按预注册判据 **C3 不通过**，且未通过追加重跑“刷到通过”，诚实记录，建议下一批用多次重复（如 3+3）量化 warm radial 的稳定效应。
6. **资源与清理**：所有 5 次运行 GPU 峰值最高 53.0%（<80%，monitor guard 未触发）；`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`、`--cpu-threads 4`、`--gpu-pace 1.0`；同一时间只跑一个任务。临时大文件（缓存 + 5 个 workdir）**46 个文件、215,926,959 B（205.924 MiB）已清理**，保留小日志/JSON/manifest/提交 CSV 约 441 KiB + 4 个顶层结果/脚本文件与本报告；`run_local.py` 改动、`data/`、`work/featureout/` 与所有受保护文件完整性全部通过；无 Kaggle 提交。

---

## 1. Task A：本地离线特征/匹配/重建模型可行性清单

> 只读本地检查，无任何下载/长联网；探针脚本 `EXP-026_tmp/probe_taskA.py`、`probe_weights.py`，原始输出 `taskA_probe_output.json`、`taskA_weights_output.json`，整理清单 `EXP-026_taskA_inventory.json`（并嵌入 `EXP-026_results.json.taskA_inventory`）。

### 1.1 本地已装包与 CLI

| 项目 | 本地状态 |
|---|---|
| Python 环境 | `E:\anaconda3\envs\dlt-cp310-cuda130-torch212\python.exe`，Python 3.10.20（Windows 10 19045），GPU NVIDIA GeForce RTX 5070 12,227 MiB（空闲 util 4–6%，显存约 1,225–1,238 MiB） |
| 特征/匹配相关包 | `lightglue 0.0`、`kornia 0.8.2`、`torch 2.12.0`、`torchvision 0.27.0`、`timm 1.0.14`、`opencv-python-headless 4.13.0.92`（`cv2 4.13.0`，SIFT/ORB/AKAZE 可用）、`h5py 3.12.1`、`numpy 2.2.5`、`pycolmap 3.11.1`、`huggingface_hub 0.33.0`、`safetensors 0.5.3`、`kagglehub 1.0.2`、`kornia_rs 0.2.0` |
| 不可导入/不可用包 | `transformers` 未安装；`onnxruntime` 已装但 import 失败（DLL load failed）；`open3d`、`dust3r`、`croco`、`vggt`、`mast3r`、`glomap`、`pyceres`、`poselib`、`pyprogressive_x`、`triton`、`xformers` 均不可导入 |
| CLI | **缺失**：`colmap`、`glomap`、`openmvg`/`openMVG_main_SfM`、`openmvs`/`InterfaceCOLMAP`/`DensifyPointCloud`/`ReconstructMesh`/`TextureMesh`、`cmake`、`ninja`、`cl`（MSVC）、`gcc/g++`（在 PATH 与两个 conda env 内均未找到上述 SfM 二进制）｜**存在**：`git`、`nvidia-smi`、`nvcc`、`dotnet` |
| 重建可用路径 | 仅 `pycolmap 3.11.1` Python API：`incremental_mapping`、`match_exhaustive`、`match_sequential`、`match_spatial`、`match_vocabtree`、`verify_matches`、`Reconstruction`、`IncrementalPipelineOptions` 等；无 `pycolmap.cli` 模块、无 GLOMAP/全局 SfM 绑定 |

### 1.2 本地权重缓存（逐文件校验）

| 路径 | 大小 (B) | SHA-256（前 16 hex） | 校验结果 |
|---|---:|---|---|
| `~/.cache/torch/hub/checkpoints/aliked-n16.pth` | 2,738,091 | `5be8704840ed662d` | 合法 state_dict，76 keys（ALIKED 提取器，baseline 在用） |
| `~/.cache/torch/hub/checkpoints/aliked_lightglue_v0-1_arxiv.pth` | 47,632,827 | `d975e965b105311a` | 合法 state_dict，253 keys（LightGlue-ALIKED 匹配器） |
| `~/.cache/torch/hub/checkpoints/aliked_lightglue_v0-1_arxiv-pth` | 47,632,827 | `d975e965b105311a` | 与上一文件逐位相同的重复文件 |
| `~/.cache/kagglehub/models/oldufo/aliked/pytorch/aliked-n16/1/aliked-n16.pth` | 2,738,091 | `5be8704840ed662d` | 与 torch hub `aliked-n16.pth` 逐位相同 |
| `~/.cache/kagglehub/models/oldufo/lightglue/pytorch/aliked/1/aliked_lightglue.pth` | 40,894,464 | `50f90cff25dc5a53` | **不可用**：`torch.load` 失败 `PytorchStreamReader failed reading zip archive … failed finding central directory`（损坏/不完整） |
| `~/.cache/kagglehub/datasets/oldufo/imc2024-packages-lightglue-rerun-kornia/2.archive` | 33,554,432 | — | 32 MiB 未解包归档（缓存残留，未使用；未验证完整性） |

- 其他缓存：`~/.cache/huggingface`、`~/.cache/timm`、`~/.cache/kornia` 均不存在（无 HF/timm/kornia 缓存权重）；`~/.cache/gdown` 为空；在 `E:\code`、`E:\tmp`、`~/.cache`、`~/Downloads` 未发现其他可用于 SfM 的匹配/重建权重。
- 权重来源核查（读 site-packages 源码）：`lightglue.SuperPoint` 通过 `torch.hub.load_state_dict_from_url` 下载 `superpoint_v1.pth`；`lightglue.LightGlue(features=...)`/`kornia.feature.LightGlueMatcher` 下载 `{features}_lightglue_v0-1_arxiv.pth`（ALIKED 对应 `aliked_lightglue_v0-1_arxiv.pth`，本地已有）；`lightglue/kornia` 的 DISK 通过 `DISK.from_pretrained('depth'/'epipolar')` 从 `raw.githubusercontent.com/cvlab-epfl/disk` 下载 `depth-save.pth`/`epipolar-save.pth`；SIFT 提取器本身无需权重（`lightglue.SIFT` 默认 `backend=opencv`，`cv2.SIFT_create()` 实测可用）。

### 1.3 可用性矩阵（是否可在当前离线环境直接替换）

| 模型/工具 | 离线可用 | 证据与缺口 |
|---|---|---|
| **ALIKED（aliked-n16）** | ✅ | `lightglue.ALIKED` 默认 `model_name=aliked-n16`，权重本地已有（torch hub + kagglehub 相同副本）；仅 n16 已缓存，n16rot/n32 等变体无权重。baseline 在用。 |
| **LightGlue-ALIKED** | ✅ | `kornia.feature.LightGlueMatcher("aliked")` / `lightglue.LightGlue("aliked")` 所需 `aliked_lightglue_v0-1_arxiv.pth` 本地已有且校验完整。baseline 在用。 |
| **SuperPoint（+ LightGlue）** | ❌ | 代码在（`lightglue 0.0`），但 `superpoint_v1.pth` 与 `superpoint_lightglue_v0-1_arxiv.pth` 均不在本地缓存，需要联网下载 GitHub release。 |
| **DISK（+ LightGlue）** | ❌ | 代码在（lightglue/kornia），但 `depth-save.pth`/`epipolar-save.pth` 与 `disk_lightglue_v0-1_arxiv.pth` 缺失。 |
| **SIFT（OpenCV，无权重）** | ✅ | `cv2 4.13.0` 的 `SIFT_create`/`ORB_create`/`AKAZE_create` 可用；可配 BF/Lowe ratio（或 kornia `match_snn` 等）做无权重对照，属候选留待下一批。 |
| **SIFT + LightGlue** | ❌ | 提取器无权重可用，但 LightGlue-SIFT 匹配权重 `sift_lightglue_v0-1_arxiv.pth` 缺失，需下载。 |
| DoGHardNet / KeyNet-AffNet-HardNet / DeDoDe / LoFTR / 其他 kornia-lightglue 学习模型 | ❌ | 代码存在，但预训练权重均不在本地缓存。 |
| **GIM** | ❌ | 无包、无权重、无本地缓存，无 `transformers`。 |
| **MASt3R / DUSt3R / CROCO** | ❌ | `mast3r`/`dust3r`/`croco` 均不可导入，无 `transformers`/HF 缓存/权重。 |
| **VGGT** | ❌ | `vggt` 不可导入，`transformers` 未安装，无 HF 缓存/权重。 |
| **GLOMAP** | ❌ | 无 `glomap` Python 包/CLI 二进制；无 cmake/ninja/MSVC cl 无法本地编译；仅能使用 pycolmap 的 incremental mapper。 |
| **COLMAP CLI** | ❌ | PATH 与 conda env 内均无 `colmap` 可执行文件；仅 `pycolmap 3.11.1` Python 绑定。 |
| **OpenMVG / OpenMVS** | ❌ | 未找到任何二进制/包。 |

**Task A 结论**：当前离线环境**不能**直接做 SuperPoint/DISK/SIFT-LightGlue/GIM/MASt3R/VGGT 的特征/匹配替换，也**不能**直接换 GLOMAP/COLMAP CLI 重建器；无需新下载、下一批即可尝试的候选只有：① ALIKED(n16)+LightGlue 变体（如 LightGlue 早退阈值/原生 lightglue vs kornia matcher、不同 resize/特征数/检测阈值，权重已具备）；② SIFT（OpenCV，无权重）+ 传统描述子匹配（BF/Lowe ratio 等）；③ ALIKED 描述子 + 无权重最近邻/比值匹配。本任务未运行任何替代模型实验。

---

## 2. Task B：`run_local.py` 改动与默认回归

### 2.1 代码改动（最小 diff：+8 / −1 行）

改前 `run_local.py`：39,441 B，SHA-256 `d0a32f45383e3f21b514008463085c2a3469dc59ef76f13fa680b3ae4d8551f8`（与 EXP-015 最终版一致，副本存 `EXP-026_tmp/run_local_before.py`）；
改后：39,735 B，SHA-256 `7225e533e5a00b052109c77f31e0ba8e7d39c591cd1318c65b8262038542eefe`。

```diff
--- run_local_before.py
+++ run_local.py
@@ -581,6 +581,13 @@
         help="Optional persistent config-aware cache directory for ALIKED features and "
              "LightGlue matches (disabled by default; feature/key hit/miss logs are printed).",
     )
+    p.add_argument(
+        "--camera-model",
+        choices=["simple-pinhole", "simple-radial"],
+        default="simple-pinhole",
+        help="COLMAP camera model passed to h5_to_db.add_keypoints (default: simple-pinhole). "
+             "Does not affect feature/match cache keys.",
+    )
     return p.parse_args()
@@ -886,1 +893,1 @@ (DB 导入处)
-    fname_to_id = add_keypoints(db, feature_dir, images_dir, "", "simple-pinhole", False)
+    fname_to_id = add_keypoints(db, feature_dir, images_dir, "", args.camera_model, False)
```

- **选择集只暴露 `simple-pinhole` 与 `simple-radial`**（满足“至少包含”要求）。虽然 `h5_to_db.create_camera` 实际支持 `simple-pinhole`（model 0，3 参数）、`pinhole`（model 1，4 参数）、`simple-radial`（model 2，4 参数，k 初值 0.1）、`opencv`（model 4，8 参数），但 `h5_to_db` 自身 CLI 明确禁止 `opencv` 与 `single_camera=False` 同用（`run_local` 固定 `single_camera=False`），`pinhole` 未在本次验证范围且无需暴露，因此不列入，避免给出未验证/不自洽选项。单元检查用临时 SQLite DB 实测了 4 个模型的 `create_camera` 行为（`simple-pinhole`: model 0/3 参数；`pinhole`: 1/4；`simple-radial`: 2/4 且 k=0.1；`opencv`: 4/8），确认暴露的两个 choice 均受支持。
- **DB 导入处**：`run_local.py` 中硬编码 `"simple-pinhole"` 仅此 1 处（grep 确认），已替换为 `args.camera_model`，`single_camera=False` 保持不变。
- **未新增日志行**（保证默认日志与改前完全一致）；默认参数、`--help` 退出码 0 且出现 `--camera-model {simple-pinhole,simple-radial}` 与 `default: simple-pinhole`。

### 2.2 缓存逻辑不受影响

- 未改动任何缓存函数（`_build_feature_key_fields`、`_build_match_key_fields`、校验/存储/材料化逻辑均原样）；`camera_model` **不进入** feature key 字段或 match key 字段（单元检查确认两 key_fields 的 JSON 中均不含 `"camera_model"`）。
- 4096 特征配置（ETs，22 图，resize 1024，thr 0.01，min_matches 15，cuda）下分别以 `camera_model=simple-pinhole` 与 `simple-radial` 计算 key，两者完全相同，且等于 EXP-015 Case 4 的期望 key：
  - feature key：`01d80f3bec1f83d1fad0a88da3acffcd766c06f342e5e6d4b4b7027d55bb8111`（前缀 `01d80f3bec1f83d1`）
  - match key：`f2f633c394a22461f8c8c778e60f9d8e0fd833a0cbf70a217a56694c592a294c`（前缀 `f2f633c394a22461`）
- `inspect.getsource(detect_aliked)` 与 `inspect.getsource(match_with_lightglue)` 的 SHA-256 改前/改后相等（`cache_key_function_sources_unchanged=True`）。
- 实测缓存（Case 1 冷启动生成、Case 2/3 命中）的 key 前缀与上述一致；manifest 校验 `key_fields` canonical SHA-256 == key 为 True；manifest 的 `created_by.script_sha256` 记录新脚本哈希 `7225e533…`（仅 provenance，不参与 key/校验），`provenance` 字段不包含 camera model。缓存条目原件 manifest 已复制保留在 `EXP-026_tmp/cache_manifests/`。

### 2.3 默认回归（改前副本 vs 改后，不传 `--camera-model`、不传 `--cache-dir`）

命令参数：`--dataset ETs --num-features 1024 --resize-to 1024 --min-matches 15 --max-images 8 --cluster-mode auto --min-modularity 0.35 --cpu-threads 4 --gpu-pace 1.0 --clean --skip-score --workdir …/default_{before,after}`（cwd=项目根，经 `tools/run_env.ps1`）。

| 检查项 | 改前 `default_before` | 改后 `default_after` | 结论 |
|---|---|---|---|
| `parse_args([])` 默认值 | 全默认 | 仅新增 `camera_model='simple-pinhole'`，其余逐字段相等 | ✅ |
| 显式 `--camera-model simple-radial` | — | 仅 `camera_model` 变，其余默认不变 | ✅ |
| 非法值（6 种） | — | 全部 SystemExit code 2；`--help` 退出码 0 | ✅ |
| normalized 关键日志行 | 11 行（dataset/pairs/detect/match/imported/RANSAC/reconstruction/registered/graph clustering/wrote） | 同左 11 行，逐行相等 | ✅ |
| `[cache]` 行数 | 0 | 0 | ✅ |
| 输出文件集合（workdir 相对） | 8 个：h5×3、`colmap.db`、`colmap_rec_aliked/0/{cameras,images,points3D}.bin`、`submission_ETs.csv` | 同左 8 个 | ✅ |
| `keypoints.h5` / `descriptors.h5` / `matches.h5` SHA-256 | `8d82294e…` / `0f990ae0…` / `0f521e31…` | 完全相同（且与 EXP-015 默认回归记录一致） | ✅ 逐位一致 |
| total matches | 3,061 | 3,061 | ✅ |
| DB 相机 | 8 台，全部 model 0 `simple-pinhole` | 8 台，全部 model 0 | ✅ |
| DB 确定性表（cameras/images/keypoints/nonzero matches 哈希） | `eaf88d13…`/`a555666f…`/`2b72e42c…`/`499af641…` | 全等 | ✅ |
| 注册 / maps / 提交场景汇总 | 6/8；1 map；`cluster0=6, outliers=2` | 6/8；1 map；`cluster0=6, outliers=2` | ✅ |
| 随机性部分（不作为失败） | tvg 内点 2,741/22 非零对；submission sha `5256cc80…` | tvg 内点 2,755/23 非零对；submission sha `c3480d1d…` | RANSAC/COLMAP 随机，与 EXP-015 口径一致 |

**C1 = 通过**（单元检查 16/16 + 默认回归全部结构性检查通过）。

---

## 3. 端到端验证设置

- **预注册**：在首个运行前写入 `EXP-026_tmp/pre_registration.json`（UTC `2026-12-22T05:29:32+00:00`；运行阶段 `05:29:34→05:30:54`），判据/用例/评分口径运行中未改动。
- **用例与命令**（均经 `tools/run_env.ps1`，cwd=项目根，环境 `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=NUMEXPR_NUM_THREADS=4`，顺序执行、同一时间仅 1 个任务）：
  - 公共参数：`--dataset ETs --resize-to 1024 --min-matches 15 --cpu-threads 4 --gpu-pace 1.0 --cluster-mode auto --min-modularity 0.35 --clean --skip-score`，`--num-features 4096`，共享 `--cache-dir work/experiments/EXP-026_tmp/cache`，独立 `--workdir`。
  - **Case 1（Cold + 默认 pinhole）**：不传 `--camera-model`，`--workdir work/experiments/EXP-026_tmp/run_cold_pinhole`；运行前清空缓存 → 同时验证默认模型为 simple-pinhole 与冷启动 MISS/STORED。
  - **Case 2（Warm + 显式 pinhole）**：`--camera-model simple-pinhole --workdir …/run_warm_pinhole`，复用缓存。
  - **Case 3（Warm + simple-radial）**：`--camera-model simple-radial --workdir …/run_warm_radial`，复用缓存。
- **评分**：`run_local.py` 全部 `--skip-score`（不写 `data/`）。从 `data/train_labels.csv`、`data/train_thresholds.csv` 只读过滤出 ETs 22 行/2 行写到 `EXP-026_tmp/eval/`（与既有 `data/train_labels_ETs.csv`/`train_thresholds_ETs.csv` 字节完全相同，SHA-256 `6df29932…`/`9f47fbc7…`），再用 `third_party/metric.py` 的 `metric.score(...)`（full 模式 `inl_cf=0, strict_cf=-1, verbose=True`）与 EXP-023/025 同款精确底层函数重算 mAA/clusterness 并交叉校验（3/3 e2e 运行 `consistent=True`：score 精确差 0.0，mAA/clusterness 与 verbose 四舍五入一致）。
- **监控**：父进程每 0.5 s 采样系统 CPU（`psutil.cpu_percent`）、进程树 CPU（按 `cpu_times` 差值/墙钟，100%=1 核）与 RSS、`nvidia-smi` 的 GPU 利用率与显存；若 GPU util ≥80% 连续 3 个采样则终止（本次未触发）。空闲基线（运行前 5 次采样）：GPU util avg/max **4.6/6.0%**，显存 avg/max **1,233.4/1,238.0 MiB**（总 12,227 MiB）。
- **环境**：Python 3.10.20、torch 2.12.0、kornia 0.8.2、lightglue 0.0、pycolmap 3.11.1、h5py 3.12.1、numpy 2.2.5、pandas 2.3.3、psutil 7.2.2。

---

## 4. 端到端结果

### 4.1 总表（wall = monitor 实测；阶段时间来自 `run_local.py` 打印）

| Case | `--camera-model` | wall (s) | detect (s) | match (s) | RANSAC (s) | recon (s) | 缓存事件（key 前缀） | 总匹配 / 注册 / maps | GPU avg/max (%) | VRAM max (MiB) | CPU sys avg/max (%) | 进程 CPU max (%) | RSS max (MB) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Case 1 Cold（默认） | 未传（→ simple-pinhole） | **41.301** | 2.1 | 20.3 | 0.1 | 15.4 | F **MISS**→STORED `01d80f3b…`；M **MISS**→STORED `f2f633c3…` | 68,914 / **22/22** / 1 | 19.8 / **53.0** | 4,264 | 12.7 / 35.6 | 349.5 | 2,180.2 |
| Case 2 Warm pinhole | `simple-pinhole` | **11.348** | 0.1 | 0.0 | 0.1 | 8.1 | F **HIT** `01d80f3b…`；M **HIT** `f2f633c3…` | 68,914 / **22/22** / 1 | 0.7 / **2.0** | 1,297 | 10.1 / 15.8 | 240.0 | 644.4 |
| Case 3 Warm radial | `simple-radial` | **14.185** | 0.1 | 0.0 | 0.1 | 10.8 | F **HIT** `01d80f3b…`；M **HIT** `f2f633c3…`；无模型加载 | 68,914 / **22/22** / 1 | 0.2 / **1.0** | 1,282 | 8.8 / 20.0 | 251.5 | 635.2 |

- 每个 case 采样数：Case 1 75、Case 2 21、Case 3 26（默认回归 13/11）；全部 `returncode=0`、`killed_by_guard=False`。
- Cold→Warm pinhole：41.301 → 11.348 s，**节省 29.953 s（72.52%），3.64×**；wall 中剩余主要是重建（8.1 s）+ 启动/退出/导入/聚类开销，特征校验+复制 0.07 s、匹配校验+复制 0.01 s。
- Warm radial 相对 Warm pinhole 仅多 2.84 s，全部来自重建阶段（8.1→10.8 s）；特征/匹配阶段均 0.1/0.0 s。
- **GPU 使用**：冷启动 GPU 峰值 53.0%、显存峰值 4,264 MiB；两个 warm 运行 GPU 最高仅 2.0%/1.0%、显存 1,282–1,297 MiB（≈空闲基线 1,233 MiB + torch 导入/CUDA 上下文），且日志中无 ALIKED/LightGlue 活动，说明 warm 运行未执行特征/匹配 GPU 计算。全部运行 GPU 利用率 <80%。
- `run_local` 日志中的 `reconstruction` 行对应 `pycolmap.incremental_mapping` 墙钟；Case 1 控制台含 **68 条** `Linear solver failure … dense Cholesky factorization` 告警（结果仍 22/22 注册、42.42/26.92），Case 2/3 为 0 条。

### 4.2 缓存与正确性证据

**Case 1 Cold 日志摘录**
```text
[cache] enabled dir=work/experiments/EXP-026_tmp/cache
[cache] feature key=01d80f3bec1f83d1... keygen=0.01s
[cache] feature MISS key=01d80f3bec1f83d1... reason=not_found
[cache] feature STORED key=01d80f3bec1f83d1... keypoints=89943 images=22 compute=1.96s store=0.08s
feature detection 2.1s
[cache] match key=f2f633c394a22461... keygen=0.00s
[cache] match MISS key=f2f633c394a22461... reason=not_found
[cache] match STORED key=f2f633c394a22461... total_matches=68914 stored_pairs=157 compute=20.28s store=0.02s
feature matching 20.3s, total matches 68914
```
**Case 3 Warm radial 日志摘录**（Case 2 同形，无 ALIKED/LightGlue tqdm、无 `Loaded LightGlue model`）
```text
[cache] enabled dir=work/experiments/EXP-026_tmp/cache
[cache] feature key=01d80f3bec1f83d1... keygen=0.01s
[cache] feature HIT key=01d80f3bec1f83d1... keypoints=89943 images=22 verify_copy=0.07s
feature detection 0.1s
[cache] match key=f2f633c394a22461... keygen=0.00s
[cache] match HIT key=f2f633c394a22461... total_matches=68914 stored_pairs=157 verify_copy=0.01s
feature matching 0.0s, total matches 68914
```

| 检查项 | Case 1（默认 pinhole） | Case 2（显式 pinhole） | Case 3（radial） | 结论 |
|---|---|---|---|---|
| `keypoints.h5` SHA-256 | `a5b3f9aca75ede5b…` | 同左 | 同左 | 逐位一致，且等于静态 `work/featureout/ETs` 4096 参考 |
| `descriptors.h5` SHA-256 | `00fb6835fed564f0…` | 同左 | 同左 | 同上 |
| `matches.h5` SHA-256 | `022876f4ae21be7a…` | 同左 | 同左 | 同上 |
| 缓存条目数（features / matches） | 1 / 1（新建） | 1 / 1（HIT，不重写） | 1 / 1（HIT，不重写） | quarantine 0 |
| DB 相机（映射后同一文件） | 22 台 model 0 `params=[f,W/2,H/2]` | 22 台 model 0 | 22 台 model 2 `params=[f,W/2,H/2,0.1]` | 模型切换生效，仅相机表变化 |
| 重建相机模型（`colmap_rec_aliked/0`） | `SIMPLE_PINHOLE`（22） | `SIMPLE_PINHOLE`（22） | `SIMPLE_RADIAL`（22） | 端到端生效 |
| DB 确定性表哈希（cameras / images / keypoints / nonzero_matches） | `fb15f3c9…` / `fd5ac9d6…` / `d9ccddd4…` / `2bd478eb…` | 与 Case 1 **全等** | cameras `45e88082…`（不同）；images/keypoints/nonzero_matches 与 Case 1 **相等** | radial 仅改变相机表 |
| DB 计数：images / keypoints / matches / 非零 pairs | 22 / 89,943 / 68,914 / 157 | 同左 | 同左 | 一致 |
| 两视图几何（RANSAC，随机） | 67,998 inliers / 140 非零对（cfg3 133/67,766；cfg6 7/232） | 68,002 / 141（134/67,772；7/230） | 68,027 / 143（134/67,759；9/268） | 0.1% 级随机波动，机器可复现部分一致 |
| 图聚类 auto（同一提交） | threshold=74, scenes=2, outliers=3, mod=0.474；分配 19 张 | 同左 | 同左 | 一致 |
| 提交场景计数 | cluster0=10, cluster1=9, outliers=3；注册 22/22（ET 9/9、another_ET 10/10、outliers 3/3） | 同左 | 同左 | 一致（但位姿精度不同，见 §4.3） |

### 4.3 指标结果（`metric.py` 精确计算，3/3 交叉校验一致）

| 指标 | Case 1 Cold 默认 pinhole | Case 2 Warm 显式 pinhole | Case 3 Warm radial | radial − pinhole (Case 1) |
|---|---:|---:|---:|---:|
| **score (%)** | **42.42**（42.4242） | **42.42**（42.4242） | **49.28**（49.2754） | **+6.85 pp** |
| **mAA (%)** | **26.92**（26.9231） | **26.92**（26.9231） | **32.69**（32.6923） | **+5.77 pp** |
| **clusterness (%)** | **100.00** | **100.00** | **100.00** | 0.00 pp |
| ET 场景 mAA | 12.50%（命中 [3,3,4,5]，9/9 入簇） | 12.50%（命中 [3,3,4,5]） | **0.00%**（命中 [2,3,3,3]） | −12.50 pp |
| another_ET 场景 mAA | 39.29%（命中 [4,6,6,7]，10/10 入簇） | 39.29%（命中 [5,5,6,7]） | **60.71%**（命中 [6,6,8,9]） | +21.43 pp |
| 唯一注册 / maps | 22/22；1 map [22] | 22/22；1 map [22] | 22/22；1 map [22] | 持平 |
| points3D（唯一 map） | 7,482 | 7,555 | 6,574 | −908 |
| 平均重投影误差 (px) | 0.8101 | 0.8091 | 0.7842 | −0.026 |
| 相机参数范围（全 22 台） | f_ratio 0.551–879.36（仅 outlier `out_et002` 异常 879.36；GT 场景相机：ET 0.933–0.948、another_ET 0.698–0.722） | f_ratio 0.697–1.352，0 极端 | f_ratio 0.256–0.987；k −0.741..+0.633，极端仅 2 台 outlier（out_et001 f_ratio 0.299、out_et002 0.256）；GT 场景：ET 见 §4.3、another_ET f_ratio 0.715–0.734 / k 0.003–0.028 | — |
| 提交 SHA-256（前 16） | `6f8932cea0c053e9` | `fad52fd76b833fda` | `7bc630b41358436f` | — |

**分场景/相机细节（解释 Case 3 为何只有 +6.85 pp）**：
- Case 3 的 22 台相机全部正确注册、1 个 map、图聚类与 Case 1/2 完全相同（100% 纯度），DB 与重建相机类型均为 `SIMPLE_RADIAL`；**h5 特征/匹配逐位一致、mapper 选项与 EXP-023/025 相同**。因此不是 `--camera-model` 接入链路问题。
- 失败集中在 **ET 场景的位姿形状**：ET 场景 9 张图全部注册且被分到 `cluster1`，但 4 个阈值命中数为 [2,3,3,3]（每个阈值允许 3 个漏检，`max(count−3,0)` → 全 0 计分），mAA=0。读取重建相机参数可见 ET 场景内部**焦距明显分成两组**：`et_et000–et_et004` f≈277–309 px（f_ratio 0.36–0.40；k 多数 ≈−0.10，`et_et002` k=+0.633）与 `et_et005–et_et008` f≈631–642 px（f_ratio 0.82–0.84，k≈−0.15..−0.17）；这种组间尺度/形状不一致使 Horn 相似变换无法同时对齐 ET 相机中心，mAA 跌 0。`another_ET` 10 台相机焦距/畸变一致（f≈549–563，k≈0.003–0.028）并取得 60.71% mAA（高于 pinhole 的 39.29%）。
- 该次 radial 的 points3D 6,574 明显少于历史 radial（EXP-023/025 约 7,560–7,594）与本次 pinhole（7,482/7,555），重投影 0.784 px 反而低于 pinhole 0.810 px —— 再次说明**更低重投影误差 ≠ 更好相机中心几何**（mAA 对非相似形变/内参分组极敏感）。全流程 0 条 LM 线性求解失败告警。
- 与历史分布对比：EXP-023 radial ×3 = 61.33/44.23、63.16/46.15、61.33/44.23（均值 61.94±1.05 / 44.87±1.11）；EXP-025 新 radial 主运行 61.33/44.23、补充第一次调用 59.46/42.31（5 次 score 59.46–63.16，mAA 42.31–46.15）。本次单次 49.28/32.69 **低于全部 5 次历史 radial**，高于 EXP-023 baseline 均值+1std 阈值（41.89/26.41），但落在 EXP-023 radial 均值±3std 带之外。结合 COLMAP 已知随机性（EXP-006/EXP-023：同配置 pinhole 可 32.26–42.42、ba_global 32.26–42.42、EXP-025 stairs 0–5.26），本单次结果最可能是**增量重建随机分支**（ET 场景焦距分组局部极小），而非 radial 或接入的系统性退化；但**未做重复实验，不能定量拆分**。本次严格按预注册只跑 1 次 Case 3，未追加重跑。

---

## 5. 预注册判据核对

| 判据 | 预注册内容（摘要） | 实测 | 判定 |
|---|---|---|---|
| **C1 默认行为回归** | 改前/改后默认解析仅多 `camera_model='simple-pinhole'`；非法值拒绝；默认运行 normalized 日志/输出文件/h5/matches/DB 相机模型一致 | 单元 16/16 通过；默认回归 11 行 normalized 日志一致、0 `[cache]` 行、8 输出文件集合一致、h5 逐位一致（且等 EXP-015）、3,061 matches、8 相机 model 0、6/8 注册、1 map、确定性表哈希一致（仅 RANSAC/COLMAP 随机部分不同） | **✅ 通过** |
| **C2 Warm radial 缓存命中且结果正确** | Case 3 F/M HIT 且 key 与 Case 1 相同；无 ALIKED/LightGlue 活动；缓存条目数不变；h5 逐位一致并与静态 4096 参考一致；DB 22 相机 model 2 且重建相机 SIMPLE_RADIAL；images/keypoints/nonzero_matches 与 Case 1 相同；Case 2 同理 | 全部 17 个子项为 True（见 §4.2）；F/M HIT `01d80f3b…`/`f2f633c3…`；verify_copy 0.07/0.01 s；无模型加载；1F/1M 不变；h5 三 case 逐位相同；DB/重建相机正确；仅相机表差异 | **✅ 通过** |
| **C3 ETs radial 显著优于 pinhole** | score 提升 >10 pp 且 mAA 提升 >10 pp 且 clusterness 不下降（并对照 EXP-023/025 量级） | score 42.42→49.28 = **+6.85 pp**（<10）；mAA 26.92→32.69 = **+5.77 pp**（<10）；clusterness 100→100（不降）；radial 不在 EXP-023 radial 均值±3std 带 [58.78,65.10]/[41.54,48.20] 内，但高于 EXP-023 baseline 均值+1std（41.89/26.41） | **❌ 未通过** |
| **整体** | C1 ∧ C2 ∧ C3 | C1/C2 通过，C3 未通过 | **未全部达到** |

**审慎解读**：C1、C2 证明工程集成层面完全正确（默认行为不变、缓存 key 与命中逻辑不受 camera model 影响、simple-radial 真正进入 DB 与重建）；C3 考察的是单次 warm radial 与单次 pinhole 的算法指标差，本次 +6.85 pp / +5.77 pp 未达 >10 pp，且低于 EXP-023/025 的 5 次历史 radial 水平。原因定位为 COLMAP 单次随机分支（ET 场景焦距 0.36–0.40 vs 0.82–0.84 分组导致 ET 场景 mAA 0%，另一场景 60.71% 高于历史 53.57–60.71 上限附近；22/22 注册、1 map、无 LM 失败、接入与数据完全一致），不是 2048 vs 4096 特征差异（4096 h5 与 EXP-023/025 逐位一致）。若需要“warm radial 在 run_local 全流程中稳定优于 pinhole”的统计证据，下一批应做预注册重复（如 warm pinhole ×3 + warm radial ×3，或直接复用同一 h5 固定 RANSAC 对照），并注意单次结果可能落在低分分支。

---

## 6. 资源、清理与完整性

### 6.1 资源汇总（均在约束内）

| 运行 | 采样数 (0.5s) | GPU util avg/max (%) | GPU 显存 max (MiB) | CPU 系统 avg/max (%) | 进程树 CPU max (%) | RSS max (MB) | wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 空闲基线（运行前 5 次） | 5 | 4.6 / 6.0 | 1,238 | — | — | — | — |
| default_before | 13 | 7.2 / 19.0 | 4,229 | 11.9 / 19.1 | 210.9 | 2,153.1 | 6.926 |
| default_after | 11 | 9.1 / 27.0 | 4,247 | 11.6 / 25.3 | 318.7 | 2,133.1 | 5.876 |
| Case 1 Cold | 75 | 19.8 / **53.0** | 4,264 | 12.7 / 35.6 | 349.5 | 2,180.2 | 41.301 |
| Case 2 Warm pinhole | 21 | 0.7 / 2.0 | 1,297 | 10.1 / 15.8 | 240.0 | 644.4 | 11.348 |
| Case 3 Warm radial | 26 | 0.2 / 1.0 | 1,282 | 8.8 / 20.0 | 251.5 | 635.2 | 14.185 |

- 5 个 case 的 monitor wall 合计 **79.636 s**（其中正式 e2e 3 个 case 66.834 s）；整批脚本墙钟约 2 分钟。GPU 峰值 53.0% 远低于 80% 上限，guard 未触发；CPU 4 线程（系统峰值 ≤35.6%，进程树峰值 ≤349.5% ≈3.5 核）；`--gpu-pace 1.0`。

### 6.2 清理与保留

- 自动清理 6 个临时大目录：`cache`（6 文件，47,984,329 B）、`run_cold_pinhole`（8，52,885,906 B）、`run_warm_pinhole`（8，52,891,646 B）、`run_warm_radial`（8，52,777,393 B）、`default_before`（8，4,693,780 B）、`default_after`（8，4,693,905 B）；合计 **46 个文件、215,926,959 B（205.924 MiB）**。
- 保留于 `EXP-026_tmp/`（40 个文件，452,017 B ≈ 441 KiB）：`logs/`（5 份运行日志 + 5 份 monitor JSON/采样）、`artifacts/`（5 份 submission CSV）、`cache_manifests/`（2 份原始 manifest）、`eval/`（2 份临时 GT/阈值 CSV）、`pre_registration.json`、`run_manifest.json`、`unit_checks.json`、`cache_tree_final.json`、`camera_diagnostics.json`、`source_before.json`/`source_after.json`、Task A 探针脚本与原始 JSON、`run_local_before.py`（改前副本）、`snapshot.py`/`radial_detail.py`/`digest*.py`、控制台文本。
- 顶层产物：`EXP-026_camera_model_integration.py`（主验证脚本，90,199 B）、`EXP-026_results.json`（106,897 B）、`EXP-026_analysis.log`（8,561 B）、`EXP-026_taskA_inventory.json`（10,510 B）、本报告。

### 6.3 完整性

- `run_local.py`：`d0a32f45…`（39,441 B）→ `7225e533…`（39,735 B），唯一核心改动（+8/−1 行，见 §2.1）。
- 受保护文件（`third_party/h5_to_db.py`、`database.py`、`metric.py`、`learning/experiments/EXPERIMENT_SESSION.md`、`INITIAL_REVIEW.md`、`learning/PROGRESS.md`）的 size/mtime_ns/SHA-256 全部与实验前一致。
- `data/`（108 个文件）与 `work/featureout/`（19 个文件，含 stairs `colmap.db-shm/-wal`）目录快照（路径/大小/mtime_ns/SHA-256）实验前后完全一致；`learning/experiments/EXPERIMENT_LOG.md` 仅追加 EXP-026 一行（未纳入 `source_before.json` 保护列表，因为需追加）；`__pycache__` 中 `run_local.cpython-310.pyc` 与 `EXP-026_camera_model_integration.cpython-310.pyc` 为 Python 自动生成的字节码缓存。
- 无 Kaggle 提交。

---

## 7. 异常、局限与建议

1. **C3 未通过（唯一未达判据）**：见 §4.3/§5。单次 Case 3 的 score/mAA 提升 +6.85/+5.77 pp，低于 >10 pp 阈值且低于 EXP-023/025 radial 历史分布；原因为 ET 场景 mAA 0%（相机焦距 0.36–0.40 vs 0.82–0.84 两组分裂），属 COLMAP 增量重建随机分支；未追加重跑以保持预注册诚实性。建议下一批把“warm radial/pinhole 多次重复 + 固定 RANSAC/两视图几何对照”作为独立预注册实验，确认 run_local 全流程层面的效应量与方差。
2. **COLMAP 随机性可见于所有非确定性部分**：默认回归 tvg 内点数 2,741 vs 2,755（22 vs 23 非零对）、submission 字节哈希不同但场景汇总一致；e2e 三次 tvg 非零对 140/141/143、内点 67,998/68,002/68,027。这些不归因于 `--camera-model`（确定性表 cameras/images/keypoints/nonzero_matches 已核对一致，h5 逐位一致）。
3. **Case 1 Cold 出现 68 条 LM 线性求解失败告警但指标正常**（42.42/26.92、22/22 注册、1 map）；Case 2/3 为 0 条。与 EXP-025 观察一致：LM 告警不等于重建失败。
4. **评分口径**：`--skip-score` 下未让 `run_local.py` 写 `data/`；临时 ETs GT/阈值仅写 `EXP-026_tmp/eval/` 且与既有 `data/train_labels_ETs.csv`/`train_thresholds_ETs.csv` 字节一致；`metric.score()` 原始分数与精确 mAA/clusterness 重算 3/3 一致。
5. **Task A 局限**：仅做本地只读缓存/包/CLI 检查与一次轻量 torch.load 校验，未联网验证缺失权重是否可下载（按要求不做大下载/长联网）；`kagglehub` 32 MiB `2.archive` 未解包检查（与本次结论无关）；kagglehub `aliked_lightglue.pth` 校验失败，未使用；`onnxruntime` 虽在包列表中但 import 失败，未纳入可用能力。
6. **建议**：
   - `run_local.py` 可保留 `--camera-model {simple-pinhole,simple-radial}`（默认 `simple-pinhole`）；如需暴露 `pinhole` 可另行验证，不建议在 `single_camera=False` 下暴露 `opencv`（`h5_to_db` 自身已明确禁止）。
   - ETs 类数据可将 `--camera-model simple-radial` 与 `--cache-dir` 组合使用：warm 运行约 14 s、F/M 零重算、无 GPU 占用；但实际指标存在单次随机波动（本次 49.28/32.69 vs 历史 59–63/42–46），后续应以重复实验评估。
   - 特征/匹配替换下一批优先做零下载候选（ALIKED+LightGlue 变体、SIFT+传统匹配、ALIKED+最近邻）；SuperPoint/DISK/GIM/MASt3R/VGGT/GLOMAP 需先明确批准下载权重/安装包/编译工具链，且 GLOMAP/COLMAP CLI 需额外二进制或构建环境。
7. **改动文件清单**：
   - 修改：`run_local.py`（仅 `--camera-model` 参数与 `args.camera_model` 传递）；`learning/experiments/EXPERIMENT_LOG.md`（仅追加 EXP-026 一行，状态“已完成，结果待讲解”）。
   - 新增：`work/experiments/EXP-026_report.md`、`EXP-026_results.json`、`EXP-026_camera_model_integration.py`、`EXP-026_analysis.log`、`EXP-026_taskA_inventory.json`、`EXP-026_tmp/`（保留小文件，见 §6.2）。
   - 未改动任何其他文件。

---

## 8. 复现命令

项目根目录 PowerShell（所有 Python 经 `tools/run_env.ps1`；实验已完成并清理大文件，以下 `all` 会完整重跑并重新生成临时目录/清理）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
# 完整复现：单元检查 -> 预注册 -> 默认回归 + Case1/2/3 + 监控 -> 分析评分 -> 清理 -> 完整性 -> 日志
& tools\run_env.ps1 -W ignore -u work\experiments\EXP-026_camera_model_integration.py all
```

单独使用新参数示例（冷/热缓存 + ETs radial）：

```powershell
& tools\run_env.ps1 -W ignore -u run_local.py `
  --dataset ETs --num-features 4096 --resize-to 1024 --min-matches 15 `
  --camera-model simple-radial --cache-dir work\experiments\EXP-026_tmp\cache `
  --workdir work\experiments\EXP-026_tmp\run_warm_radial `
  --cpu-threads 4 --gpu-pace 1.0 --cluster-mode auto --min-modularity 0.35 --clean --skip-score
```

**最终一句话结论**：`--camera-model {simple-pinhole,simple-radial}` 已最小改动接入 `run_local.py`，默认回归与缓存 key/命中逻辑完全通过（C1、C2 ✅）；本地离线仅 ALIKED+LightGlue-ALIKED 权重与无权重 SIFT 可直接使用（Task A）；但单次 warm radial 在 ETs 上仅得 49.28%/32.69% vs pinhole 42.42%/26.92%（+6.85/+5.77 pp，clusterness 100% 持平），未达预注册 >10 pp 且低于 EXP-023/025 历史 radial 59.46–63.16，归因于 COLMAP 单次随机分支（ET 场景焦距分组致 mAA 0%），C3 ❌、整体判据未全达，结果如实待讲解。
