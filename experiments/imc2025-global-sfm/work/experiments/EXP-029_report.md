# EXP-029 报告：特征/匹配模型替换（ALIKED+LightGlue → SuperPoint / DISK / GIM-LightGlue / SIFT-LightGlue）阶段 A 探测 + 阶段 B 阻塞记录

> 状态：**已阻塞，结果待讲解**（阶段 A 完成；阶段 B 配对级对比未执行）
> 日期：2026-12-22（UTC）｜项目：`E:\code\cv_practice\projects\imc2025`
> 目的：尝试真正的特征/匹配模型组件替换（ALIKED+LightGlue → SuperPoint/DISK/GIM-LightGlue/SIFT-LightGlue 等）；先确认候选权重/依赖能否取得并本地运行，只有候选真正可用时才做受控配对级对比；不盲下载大模型、不硬凑弱结果。
> 边界：未提交 Kaggle；未修改核心代码、`third_party/*`、`learning/notes/`、`learning/PROGRESS.md`、`learning/experiments/INITIAL_REVIEW.md`、`learning/experiments/EXPERIMENT_SESSION.md`、`work/featureout/`、`data/`；只写入 `work/experiments/EXP-029_*`（含临时小文件）并追加 `learning/experiments/EXPERIMENT_LOG.md` 一行 EXP-029。实验前后 152 个受保护文件 size/mtime_ns/sha256 完全一致。未调用 GPU（阶段 B 未进入正式配对对比，仅纯 CPU 4 线程做了解包/冒烟验证）。

---

## 0. 结论摘要

1. **本地离线可用候选（复核 EXP-026，无变化）**：只有 baseline `ALIKED-n16 + LightGlue-ALIKED`（`aliked-n16.pth` 2,738,091 B + `aliked_lightglue_v0-1_arxiv.pth` 47,632,827 B，均在 `~/.cache/torch/hub/checkpoints`）。`lightglue 0.0` 支持 `superpoint / disk / aliked / sift / doghardnet`，`kornia 0.8.2 LightGlueMatcher` 支持 `aliked/dedodeb/dedodeg/disk/dog_affnet_hardnet/doghardnet/keynet_affnet_hardnet/sift/superpoint`，但 SuperPoint/DISK/SIFT-LightGlue/GIM 权重均不在本地缓存；`transformers` 不可导入；`~/.cache/huggingface`、`~/.cache/timm`、`~/.cache/kornia`、`~/.cache/gdown` 不存在，无 pip 缓存；timm 只有网络结构无本地权重且 HuggingFace 端点超时不可达；`colmap / glomap / openmvg / openmvs / cmake / ninja / cl` CLI 均缺失（仅 `pycolmap 3.11.1` Python API）。
2. **候选权重元数据可查且技术上兼容（阶段 A 网络探测）**：
   - GitHub `cvg/LightGlue` release `v0.1_arxiv` 资产（API 元数据）：`superpoint_v1.pth` 5,206,086 B、`superpoint_lightglue.pth` 47,500,279 B、`disk_lightglue.pth` 47,631,405 B、`sift_lightglue.pth` 47,632,573 B、`doghardnet_lightglue.pth` 47,633,593 B、`raco_aliked_lightglue.pth` 47,636,091 B、`aliked_lightglue.pth` 47,632,827 B。
   - `xuelunshen/gim` 仓库 `weights/gim_lightglue_100h.ckpt` **52,710,875 B**（GIM ICLR 2024，MIT；`cvg/LightGlue` PR #166 状态 open、未合并，新增 `gim_superpoint`、`input_dim=256`，与 SuperPoint 特征兼容；本地 lightglue 0.0 无该 feature key，需手动加载 state_dict，键兼容性未验证）。
   - Kaggle 公开元数据（只读查询，凭证未打印未写入日志）：`oldufo/lightglue` 有 aliked/dedodeb/dedodeg/disk/doghardnet/keynet_affnet_hardnet/sift 实例（无 superpoint）；`motono0223/lightglue` 有 superpoint（47,500,279 B）；`xtcpete/superpoint`、`motono0223/superpoint` 有 extractor（5,206,086 B）；`jatentaki/disk` 有 depth/epipolar（4,375,832 B）；数据集 `shaqilahizyan/superpoint-imc` 含 `superpoint_lightglue.pth` + `superpoint_v1.pth`；数据集 `yuanlin08/gim-lightglue` 总量约 323.7 MB（整仓打包，非首选）。
3. **阶段 B 阻塞原因：候选 matcher 权重下载超时/严重限速，未能在预算内取得**（不是代码/架构不兼容）：
   - GitHub release 直接下载连接超时（21.04 s，0 B）；阶段 A 的 6 个 1-byte curl 可达性探针中 5 个 8 s 超时（仅 GIM raw 成功返回 206 1 字节）。
   - GIM raw（`gim_lightglue_100h.ckpt` 52,710,875 B）：40.0 s 仅得 195,194 B（~4.9 KB/s，0.37%），curl 超时。
   - Kaggle API（带凭证下载，凭证不落盘不打印）：`disk_lightglue` 归档（44,223,672 B gzip）先 12 s 测速得 13,171,352 B（~1.10 MB/s，被 12 s 上限截断），随后正式 90 s 仅得 2,041,268 B（~22.5 KB/s，4.6%），超时；`superpoint_lightglue` 归档（44,019,557 B gzip）12 s 得 2,450,853 B（~203 KB/s，5.6%，截断）；SuperPoint extractor 归档（4,924,940 B gzip）35.8 s 得 4,194,304 B（~117 KB/s，85.2%，截断），6×512 KB range 请求 20.9 s 仅 5 块成功（2,621,440 B，1 次断连，聚合 ~125 KB/s）。
   - 仅在 47.5–52.7 MB matcher 权重（压缩后 44 MB）按稳定观测 22–272 KB/s 估算需 4–40+ 分钟，超出阶段 B 目标 3–5 分钟；按“下载失败/超时/需要大文件则标记 blocked、不反复尝试”的约束**停止重试**。**阶段 B 配对级对比未执行，无候选 raw/F-RANSAC4 结果**；没有用 OpenCV SIFT/ORB 等弱 fallback 凑实验。
4. **唯一完整取得的权重（仅 extractor，不足以对比）**：DISK depth-supervision 归档（Kaggle `jatentaki/disk/PyTorch/depth-supervision/1/download`，4,075,866 B gzip，14.96 s，~272 KB/s，完整），归档成员名 `loftr_outdoor.ckpt`（4,375,832 B，SHA-256 `9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe`）。在纯 CPU 4 线程下冒烟验证通过：`kornia.feature.DISK.from_pretrained("depth")`（1,092,369 参数）与 `lightglue.DISK(weights="depth")` 均可加载，对 `data/raw/train/ETs/et_et000.png`（640×480，resize=512，max_num_keypoints=512）提取成功：0.34–0.47 s，keypoints `(1,512,2)`、descriptors `(1,512,128)` float32 全有限。说明 DISK 依赖/权重格式在当前 torch 2.12 + kornia 0.8.2 下兼容（Kaggle 归档成员名 `loftr_outdoor.ckpt` 与 kornia 预期 `depth-save.pth` 不同，复制改名后可用）；但 `disk_lightglue` matcher 权重缺失，无法做公平的 DISK+LightGlue 配对评估。
5. **为下次恢复准备**：已按预注册规则选出计划对比的 14 对（ETs 同场景 6 + 跨场景 4 + stairs 强同 2 + 强跨 2），并用 baseline `matches.h5` 重算 raw/F-RANSAC4 校验：raw 14/14 与 `EXP-024_pairs_summary.csv` 一致，F-RANSAC4 14/14 一致（RNG seed 20261221，4 px，conf 0.999，maxIters 1000）；计划参数、预注册判据、baseline 数值均保存在 `EXP-029_results.json` 的 `stageB` 字段，等待网络/离线介质获得权重后即可直接执行。
6. **清理与完整性**：已清理全部下载权重/部分文件（跟踪删除 19,258,296 B ≈ 18.37 MiB，含 DISK extractor 原件/拷贝、部分 `disk_lightglue`、部分 GIM ckpt、部分 SuperPoint extractor 归档；另在测速阶段即时删除了约 18 MB 截断测速文件）；保留哈希/大小/来源记录于 `EXP-029_results.json` 与 `EXP-029_tmp/asset_hash_record.json`。`EXP-029_assets/` 已删除；受保护文件 152/152 前后一致；未提交 Kaggle。
7. **时间与预算说明**：阶段 A 脚本本地 2.2 s + 网络元数据 69.0 s = 71.2 s（在 2–3 min 内；网络部分因超时探针偏慢）。阶段 B 在宣布阻塞前做了若干有界下载诊断（总计约 3–4 分钟网络等待，包含 12 s/35 s/40 s/90 s 截断尝试），如实记录；阻塞后未再重试。

---

## 1. 阶段 A：本地环境与资产清单（只读）

探针脚本：`work/experiments/EXP-029_model_probe.py` → `work/experiments/EXP-029_taskA_assets.json`（含完整本地产出、Kaggle/GitHub 元数据、候选矩阵）。生成时间 UTC `2026-12-22T07:38:25Z`。

### 1.1 包与运行环境

| 项目 | 本地状态 |
|---|---|
| Python | 3.10.20（`E:\anaconda3\envs\dlt-cp310-cuda130-torch212\python.exe`） |
| 特征/匹配相关包 | `lightglue 0.0`、`kornia 0.8.2`、`torch 2.12.0`、`torchvision 0.27.0`、`timm 1.0.14`、`opencv-python-headless 4.13.0.92`、`h5py 3.12.1`、`numpy 2.2.5`、`pycolmap 3.11.1`、`kagglehub 1.0.2`、`kaggle` 可导入、`huggingface_hub 0.33.0`、`safetensors 0.5.3` |
| 不可导入/缺失 | `transformers`、`glomap`、`open3d`、`dust3r`、`mast3r`、`vggt`、`croco`、`onnxruntime`（import 失败） |
| `lightglue 0.0` 支持 | extractors：`ALIKED / SuperPoint / DISK / SIFT / DoGHardNet`；LightGlue features：`aliked, disk, doghardnet, sift, superpoint` |
| `kornia 0.8.2` LightGlueMatcher modes | `aliked, dedodeb, dedodeg, disk, dog_affnet_hardnet, doghardnet, keynet_affnet_hardnet, sift, superpoint` |
| timm / HF | `timm.list_models()` 可用（仅架构）；无 `~/.cache/timm`、无 `~/.cache/huggingface/hub`；`https://huggingface.co/api/models/kornia/lightglue` HEAD 超时（HF 不可达）；timm/ImageNet backbone 也不是 SfM keypoint+descriptor 匹配模型 |
| kornia 本地权重 | kornia 包内无 `.pth`；`~/.cache/kornia` 不存在；所需预训练权重均需下载 |
| CLI | **缺失**：`colmap, glomap, openmvg, openMVG_main_SfM, openmvs, InterfaceCOLMAP, DensifyPointCloud, ReconstructMesh, TextureMesh, cmake, ninja, cl`；**存在**：`git, nvidia-smi, nvcc`；无 `glomap`/`open3d` Python 包 |

### 1.2 本地权重缓存（逐文件 SHA-256 复核）

| 路径 | 大小 (B) | SHA-256（前 16 hex） | 说明 |
|---|---:|---|---|
| `~/.cache/torch/hub/checkpoints/aliked-n16.pth` | 2,738,091 | `5be8704840ed662d` | baseline ALIKED extractor |
| `~/.cache/torch/hub/checkpoints/aliked_lightglue_v0-1_arxiv.pth` | 47,632,827 | `d975e965b105311a` | baseline LightGlue-ALIKED |
| `~/.cache/torch/hub/checkpoints/aliked_lightglue_v0-1_arxiv-pth` | 47,632,827 | `d975e965b105311a` | 重复副本 |
| `~/.cache/kagglehub/models/oldufo/aliked/pytorch/aliked-n16/1/aliked-n16.pth` | 2,738,091 | （同 torch hub 副本） | — |
| `~/.cache/kagglehub/models/oldufo/lightglue/pytorch/aliked/1/aliked_lightglue.pth` | 40,894,464 | — | EXP-026 已确认损坏（未使用） |
| `~/.cache/kagglehub/datasets/oldufo/imc2024-packages-lightglue-rerun-kornia/2.archive` | 33,554,432 | — | 32 MiB 未解包缓存；与候选权重无关 |

- 其他缓存：`~/.cache/{huggingface,timm,kornia,gdown}` 均不存在（gdown 目录为空/不存在）；`%LOCALAPPDATA%\pip\Cache` 不存在；未在其他目录找到 SuperPoint/DISK/SIFT-LightGlue/GIM 权重。
- Kaggle 凭证文件 `~/.kaggle/kaggle.json` 存在（仅记录布尔值；未读取/打印/写入日志；下载时仅在进程内构造 Basic auth header）。

---

## 2. 阶段 A：候选资产矩阵

| 候选 | 组件与权重（大小/来源） | 依赖/兼容性 | 本地取得 | 结论 |
|---|---|---|---|---|
| Baseline ALIKED+LightGlue | `aliked-n16.pth` (2.74 MB) + `aliked_lightglue_v0-1_arxiv.pth` (47.63 MB)，本地 torch hub | 已用于 `run_local.py` | ✅ 本地已有 | baseline（现有 h5 + F-RANSAC4） |
| **SuperPoint + LightGlue-SuperPoint** | `superpoint_v1.pth` 5,206,086 B + `superpoint_lightglue.pth` 47,500,279 B；GitHub release `v0.1_arxiv`；Kaggle 镜像 `motono0223/lightglue/PyTorch/superpoint/1`（47,500,279 B）、`xtcpete/superpoint`、`motono0223/superpoint`（5,206,086 B）、数据集 `shaqilahizyan/superpoint-imc`；估计 ~52.7 MB | `lightglue.SuperPoint` + `kornia LightGlueMatcher("superpoint")` 均在已装包中；无需新依赖 | ❌ 下载超时/截断（0 B / 连接超时；归档 12 s 仅 2.45/44.02 MB） | 技术可行，**下载阻塞**；Stage B P1 候选 |
| **DISK + LightGlue-DISK** | `depth-save.pth` 4,375,832 B（raw.githubusercontent.com/cvlab-epfl/disk/master/depth-save.pth；Kaggle `jatentaki/disk/PyTorch/depth-supervision/1`，归档 4,075,866 B）+ `disk_lightglue.pth` 47,631,405 B（GitHub release；Kaggle `oldufo/lightglue/PyTorch/disk/1`、`l2fight/lightglue`、`devpatrickcho/lightglue-disk-depth`）；估计 ~52.0 MB | `lightglue.DISK` / `kornia.feature.DISK` + `LightGlueMatcher("disk")` 可用；extractor 已 CPU 冒烟通过（见 §5） | ⚠️ extractor 已完整取得并验证；❌ matcher 归档 90 s 仅 2.04/44.22 MB 超时（~22.5 KB/s） | extractor 兼容已证实；**matcher 下载阻塞**；Stage B P2 候选 |
| **SIFT (OpenCV) + LightGlue-SIFT** | 无 extractor 权重（`cv2.SIFT_create` / `lightglue.SIFT(backend="opencv")`）+ `sift_lightglue.pth` 47,632,573 B（GitHub release；Kaggle `oldufo/lightglue/PyTorch/sift/1`、`salmanhabeeb/lightglue-sift-matcher`）；估计 ~47.6 MB | `lightglue.SIFT` + native `lightglue.LightGlue(features="sift")`（需 scale+ori；kornia matcher 设 `add_scale_ori=True`）均在已装包中；属于**学习型 SIFT-LightGlue**，不是 OpenCV BF 弱 fallback | ❌ matcher 未取得（未发起完整下载；同类归档 44 MB 已证实超时） | 技术可行，**下载阻塞**；P3 候选 |
| **GIM-LightGlue + SuperPoint** | `gim_lightglue_100h.ckpt` 52,710,875 B（`raw.githubusercontent.com/xuelunshen/gim/main/weights/gim_lightglue_100h.ckpt`，MIT；PR #166 引用 `gim_lightglue_100h.ckpt` 作 `gim_superpoint_lightglue`，input_dim 256）+ `superpoint_v1.pth` 5,206,086 B；估计 ~57.9 MB | 本地 lightglue 0.0 无 `gim_superpoint` 功能键（PR #166 open 未合并）；架构同 `LightGlue(features="superpoint")`，需手动加载 state_dict 并冒烟验证键兼容；无需新包 | ❌ 40 s 仅 195,194/52,710,875 B（~4.9 KB/s，0.37%），超时 | 需权重适配 smoke test + **下载阻塞**；P2b（matcher 模型替换，复用 SuperPoint 特征） |
| ALIKED 变体 / RaCo-ALIKED（可选） | `aliked-n16rot.pth` 2,738,325 B、`aliked-n32.pth` 3,946,667 B、`aliked-t16.pth` 794,859 B（Kaggle `oldufo/aliked`）；`raco_aliked_lightglue.pth` 47,636,091 B（GitHub release） | 同一 lightglue/kornia 路径；非特征家族替换 | ❌ 未下载（可选，不作为主对比） | 备注，不纳入本次 |
| GIM-DKM（dense） | `gim_dkm_100h.ckpt` 261,485,921 B（Kaggle `franky0pop/gim-model-gim-dkm-100h-ckpt`） | DKM dense 架构不在 lightglue/kornia 稀疏管线；GIM 代码仓库未安装 | ❌ 不下载 | **阻塞**：单权重 261.5 MB 超 ~100–200 MB/候选预算 + 非稀疏 LightGlue 管线 |
| MASt3R / VGGT | 无 | `mast3r/dust3r/croco/vggt` 不可导入；`transformers` 未安装；无 HF 缓存；HF 端点超时 | ❌ 不下载 | **阻塞**：缺包 + 巨型模型 + HF 不可达（按范围仅记录） |
| GLOMAP / COLMAP CLI / OpenMVG / OpenMVS | 无 | 无二进制；无 cmake/ninja/MSVC；仅 `pycolmap 3.11.1` Python API | — | **阻塞**：不属于特征/匹配替换范围；重建模型替换需额外二进制/编译链 |
| timm / HF 预训练 backbone | 无本地权重 | timm 仅架构；无 timm/HF 缓存；HF 不可达；非 keypoint+descriptor 模型 | — | **阻塞**：不构成 SfM 特征/匹配替换 |

---

## 3. 阶段 A：网络与 Kaggle 元数据发现（只读，无大下载）

- **GitHub API**（小 JSON，快速）：`cvg/LightGlue` release `v0.1_arxiv` 资产与大小见 §0；`xuelunshen/gim/contents/weights` 返回：`gim_lightglue_100h.ckpt` 52,710,875 B、`gim_loftr_50h.ckpt` 64,980,819 B、`encoder_epoch_20.pth` 95,015,426 B、`resnet50-0676ba61.pth` 102,530,333 B（后三者未选用）；PR #166（open，未合并）说明见 `EXP-029_taskA_assets.json.network_probes.github_lightglue_pr166`。
- **Kaggle 公开 API**（`/api/v1/models/list?search=...`、`/api/v1/datasets/list?search=...`；公开元数据查询无需凭证）：
  - models 搜索 `lightglue` 11 条：`oldufo/lightglue`（instances：aliked 47,632,827；dedodeb 47,490,941；dedodeg 47,490,941；disk 47,631,405；doghardnet 47,633,593；keynet_affnet_hardnet 47,637,350；sift 47,632,573）、`oldufo/aliked`（n16 2,738,091；n16rot 2,738,325；n32 3,946,667；t16 794,859）、`motono0223/lightglue`（superpoint 47,500,279）、`hyperboliccurve/superpoint_lightglue`（47,500,279）等。
  - models 搜索 `superpoint`：`xtcpete/superpoint`（5,206,086）、`motono0223/superpoint`（5,206,086）、`hereliesaz/superpoint`（ONNX 46.6 MB，不适用）等。
  - models 搜索 `disk`：`jatentaki/disk`（depth-supervision 4,375,832；epipolar-supervision 4,375,832）等。
  - datasets 搜索：`shaqilahizyan/superpoint-imc`（48,880,968 B；文件 `superpoint_lightglue.pth` 47,500,279 B、`superpoint_v1.pth` 5,206,086 B）；`yuanlin08/gim-lightglue`（323,742,505 B 整仓，含 README/assets/脚本等，非单权重文件）；`oldufo/imc2024-packages-lightglue-rerun-kornia`（41,275,951 B，仅 Python packages wheel，无权重）；无公开 Kaggle model 搜索命中 “gim”（totalResults 0）。
- **访问性差异**：Kaggle 小元数据 API 与 GitHub API 稳定快速（<1 s/次）；大文件下载路径（GitHub release assets、raw.githubusercontent、Kaggle model download）严重限速/超时（见 §4）。

---

## 4. 阶段 B：下载可行性与阻塞证据

### 4.1 有界下载尝试（现实测；未反复重试）

| # | 候选/资产 | 来源 | 取得字节 / 目标字节 | 耗时 (s) | 观测速度 | 结果 |
|---|---|---|---:|---:|---:|---|
| 1 | `superpoint_v1.pth`（GitHub release 直接 GET） | `github.com/cvg/LightGlue/releases/download/v0.1_arxiv/...` | 0 / 5,206,086 | 21.04 | — | `Failed to connect to github.com port 443`；失败 |
| 2 | 5 个 GitHub release 资产 1-byte curl 探针（superpoint_v1、superpoint_lightglue、disk_lightglue、sift_lightglue、raw disk depth-save） | 同 release / raw.githubusercontent | 0（各） | 8 上限 | — | 全部 8 s 超时；仅 GIM raw 探针返回 206（1 B） |
| 3 | GIM `gim_lightglue_100h.ckpt` | `raw.githubusercontent.com/xuelunshen/gim/main/weights/` | 195,194 / 52,710,875（0.37%） | 40.005 | ~4.9 KB/s | curl exit 28 超时，不完整，已删 |
| 4 | SuperPoint extractor 归档（`motono0223/superpoint`，gzip 4,924,940 B） | Kaggle API models download（auth） | 4,194,304 / 4,924,940（85.2%） | 35.84 | ~117 KB/s | urllib 读取循环被 35 s 自设上限截断，未完成，已删 |
| 5 | SuperPoint extractor 归档 6×512 KB Range 请求 | 同上（auth，Range） | 2,621,440（5/6 块） | 20.91 | ~125 KB/s（聚合） | 5 块 206（7.3–20.9 s），1 块 `RemoteDisconnected`；未拼装，已删 |
| 6 | **`disk_lightglue` 归档（44,223,672 B gzip）** | Kaggle `oldufo/lightglue/PyTorch/disk/1`（auth） | 13,171,352 / 44,223,672（29.8%） | 12.01 | ~1.10 MB/s | 仅 12 s 测速，被自设上限截断，已删；速度高度不稳定 |
| 7 | **`disk_lightglue` 归档（正式尝试）** | 同上（auth） | **2,041,268 / 44,223,672（4.6%）** | **90.65** | **~22.5 KB/s** | `curl --max-time 90` exit 28 超时，不完整，已删；**按协议停止重试** |
| 8 | `superpoint_lightglue` 归档（44,019,557 B gzip） | Kaggle `motono0223/lightglue/PyTorch/superpoint/1`（auth） | 2,450,853 / 44,019,557（5.6%） | 12.06 | ~203 KB/s | 仅 12 s 测速，被自设上限截断，已删 |
| 9 | DISK extractor 归档（`jatentaki/disk/PyTorch/depth-supervision/1`，4,075,866 B gzip） | Kaggle API（auth） | **4,075,866 / 4,075,866（100%）** | 14.96 | ~272 KB/s | ✅ 完整；解出 `loftr_outdoor.ckpt` 4,375,832 B（仅 extractor） |

> 说明：所有 Kaggle 下载均在进程内从 `~/.kaggle/kaggle.json` 读取凭证生成 `Authorization: Basic ...` 请求头，未打印/未写日志；`EXP-029_taskA_assets.json` 仅记录 `credentials_file_exists: true`。

### 4.2 阻塞判定

- 所有可形成**真正的特征/匹配模型替换**的候选都需要一个新的 matcher 权重（44.0–44.2 MB gzip / 47.5–52.7 MB 解压后），最小完整权重集 SuperPoint+LightGlue ≈ 52.7 MB、DISK+LightGlue ≈ 52.0 MB、SIFT-LightGlue ≈ 47.6 MB、GIM-LightGlue+SuperPoint ≈ 57.9 MB。
- 在观测到的有效吞吐（持续 22–272 KB/s；GIM raw 4.9 KB/s；GitHub release 直接连接超时）下，获取单个候选权重集需 4–40+ 分钟，远超阶段 B 目标 3–5 分钟；90 s 正式尝试仅得 `disk_lightglue` 4.6%。
- 按任务约束“不要下载超过约 100–200MB/候选权重；下载失败/超时/需要大文件标记 blocked，不反复尝试；不硬凑弱结果”，判定 **Stage B blocked**，未执行候选特征提取/匹配/配对级对比；不使用 OpenCV SIFT/ORB BF 等弱 fallback。

### 4.3 唯一取得权重的验证（DISK extractor，纯 CPU，非配对级对比）

| 检查项 | 结果 |
|---|---|
| 归档 | `jatentaki/disk/PyTorch/depth-supervision/1/download` → `disk_depth.tar.gz` 4,075,866 B，SHA-256 `7f9203f7af1ca5ea32e5a54d793948e965044064113f518c20aa8372faa407d5` |
| 归档成员 | `loftr_outdoor.ckpt` 4,375,832 B，SHA-256 `9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe`（大小与 kornia `depth-save.pth` 预期 4,375,832 B 一致；Kaggle 打包名不同） |
| 加载 | `kornia.feature.DISK.from_pretrained("depth")` 0.0145 s（将文件复制为 `$TORCH_HOME/hub/checkpoints/depth-save.pth`）；`lightglue.DISK(weights="depth", max_num_keypoints=512, resize=512)` 加载正常；参数量 1,092,369 |
| 推理 | CPU 4 线程，`data/raw/train/ETs/et_et000.png`（CHW 3×640×480），resize=512，max_num_keypoints=512：0.341 s（另一次 0.371/0.472 s） |
| 输出 | keys `keypoints, keypoint_scores, descriptors, image_size`；keypoints `(1,512,2)`；descriptors `(1,512,128)` float32 全有限；image_size `[480.0, 640.0]` |
| 结论 | DISK extractor 的依赖/权重格式兼容性通过；但缺 `disk_lightglue` matcher 权重，无法完成 DISK+LightGlue 配对实验 |

---

## 5. 计划中的阶段 B（预注册设计已落盘；**未执行**）

以下内容保存于 `EXP-029_results.json.stageB`，用于网络恢复或离线拷贝权重后的直接执行；GT 仅用于场景标签/选样/评估，不进入特征或匹配；候选设置相对 baseline 的差异注明如下。

### 5.1 配对选择规则与 14 对计划（baseline raw/F-RANSAC4）

- 基线配对池 = `work/featureout/{ETs,stairs}/matches.h5` 中的配对（`min_matches=15` 使 raw<15 的弱同场景对被过滤：ET 同场景 35/36、another_ET 同场景 41/45；ETs 跨场景 50 对全为 another_ET–ET；stairs 313 同 / 253 跨）。
- 同场景（ET、another_ET 各 3 对）：按 baseline raw 升序（并列按 img1,img2 字典序），按索引三等分 `[floor(k*n/3), floor((k+1)*n/3))`，取每段下中位索引 `a+(b-a-1)//2` 的一对。
- 跨场景（4 对）：GT 场景不同（`category=="cross_scene"`，全部 another_ET–ET），按 baseline raw 降序、并列名字字典序，取前 4。
- stairs 风险对照（2+2）：同场景按 baseline F_RANSAC4_n 降序（并列 raw 降序、名字升序）取前 2；跨场景同规则取前 2（包含 EXP-024 最强跨边 raw=564/F=440）。

| # | 数据集 | 类别 | 场景 | 配对 (img1 ↔ img2) | baseline raw | baseline F_RANSAC4 | ratio | 选样规则 |
|---:|---|---|---|---|---:|---:|---:|---|
| 1 | ETs | same_scene | ET→ET | `et_et001.png` ↔ `et_et008.png` | 217 | 171 | 0.788 | ET 第 1/3 段 [0,11) n=35，中位 idx 5 |
| 2 | ETs | same_scene | ET→ET | `et_et002.png` ↔ `et_et007.png` | 493 | 473 | 0.959 | ET 第 2/3 段 [11,23)，中位 idx 16 |
| 3 | ETs | same_scene | ET→ET | `et_et001.png` ↔ `et_et004.png` | 1,729 | 1,629 | 0.942 | ET 第 3/3 段 [23,35)，中位 idx 28 |
| 4 | ETs | same_scene | another_ET→another_ET | `another_et_another_et004.png` ↔ `another_et_another_et009.png` | 66 | 48 | 0.727 | another_ET 第 1/3 段 [0,13) n=41，中位 idx 6 |
| 5 | ETs | same_scene | another_ET→another_ET | `another_et_another_et001.png` ↔ `another_et_another_et007.png` | 683 | 661 | 0.968 | another_ET 第 2/3 段 [13,27)，中位 idx 19 |
| 6 | ETs | same_scene | another_ET→another_ET | `another_et_another_et002.png` ↔ `another_et_another_et003.png` | 1,468 | 1,394 | 0.950 | another_ET 第 3/3 段 [27,41)，中位 idx 33 |
| 7 | ETs | cross_scene | another_ET→ET | `another_et_another_et002.png` ↔ `et_et006.png` | 75 | 56 | 0.747 | 跨场景 raw 降序 rank 1 |
| 8 | ETs | cross_scene | another_ET→ET | `another_et_another_et002.png` ↔ `et_et007.png` | 70 | 53 | 0.757 | 跨场景 raw 降序 rank 2 |
| 9 | ETs | cross_scene | another_ET→ET | `another_et_another_et006.png` ↔ `et_et006.png` | 69 | 46 | 0.667 | 跨场景 raw 降序 rank 3 |
| 10 | ETs | cross_scene | another_ET→ET | `another_et_another_et002.png` ↔ `et_et005.png` | 65 | 45 | 0.692 | 跨场景 raw 降序 rank 4（raw=65 并列，按名字字典序优先于 `another_et004–et006`） |
| 11 | stairs | same_scene | split_2→split_2 | `stairs_split_2_1710453783374.png` ↔ `stairs_split_2_1710453786375.png` | 653 | 608 | 0.931 | strong same F 降序 rank 1 |
| 12 | stairs | same_scene | split_2→split_2 | `stairs_split_2_1710453720741.png` ↔ `stairs_split_2_1710453786375.png` | 767 | 561 | 0.731 | strong same F 降序 rank 2 |
| 13 | stairs | cross_scene | split_1→split_2 | `stairs_split_1_1710453704934.png` ↔ `stairs_split_2_1710453745156.png` | 564 | 440 | 0.780 | strong cross F 降序 rank 1（EXP-024 最强跨边） |
| 14 | stairs | cross_scene | split_1→split_2 | `stairs_split_1_1710453704934.png` ↔ `stairs_split_2_1710453790978.png` | 405 | 338 | 0.835 | strong cross F 降序 rank 2 |

- **重算校验**：从 `matches.h5` 直接重算（`cv2.findFundamentalMat(FM_RANSAC, 4.0, confidence=0.999, maxIters=1000)`，每次调用前 `cv2.setRNGSeed(20261221)`，原始像素 float64）：raw 14/14 与 `EXP-024_pairs_summary.csv` 一致；F-RANSAC4 14/14 一致（任一 h5 方向）。结果见 `EXP-029_results.json.stageB.baseline_recompute_check`。
- baseline 资源参考（EXP-026 历史值）：ALIKED 4096 ETs 22 图 detect 2.1 s；LightGlue 157 对 match 20.3 s（含 pace=1.0）。

### 5.2 候选配置（若恢复执行）

| 候选 | Extractor | Matcher | 与 baseline 差异注明 |
|---|---|---|---|
| SuperPoint+LightGlue（P1） | `lightglue.SuperPoint(max_num_keypoints=4096, detection_threshold=0.0005 默认, nms_radius=4, resize=1024)`；`load_image(path, resize=None)` + `extractor.extract(image)` | `kornia.feature.LightGlueMatcher("superpoint", {width_confidence:-1, depth_confidence:-1, mp:True on cuda})`，LAF 仅中心（与 baseline 调用一致） | 替换 extractor+matcher 权重；无 early-exit 与 baseline 相同 |
| DISK+LightGlue（P2） | `lightglue.DISK(weights="depth", max_num_keypoints=4096, detection_threshold=0.0, nms_window_size=5, resize=1024)` | `kornia.feature.LightGlueMatcher("disk", 同 conf)`，LAF 仅中心 | 替换 extractor+matcher 权重；DISK 为 NMS 选点、无 0.01 检测阈值概念 |
| GIM-LightGlue+SuperPoint（P2b） | 同 SuperPoint 配置（复用特征） | native `lightglue.LightGlue(features="superpoint", width_confidence=-1, depth_confidence=-1, mp=True)` 手动载入 `gim_lightglue_100h.ckpt`（PR #166 `gim_superpoint`；键兼容性待冒烟） | 仅替换 matcher 权重；wrapper 由 kornia 改为 native lightglue（实际 image_size），需在报告中注明 wrapper 差异 |
| SIFT+LightGlue（P3） | `lightglue.SIFT(backend="opencv", max_num_keypoints=4096, resize=1024, rootsift=True)` | native `lightglue.LightGlue(features="sift", width_confidence=-1, depth_confidence=-1, mp=True)`（scale+ori） | SIFT extractor 无权重 + 学习型 LightGlue-SIFT matcher；CPU 特征提取可能更慢 |

### 5.3 预注册判据（未执行，运行前固定）

- C1 同场景 F 提升：ETs 同场景 6 对，`median(F_cand/F_base) ≥ 1.3` 且 `F_cand > F_base` 的对数 `≥ 5/6`。
- C2 inlier ratio 不退化：ETs 同场景 `median(inlier_ratio_cand) ≥ 0.85 × median(inlier_ratio_base)`（同时报告逐对最小与全对比例）。
- C3 跨场景风险受控：ETs 跨场景 4 对，`median(F_cand/F_base) ≤ 1.5` 且 `max(F_cand/F_base) ≤ 2.0`（另报告 raw 比值）。
- C4 成本可接受：GPU 峰值利用率 <80%（guard）、VRAM 峰值 ≤8192 MiB、matching 墙钟/对（含 pace=1.0）≤0.5 s、22 张 ETs 特征提取墙钟 ≤30 s。
- C5 stairs 替代路径：stairs 强跨 2 对 `F_cand ≤ 0.5× baseline`（均满足）且强同 2 对 `F_cand ≥ 0.8× baseline`（均满足）——强跨伪边明显减少且真场景边未塌缩。
- 总体：`(C1 AND C2 AND C3 AND C4) OR C5`；每项单独报告，阈值运行后不改。
- 资源约束：`gpu_pace=1.0`、CPU 4 线程、`OMP/MKL_NUM_THREADS=4`、GPU 利用率 <80%、同一时间只跑一个任务、经 `tools/run_env.ps1`、不提交 Kaggle。

---

## 6. 清理、哈希与完整性

### 6.1 权重/临时文件清理（全部在删除前记录大小/SHA-256）

| 文件（相对项目根） | 大小 (B) | SHA-256 | 状态 |
|---|---:|---|---|
| `work/experiments/EXP-029_tmp/disk_depth_extracted/loftr_outdoor.ckpt` | 4,375,832 | `9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe` | 完整 DISK extractor（已删） |
| `work/experiments/EXP-029_tmp/dl/disk_depth.tar.gz` | 4,075,866 | `7f9203f7af1ca5ea32e5a54d793948e965044064113f518c20aa8372faa407d5` | 完整归档（已删） |
| `work/experiments/EXP-029_tmp/dl/disk_lightglue.tar.gz` | 2,041,268 | `3b1587503f5c83116ec786d4663385b7387dc9dddc3443b1dfbd4bb39b14313b` | 不完整 2,041,268/44,223,672 B（已删） |
| `work/experiments/EXP-029_tmp/gim_lightglue_100h.ckpt` | 195,194 | `6113160e6eab9560f40e6200063ae8f15a147b16c8ec26db067c824c8ada29e9` | 不完整 195,194/52,710,875 B（已删） |
| `work/experiments/EXP-029_tmp/sp_test_kaggle.bin` | 4,194,304 | `c6d0c9330cbc16deeec393cf8169025b5d10bd07688809cb50b85febe43296d1` | 不完整 4,194,304/4,924,940 B（已删） |
| `work/experiments/EXP-029_assets/`（weights 副本 + `TORCH_HOME` 缓存） | 4,375,832 | 同上 `9c2ee4de…` | 已删整目录 |

- 跟踪删除合计 **19,258,296 B（18.37 MiB）**；测速阶段的 `*_speedtest.bin` 已在当时即时删除（未计入上表）。`EXP-029_assets/`、`EXP-029_tmp/dl/`、`EXP-029_tmp/disk_depth_extracted/` 已不存在。
- 保留小文件于 `work/experiments/EXP-029_tmp/`：`asset_hash_record.json`、`download_feasibility.json`、`protected_before.json`、`protected_after.json`、`stageA_stdout.txt`、`stageB_stdout.txt`（合计约 70 KB）。

### 6.2 文件清单与完整性

- 新增：`work/experiments/EXP-029_model_probe.py`（阶段 A 探针，支持合并 `download_feasibility.json`）、`EXP-029_stageB_probe.py`（阶段 B 可行性记录/计划配对/清理/完整性）、`EXP-029_taskA_assets.json`、`EXP-029_results.json`、`EXP-029_analysis.log`、`EXP-029_report.md`、`EXP-029_tmp/`。
- 修改：`learning/experiments/EXPERIMENT_LOG.md`（仅追加 EXP-029 一行，状态“已阻塞，结果待讲解”）。
- 未修改：`run_local.py`（SHA-256 前后相同，受保护快照一致）、`third_party/*`、`data/`（递归）、`work/featureout/`（递归）、`learning/notes/`、`learning/PROGRESS.md`、`learning/experiments/INITIAL_REVIEW.md`、`learning/experiments/EXPERIMENT_SESSION.md`：受保护快照 152 个文件，`size + mtime_ns + sha256` 前后完全一致（`EXP-029_results.json.protected_integrity.identical == true`）。
- 无 Kaggle 提交；未运行 GPU 任务（GPU guard 未触发，因未进入候选推理）。

---

## 7. 下一步建议（供决定是否恢复）

1. **先解决权重获取而非改算法**：候选权重本身很小（单个 matcher 47.5–52.7 MB、extractor 4.4–5.2 MB），全部来自公开 GitHub/Kaggle 源。可在网络正常的环境预下载并记录 SHA-256 后放入 `work/experiments/EXP-029_assets/weights/`（`superpoint_v1.pth`、`superpoint_lightglue.pth`、`depth-save.pth`、`disk_lightglue.pth`、`sift_lightglue.pth`、`gim_lightglue_100h.ckpt`），再执行计划中的 14 对对比；预计单个候选 GPU 提取+匹配+CPU RANSAC 仅需约 1–2 分钟（14 对，每对 4096 特征，pace=1.0）。
2. **优先候选**：SuperPoint+LightGlue（P1）、DISK+LightGlue（P2，extractor 已验证）、GIM-LightGlue+SuperPoint（P2b，需先验证 ckpt state_dict 键与 PR #166 兼容性）、SIFT+LightGlue（P3，需 native LightGlue 处理 scale+ori）。GIM-DKM/MASt3R/VGGT/GLOMAP 超出本次预算/范围，仅记录为 blocked。
3. **若继续使用 Kaggle 下载**：需预留 ≥5–10 分钟/候选并容忍 >50% 失败率；若坚持 3–5 min 预算，当前网络条件下应保持 blocked，不建议重试同一路径。
4. 本次未微调阈值/特征数/相机模型；EXP-023/025/027/028 的相机模型与内参结论未受影响，未重复其调参。

---

## 8. 复现命令

项目根目录 PowerShell：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
# 阶段 A（约 70 s；网络慢时含超时探针；只读本地 + 元数据探针，无下载）
& tools\run_env.ps1 -W ignore -u work\experiments\EXP-029_model_probe.py

# 阶段 B 可行性/计划记录（约 3 s；需要 EXP-029_taskA_assets.json 存在；仅 CPU；清理遗留临时权重）
& tools\run_env.ps1 -W ignore -u work\experiments\EXP-029_stageB_probe.py
```

> `EXP-029_stageB_probe.py` 的下载尝试表为本次会话真实测量记录（不自动重放下载，以免反复重试）；重新运行它只会重新做快照、DISK extractor（若仍在 `EXP-029_tmp/disk_depth_extracted/`）CPU 冒烟、计划配对重算与清理。

**最终一句话结论**：本地唯一可离线运行的特征/匹配组合仍是 baseline ALIKED-n16+LightGlue-ALIKED；SuperPoint/DISK/GIM-LightGlue/SIFT-LightGlue 权重元数据可查、依赖兼容（DISK extractor 已取得并 CPU 冒烟通过），但 matcher 权重（44–53 MB）下载在 GitHub 超时、Kaggle/GIM 限速至高 22–272 KB/s（90 s 仅得 4.6%），无法在阶段 B 3–5 分钟预算内取得，因此阶段 B 配对级对比未执行（已阻塞，无候选 raw/F 结果），计划 14 对与预注册判据已落盘待网络恢复后执行。
