# EXP-012 报告：Pipeline 性能与成本画像（工程探索）

> 状态：**已完成，结果待讲解**。
> 目的：量化本机 `run_local.py` 流程的时间分布、单位成本、资源占用、存储与规模增长，为工程优化排序；不是刷分实验，不提交 Kaggle。
> 日期：2026-12-21（本地时区） ｜ 项目：`E:\code\cv_practice\projects\imc2025`

## 0. 结论摘要

1. **时间主瓶颈是 pair 匹配（LightGlue），不是 RANSAC / 聚类 / 写盘。**
   - ETs 4096：匹配占总 wall 的 **60.4%**，重建 22.8%，特征提取 6.9%，启动 7.1%；RANSAC 0.2%，DB 导入 0.7%，聚类+写回约 0.02%。
   - ETs 2048：匹配 34.9%，重建 **47.5%**（本次重建耗时达 15.0 s，有随机性）；stairs 2048：匹配 **71.1%**，重建 15.6%，提取 7.8%。
   - 注意 `gpu_pace=1.0` 下，检测/匹配的实测 wall 包含约一半占空比休眠：按 pacing 假设，GPU 阶段的“纯工作”只占 wall 的约一半（三项运行估计为 33.6% / 20.6% / 39.5%）。
2. **单位成本（2048 特征，2048 池化实测）**：匹配 **46.68 ms/pair（含 pacing；纯工作估算约 23.34 ms/pair）**，RANSAC 约 0.20 ms/pair，特征提取约 0.09–0.13 s/图（含 pacing）。4096 特征时匹配 **109.1 ms/pair**，约为 2048 的 **2.34×**。
3. **规模增长**：exhaustive 是 O(N²)。N=1300 时 exhaustive 有 844,350 对，按实测估算匹配需 **10.9 h（2048，含 pacing；纯工作约 5.5 h）** 或 **25.6 h（4096，含 pacing；纯工作约 12.8 h）**；短名单 `min_pairs=20` 仅 13,000–26,000 对（1.5–3.1%），`min_pairs=50` 约 32,500–65,000 对（3.9–7.7%），估算匹配 0.17–0.84 h（2048）/ 0.39–1.97 h（4096，均含 pacing）。**大规模 dataset 必须使用 shortlist；DINOv2 检索本身的成本未包含在本估算内。**
4. **资源宽裕但受策略约束**：GPU 利用率全程均值 19.0–30.3%、最大 50%（从未触发 >80% 保护），显存峰值 4.68–4.73 GiB（ETs）/3.36 GiB（stairs，含约 1.6–1.7 GiB 空闲基线），进程 RSS 峰值约 2.18–2.19 GB，系统 RAM 最高约 12.9 GB（41.4%），GPU 温度 42–46°C。CPU 系统级均值 14–15%、瞬态最高 29–40%（16 逻辑核，4 线程配置）。真正的瓶颈是串行 GPU pair 数量与重建的方差/耗时，而非硬件容量。
5. **存储**：HDF5 未压缩（h5/raw≈1.0002–1.0004）；描述子是大头（4096 特征约 **2.09 MB/图**，2048 约 **1.05 MB/图**）；`matches.h5` 以 int64 存储（16 B/匹配原始负载），N=1300 时特征 h5 约 **2.58 GiB（4096）/1.29 GiB（2048）**；exhaustive 匹配输出按 ETs-like 密度估算可达 **4.03 GiB**，shortlist50 上限约 **0.31 GiB**。
6. **工程建议（未采纳、未改核心代码）**：最高杠杆是 shortlist（N 大时降 1–2 个数量级 pair 数），其次是特征/匹配缓存复用（当前每次都以 `"w"` 重写 h5，无复用）、描述子预加载/批量匹配以减少重复 h5 读取与 H2D 拷贝、匹配结果 int32 存储、全阶段计时与分 dataset 超时预算、降低重建随机性影响（largest-map/重试策略）。RANSAC/DB 导入/聚类/写回不值得优先优化。
7. **异常/注意**：匹配数两次运行与既有静态产物完全一致（68,914 / 37,642，匹配可复现），但 COLMAP 重建随机性明显：ETs 4096 本次注册 21/22（历史基线 22/22，缺失的是 outlier；图聚类仍覆盖全部 19 张场景图），stairs 本次注册 44/51（历史 35/51、26/51）；ETs 2048 重建 15.0 s 反而比 4096 的 9.5 s 慢。单次 wall/阶段占比必须结合这些方差解读。

---

## 1. 方法与环境

### 1.1 约束与工具链

- 硬件：AMD Ryzen 7 9700X（8 核 16 线程），31.1 GB RAM，NVIDIA GeForce RTX 5070（12,227 MiB），Windows。
- 环境：Python 3.10.20（conda env `dlt-cp310-cuda130-torch212`），torch 2.12.0+cu13.0，pycolmap 3.11.1，h5py 3.12.1，psutil 7.2.2。
- 资源约束：`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`，CPU 4 线程，`--gpu-pace 1.0`，同一时间仅一个本地运行；所有 Python 进程均通过 `tools/run_env.ps1` 启动（orchestrator → monitor → run_local.py）。
- 受控运行参数（3 次）：
  1. `ETs`, `--num-features 4096`
  2. `ETs`, `--num-features 2048`
  3. `stairs`, `--num-features 2048`

  其余相同：`--resize-to 1024 --min-matches 15 --cluster-mode auto --min-modularity 0.35 --cpu-threads 4 --gpu-pace 1.0 --clean --skip-score`，各自独立 workdir `work/experiments/EXP-012_tmp/<run名>`。未写任何 `data/` 标签文件（`--skip-score`），未改核心代码。
- 监控：`work/experiments/EXP-012_monitor.py` 每 ~0.5 s 采样 `psutil` 系统 CPU%、进程树 RSS、系统 RAM，以及 `nvidia-smi` 的 GPU 利用率、显存 used/total、温度；若连续 3 个采样 GPU 利用率 >80% 立即终止子进程（本次未触发）；单次超时 180/180/240 s（本次均未触发）。每次运行结束删除 `featureout/`、`submission_*.csv` 等临时产物，仅保留 `run.log`、`monitor_summary.json`、`summary.json`（3 次共 0.56 MiB）。
- 计时口径：阶段时间取 `run_local.py` 打印值（0.1 s 分辨率：检测、匹配、RANSAC、重建）；启动、DB 导入、聚类/写回、收尾通过监控器记录的标准输出到达时间做 wall 分区（分区残差 −0.07…−0.02 s，来自 0.1 s 四舍五入/事件延迟，见 results JSON `partition`）。静态数据直接读取既有 `work/featureout/{ETs,stairs}`（只读）。

### 1.2 关于 `gpu_pace=1.0` 的口径（重要）

`run_local.py` 在每次 GPU 调用后 `synchronize()` 并休眠与刚完成工作等长的 wall 时间（`_maybe_pace`），因此：

- **实测 wall（含 pacing）** = 算法工作 wall + 休眠 + 周边 CPU/IO，约为纯 GPU 工作的 2 倍；
- 本报告中的 **“纯工作估算” = 实测 wall / 2**，是依据 pacing 机制的粗略上限估算（因为一次 GPU 调用计时段内还含图片加载/读 h5/CPU→GPU 拷贝等非 GPU 工作）；
- 监控器实测 GPU 利用率：匹配阶段平均 36.5–42.3%、峰值 42–50%，与占空比限制一致；不能把含 pacing 的 wall 当作纯算法耗时，也不能把“GPU 平均 30%”误读为 GPU 工作量只有 30%。

---

## 2. 三次受控运行：阶段时间表

### 2.1 时间分区（秒；括号为占该次总 wall 百分比）

| 阶段 | run1: ETs 4096 | run2: ETs 2048 | run3: stairs 2048 |
|---|---:|---:|---:|
| 启动（PowerShell→Python→import torch/lightglue/pycolmap 等至打印 dataset） | 2.95 (7.1%) | 2.24 (7.1%) | 2.22 (2.7%) |
| 特征提取（ALIKED） | 2.90 (6.9%) | 2.00 (6.3%) | 6.50 (7.8%) |
| 特征匹配（LightGlue，231 / 231 / 1275 对） | **25.20 (60.4%)** | 11.00 (34.9%) | **59.30 (71.1%)** |
| 导入 COLMAP DB（add_keypoints/add_matches 等，含 gc） | 0.28 (0.7%) | 0.27 (0.9%) | 1.29 (1.5%) |
| RANSAC / 几何验证（`pycolmap.match_exhaustive`） | 0.10 (0.2%) | 0.10 (0.3%) | 0.20 (0.2%) |
| COLMAP 增量重建 | 9.50 (22.8%) | **15.00 (47.5%)** | 13.00 (15.6%) |
| 后处理 + 图聚类 + 写 submission | 0.01 (0.0%) | 0.01 (0.0%) | 0.03 (0.0%) |
| 进程收尾 teardown | 0.69 (1.6%) | 0.81 (2.6%) | 0.84 (1.0%) |
| 其他间隙（pair 构造、gc、舍入等） | 0.14 | 0.15 | 0.10 |
| **总 wall（含 pacing）** | **41.76 s** | **31.56 s** | **83.39 s** |
| GPU 阶段（提取+匹配）占 wall | 67.3% | 41.2% | 78.9% |
| 其中纯工作估算（上述 × 0.5） | 33.6% | 20.6% | 39.5% |

### 2.2 业务输出与日志信息

| 项目 | run1: ETs 4096 | run2: ETs 2048 | run3: stairs 2048 |
|---|---:|---:|---:|
| dataset / 图片数 / exhaustive pair 数 | ETs / 22 / 231 | ETs / 22 / 231 | stairs / 51 / 1275 |
| 总匹配数 | 68,914 | 40,992 | 37,642 |
| 注册图片 | **21/22** | 22/22 | **44/51** |
| COLMAP maps / 最终 clusters | 1 / 1 | 1 / 1 | 2 / 2（保留 COLMAP maps） |
| 图聚类 auto 判定 | threshold=74, scenes=2, outliers=3, modularity=0.474；分配给 19 张已注册图 | threshold=78, scenes=2, outliers=3, modularity=0.436；分配给 19 张 | best modularity=0.285 < 0.35 → **跳过图聚类**，保留 COLMAP maps |
| 清理的临时产物 | 50.8 MiB | 25.6 MiB | 56.6 MiB |

补充：run1 与 run2 的匹配总数分别与既有静态 `work/featureout/ETs/matches.h5`（4096，68,914）和 `stairs`（2048，37,642）完全一致，说明特征提取与匹配在本机上可复现；run2 的 40,992 也与 `INITIAL_REVIEW.md` 中 EXP-002 的 2048 结果一致。

### 2.3 解读

- **匹配随 pair 数线性放大**：stairs 有 1275 对（ETs 的 5.52×），匹配 59.3 s，占其 wall 的 71.1%。
- **4096 vs 2048（同 ETs）**：匹配从 11.0 s 增至 25.2 s（约 2.29×，与 231 对平均单位成本比 2.34× 一致），检测 2.0→2.9 s（1.45×，低于 2×，含固定模型/读图/写 h5 与样本波动），重建反而从 15.0 s 降到 9.5 s（重建随机性，不能归因于特征数）。
- **重建是第二大项且不稳**：三次为 9.5–15.0 s；ETs 2048 上重建（47.5%）超过了匹配（34.9%）。N=51 时 13.0 s。
- **RANSAC、DB 导入、图聚类、写回都接近噪声**：RANSAC 仅 0.1–0.2 s（0.2–0.3%），DB 导入 0.27–1.29 s（≤1.5%），图聚类+写回 0.01–0.03 s。
- **启动固定成本 2.2–2.9 s**：在小 dataset（22–51 图）上占 2.7–7.1%，不可忽略但不随 N 增长；它包含 PowerShell 启动与重型库 import。

---

## 3. 资源画像（CPU / GPU / 显存 / RAM / 温度）

### 3.1 全程聚合（采样间隔 0.5 s；均为整次运行 0→exit）

| 指标 | run1: ETs 4096 | run2: ETs 2048 | run3: stairs 2048 |
|---|---:|---:|---:|
| 采样数 | 82 | 62 | 164 |
| CPU（系统级，16 逻辑核）均值 / 峰值 | 14.0% / 29.0% | 15.0% / 34.4% | 14.9% / 40.0% |
| GPU 利用率均值 / 峰值 | 30.3% / 50.0% | 19.0% / 42.0% | 29.8% / 42.0% |
| 显存 used 峰值（nvidia-smi 口径，含空闲基线） | 4,682 MiB | 4,729 MiB | 3,361 MiB |
| 进程树 RSS 峰值 | 2,181 MB | 2,190 MB | 2,177 MB |
| 系统 RAM used 峰值（约 31.1 GB 总量） | 12.81 GB（41.2%） | 12.88 GB（41.4%） | 12.89 GB（41.4%） |
| GPU 温度峰值 | 46°C | 42°C | 44°C |
| GPU >80% 保护触发 / 超时 | 否 / 否 | 否 / 否 | 否 / 否 |

说明：空闲时 GPU 利用率约 7–9%、显存约 1.69–1.70 GiB（来自启动前/空闲采样与本机背景，本机初始 nvidia-smi 示 1,642 MiB）。因此峰值中“本流程新增显存”约 **3.0 GiB（ETs 4096/2048）/ 1.7 GiB（stairs 2048）**，远低于 12 GB；RAM 中系统空闲已占约 10.5–10.6 GB，本流程新增 RSS 约 2.2 GB。CPU 系统级均值 14–15%（约等于 2.3 个逻辑核忙），峰值 29–40% 为短时波动（可能含库内部线程/系统噪声），未出现 CPU 饱和。

### 3.2 分阶段资源（采样均值 / 峰值）

| 阶段 | run1 GPU 均值/峰值 | run2 GPU 均值/峰值 | run3 GPU 均值/峰值 | CPU / RSS 观察 |
|---|---:|---:|---:|---|
| 启动 | 8.9% / 9.0% | 8.2% / 9.0% | 8.4% / 9.0% | CPU 11–15%；RSS 550–650 MB |
| 特征提取 | 20.1% / 42.0% | 17.6% / 31.0% | 20.3% / 25.0% | CPU 20–27%；显存峰值出现在此阶段（ETs） |
| 特征匹配 | **42.3% / 50.0%** | 36.5% / 42.0% | 36.9% / 42.0% | CPU 12–14%；RSS 升至约 2.16–2.18 GB |
| 重建 | 10.2% / 45.0%（尾沿样本） | 8.2% / 9.0% | 8.3% / 9.0% | GPU 基本空闲；CPU 15–18%，RSS 约 2.18–2.19 GB |
| RANSAC | 采样 1 点（45%，边界样本） | 8.0%（0.1 s 内） | 7.5% / 8.0% | 耗时 0.1–0.2 s，资源无足轻重 |

阶段窗口很短（如 RANSAC 0.1 s）时落在窗口内的采样点可能只有 0–1 个，且 0.5 s 采样会跨阶段边界；分阶段资源仅作趋势参考，全程聚合更可靠。

结论：在 `gpu_pace=1.0` 下 GPU 远低于 80% 上限（匹配阶段平均约 37–42%、峰值 50%）；CPU 4 线程未打满 16 线程机器；RAM/显存/磁盘（约 370 GB 空闲）均不构成瓶颈。限制来自串行策略与 COLMAP 重建/随机性，而非容量。

---

## 4. 单位成本（每图 / 每 pair）

| 指标 | run1: ETs 4096 | run2: ETs 2048 | run3: stairs 2048 | 2048 池化（run2+run3） |
|---|---:|---:|---:|---:|
| 总 wall / 图 | 1.90 s | 1.43 s | 1.64 s | — |
| 总 wall / pair | 180.8 ms | 136.6 ms | 65.4 ms | — |
| 特征提取 / 图（实测含 pacing；纯工作估算） | 0.132 s（0.066） | 0.091 s（0.045） | 0.127 s（0.064） | — |
| 匹配 / pair（实测含 pacing；纯工作估算） | **109.1 ms**（54.5） | **47.6 ms**（23.8） | **46.5 ms**（23.3） | **46.68 ms**（23.34） |
| RANSAC / pair | 0.43 ms | 0.43 ms | 0.16 ms | **0.20 ms** |
| 重建 / 图 | 0.43 s（9.5 s / 22） | 0.68 s（15.0 s / 22） | 0.25 s（13.0 s / 51） | — |
| 匹配+提取纯工作估算占 wall | 33.6% | 20.6% | 39.5% | — |

- 同一 `num_features` 下，不同 dataset 的匹配单位成本非常接近：ETs 2048 47.6 ms/pair vs stairs 2048 46.5 ms/pair（差约 2%）。这是后续外推的核心依据。
- 4096 vs 2048：匹配单位成本 109.1 / 46.7 ≈ **2.34×**（特征数 2×，注意力/匹配开销超线性一点）；提取单位成本受固定开销影响，ETs 上 0.132 vs 0.091 s/图（1.45×），rows/h5 写入和图片加载占一部分。
- 这里的“每 pair 匹配耗时”是按 exhaustive pair 总数平均（含 `< min_matches`、未写入 pairs 的代价），更适合规模外推。静态实际只保存 157/231（ETs）与 566/1275（stairs）个有效 pair。

---

## 5. 规模外推：N = 22 / 51 / 200 / 1300（exhaustive vs shortlist）

### 5.1 假设（必读）

1. **pair 匹配耗时**：主口径用 2048 特征的池化实测均值 **46.68 ms/pair（wall，含 `gpu_pace=1.0`）**，纯工作估算 23.34 ms/pair（wall/2）；4096 敏感度用 run1 实测 **109.09 ms/pair（wall，含 pacing）**，纯工作估算 54.55 ms/pair。假设每 pair 成本不随 N 变化（仅数量级估算）。
2. **exhaustive**：`P = N(N-1)/2`。
3. **shortlist（`min_pairs=K`，K=20/50）**：按 kernel 中 `get_image_pairs_shortlist` 的语义（每张图选 K 个近邻后按无向 pair 去重）做**包络估算**，而不是精确预测：
   - 下界（完全对称/互惠，去重后约 `N*K/2` 对）；
   - 上界（完全无互惠，去重后至多 `N*K` 对）；
   - 二者均封顶 `C(N,2)`（即不能超过 exhaustive）。
   - 实际代码的偏差（只读检查 `kernel_gpu_v3/imc25-submission.ipynb`）：循环 `range(num_imgs-1)` 使最后一张图不作检索源；fallback `argsort` 的 top-K 含自身且被跳过，严格 fallback 时实际约 K−1 个邻居；`sim_th` 宽松时会额外加入边。且 `exhaustive_if_less=20` 会让 N≤20 的 dataset 直接 exhaustive（本表 N≥22 不受影响）。
   - **未包含 DINOv2 全局描述子提取与 cdist/排序的检索开销**，也未包含 shortlist 漏召回带来的质量影响。
4. **RANSAC**：用 2048 池化实测 0.20 ms/pair（CPU，无 pacing）；实际总耗时 0.1–0.2 s、分辨率只有 0.1 s，属数量级参考。
5. **未外推 COLMAP 重建**（非线性且有随机性）；**特征提取**为线性估算，见 5.3。
6. 表中小时数为含 pacing 的 wall 估算；纯工作估算为 wall/2，不是实测纯算法时间。

### 5.2 配对数与估算时间表（单位：小时；`h`）

| N | 方案 | 配对对数 | 占 exhaustive | 匹配 2048 含 pacing (h) | 纯工作估算 2048 (h) | 匹配 4096 含 pacing (h) | 纯工作估算 4096 (h) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 22 | exhaustive | 231 | 100% | 0.0030 | 0.0015 | 0.0070 | 0.0035 |
| 22 | shortlist 20 | 220–231 | 95.2–100% | 0.0029–0.0030 | 0.0014–0.0015 | 0.0067–0.0070 | 0.0033–0.0035 |
| 22 | shortlist 50 | 231（封顶） | 100% | 0.0030 | 0.0015 | 0.0070 | 0.0035 |
| 51 | exhaustive | 1,275 | 100% | 0.0165 | 0.0083 | 0.0386 | 0.0193 |
| 51 | shortlist 20 | 510–1,020 | 40.0–80.0% | 0.0066–0.0132 | 0.0033–0.0066 | 0.0155–0.0309 | 0.0077–0.0155 |
| 51 | shortlist 50 | 1,275（封顶） | 100% | 0.0165 | 0.0083 | 0.0386 | 0.0193 |
| 200 | exhaustive | 19,900 | 100% | 0.258 | 0.129 | 0.603 | 0.301 |
| 200 | shortlist 20 | 2,000–4,000 | 10.1–20.1% | 0.026–0.052 | 0.013–0.026 | 0.061–0.121 | 0.030–0.061 |
| 200 | shortlist 50 | 5,000–10,000 | 25.1–50.3% | 0.065–0.130 | 0.032–0.065 | 0.152–0.303 | 0.076–0.152 |
| 1300 | exhaustive | 844,350 | 100% | **10.95** | **5.47** | **25.59** | **12.79** |
| 1300 | shortlist 20 | 13,000–26,000 | 1.54–3.08% | **0.169–0.337**（10–20 min） | 0.084–0.169 | **0.394–0.788**（24–47 min） | 0.197–0.394 |
| 1300 | shortlist 50 | 32,500–65,000 | 3.85–7.70% | **0.421–0.843**（25–51 min） | 0.211–0.421 | **0.985–1.970**（59–118 min） | 0.492–0.985 |

RANSAC 外推（2048，实测 0.20 ms/pair）：N=1300 exhaustive 约 0.047 h（约 2.8 min），shortlist20 约 0.0007–0.0014 h（2.6–5 s），shortlist50 约 0.0018–0.0036 h（6–13 s）；在 pair 管线（匹配+RANSAC）中占比 <0.5%，可忽略。

### 5.3 解读与特征提取外推

- **N=22/51（本地小数据）**：exhaustive 与 shortlist 差别不大（N=22 时 20 近邻几乎覆盖全部 21 个邻居；N=51 时 50 近邻封顶回 exhaustive）。本地短流程中匹配仅 11–59 s，专门引入 shortlist 的收益有限，反而增加检索依赖。
- **N=200**：exhaustive 匹配估算 15.5 min（2048 含 pacing；纯工作约 7.7 min），shortlist20/50 降至 1.6–7.8 min；开始有显著收益。
- **N=1300**：exhaustive 844,350 对，2048 含 pacing 10.95 h（纯工作估算 5.47 h），4096 含 pacing 25.59 h（纯工作估算 12.79 h）——都超过/接近 Kaggle 9 小时 GPU 预算；shortlist20 仅需 10–20 min（2048）/ 24–47 min（4096）含 pacing，shortlist50 约 25–51 min / 59–118 min 含 pacing，**数量级下降**。即使 shortlist 实际互惠率落在包络中间，结论不变。
- **特征提取线性外推**（按实测每图耗时）：N=1300 时 2048 约 0.091–0.127 s/图 × 1300 ≈ **118–166 s（2.0–2.8 min，含 pacing）**；4096 约 0.132 s/图 × 1300 ≈ **172 s（2.9 min，含 pacing）**；纯工作估算约减半。相比 exhaustive 匹配（10.9–25.6 h）很小；相比 shortlist50 的 25–51 min（2048）也不是主项，但比 shortlist20 的 10–20 min 占比接近。该外推假设图片耗时分布与 ETs/stairs 相似（实际 dataset 分辨率/大小会影响加载时间）。
- **重建不能被线性外推**：N=22/51 的实测已在 9.5–15.0 s，且受初始化/注册覆盖随机性影响；N=1300 时重建与内存/失败重试可能成为另一个主要成本中心，应单独 profile，不能从本表推断。

---

## 6. 静态测量：既有特征/匹配/DB 存储与 I/O

### 6.1 既有 `work/featureout` 实测

| 指标 | ETs（4096 特征） | stairs（2048 特征） |
|---|---:|---:|
| 图片数 / exhaustive pair 数 | 22 / 231 | 51 / 1,275 |
| keypoints 每图 min / median / mean / max | 3,927 / 4,096 / 4,088.3 / 4,096 | 2,048 / 2,048 / 2,048 / 2,048 |
| keypoints 总数 | 89,943 | 104,448 |
| `keypoints.h5` 大小（dtype float32） | 729,784 B | 858,880 B |
| `descriptors.h5` 大小（128 维 float32） | 46,061,056 B | 53,500,672 B |
| 特征 h5 每图（kp+desc） | 2,126,856 B（2.03 MiB） | 1,065,874 B（1.02 MiB） |
| 每 keypoint 描述子字节 / h5 与原始比 | 512.1 B / 1.0002 | 512.2 B / 1.0004 |
| `matches.h5` 存储 pair / exhaustive pair | 157 / 231（68.0%） | 566 / 1,275（44.4%） |
| 总匹配数（`matches.h5`） | 68,914 | 37,642 |
| 每存储 pair 的匹配数 mean / median / max | 438.9 / 53 / 2,681 | 66.5 / 31 / 767 |
| 每 exhaustive pair 平均匹配数 | 298.3 | 29.5 |
| `matches.h5` 大小 | 1,182,704 B | 876,200 B |
| 平均字节/匹配；字节/exhaustive pair | 17.16 B；5,119.9 B | 23.28 B；687.2 B |
| `colmap.db` 大小 | 2,031,616 B（~1.94 MiB） | 1,732,608 B（~1.65 MiB） |
| `colmap.db` 每图 / 每 exhaustive pair | 92,346 B / 8,795 B | 33,973 B / 1,359 B |
| DB `matches` 行数 / 有匹配 pair 数 | 68,914 / 157 | 37,642 / 566 |
| DB `two_view_geometries` 内点总数 / 非零 pair 数 / 中位 / 最大 | 68,048 / 144 / 52.5 / 2,681 | 29,201 / 458 / 29 / 677 |
| `colmap_rec_aliked` maps / 总大小 | 1 个 / 2,881,769 B | 2 个 / 1,398,902 B |
| 其中 cameras / images / points3D | 1,064 / 2,160,700 / 720,005 B（map 0） | 1,064+200 / 1,083,662+197,036 / 101,540+15,400 B |

补充：
- `matches.h5` 的数据集是 **int64**（代码中 `matches.astype(np.int64)`），原始负载 16 B/匹配；文件级平均 17.2–23.3 B/匹配（含 HDF5 组/数据集开销）。存储 pair 的匹配数分布长尾：ETs 中位数 53 但均值 438.9、最大 2,681；stairs 中位数 31、均值 66.5、最大 767。
- 描述子占特征 h5 体积约 98.5%（512 B/kp），HDF5 完全未压缩（h5/raw≈1.0002–1.0004，没有 shuffle/gzip）。
- DB 很小（2 MB / 1.7 MB 量级）；`keypoints` 表保存全部 89,943 / 104,448 个二维关键点，`descriptors` 表为空；`two_view_geometries` 对未匹配/退化 pair 是零行。几何验证把 ETs 有匹配的 157 对中的 144 对保留（68,048 内点），stairs 566 对中 458 对保留（29,201 内点）。
- `colmap_rec_aliked` 模型文件体积远小于特征/匹配文件（MB 级）。

### 6.2 存储随 N 增长（按观测每图/每 pair 字节线性估算）

假设：特征 h5 每图字节固定（4096 用 ETs 观测 2,126,856 B/图；2048 用 stairs 观测 1,065,874 B/图）；`matches.h5` 用“每 exhaustive pair 观测字节”线性外推，给出 ETs-like（匹配密、4096）与 stairs-like（匹配稀、2048）两个数量级参考；shortlist50 上限按 `N*50` 对（封顶 exhaustive）估计。

| N | 特征 h5 4096 (GiB) | 特征 h5 2048 (GiB) | matches exhaustive ETs-like (GiB) | matches exhaustive stairs-like (GiB) | matches shortlist50 上限 ETs-like (GiB) | matches shortlist50 上限 stairs-like (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 0.044 | 0.022 | 0.0011（实测 0.0011） | 0.0001（按 per-pair 口径；实际 stairs 22 图不适用） | 0.0011 | 0.0001 |
| 51 | 0.101 | 0.0506 | 0.0061 | 0.0008（实测 0.0008） | 0.0061 | 0.0008 |
| 200 | 0.396 | 0.199 | 0.095 | 0.0127 | 0.048 | 0.0064 |
| 1300 | **2.575** | **1.290** | **4.026** | **0.540** | **0.310** | **0.0416** |

- 存储大头是**特征描述子**（随 N 线性，4096 为 2048 的 2×：1300 图约 2.58 GiB vs 1.29 GiB），以及**exhaustive 匹配输出**（O(N²)，1300 图 ETs-like 可达 4 GiB；shortlist50 可压到约 0.3 GiB 上限）。
- `colmap.db` 按观测每图字节粗线性外推，N=1300 约 120 MB（ETs-like）/44 MB（stairs-like）量级；SQLite 实际大小还取决于存储的匹配 BLOB 与 pair 数。
- 单看磁盘容量（剩余约 370 GB）这些都不是问题；但在 Kaggle 上还需要考虑 20 GB 提交限制（只针对 submission 文件，不针对中间特征）以及 9 小时运行预算与磁盘/内存配额。更重要的是它们带来的 **I/O 与 CPU→GPU 拷贝**：匹配循环中每对一个 pair 都从 h5 读取两张图的描述子并转成 torch tensor 再 `.to(device)`。2048 特征一对需约 2×1 MB=2.1 MB，4096 一对约 4.2 MB；N=1300 exhaustive 会产生约 **1.8 TB（2048）/3.5 TB（4096）** 的重复 CPU→GPU 数据搬运（shortlist50 上限下约 137 GB / 273 GB）；全量描述子可驻留内存/显存（1300×2048×128×4B≈1.30 GiB；4096≈2.60 GiB），但当前实现未做缓存/预加载，且 `run_local.py` 的 h5 每次检测都以 `"w"` 打开重写，无法复用既有特征。

---

## 7. 工程瓶颈与优化建议（仅供决策，尚未采纳/实施）

按预期收益/风险排序：

1. **候选 shortlist（最高杠杆，尤其 N≥200 与全量数据）**
   - N=1300 时 exhaustive pair 数是 shortlist20 的 32–65 倍、shortlist50 的 13–26 倍；匹配 wall 从 10.9 h（2048，含 pacing）降到 10–51 min 量级（含 pacing）。
   - 需配套：DINOv2 全局描述子提取 + 检索本身成本（本次未测）、召回率验证（重点是 repeats/stairs 类重复结构）、`sim_th` 与 `min_pairs` 联合调参；注意 kernel 实现中最后一张图不作为检索源与 fallback 自匹配 off-by-one 的小偏差。
   - 小数据（N≤51）收益很小，甚至 `min_pairs=50` 退化为 exhaustive；可保留 `exhaustive_if_less` 阈值。
2. **特征/匹配缓存复用**
   - 当前不带 `--clean` 也会在 `detect_aliked` 中以 `"w"` 重写 `keypoints.h5/descriptors.h5`，每次实验都重新提取；无配置指纹（dataset/num_features/resize/model version）判断是否可复用。
   - 对只改图聚类/阈值/重建参数的实验，若匹配结果（`matches.h5`）与 DB 可复用，可直接省掉提取+匹配；对只改 `min_matches`/聚类可复用特征仅重算匹配。可带来数倍到数量级实验迭代加速（但本次不改核心代码）。
3. **减少匹配循环的 I/O 与 H2D 拷贝，批量/并行评估**
   - 将描述子一次加载到 RAM/GPU 或使用更紧凑的存储，避免每 pair 重复读 h5 和 `.to(device)`；按显存预算做 pair 批处理（batch 内多对 LightGlue），减少 Python/launch 开销并提升 GPU 有效利用率。
   - 必须在批处理后重新监控并设定 pacing，确保 GPU 利用率仍 <80%；本机当前单对+pace=1.0 时匹配阶段 GPU 平均约 37–42%、峰值 50%，还有余量但需按约束验证。CPU 4 线程下的多进程并行收益主要限于 CPU 重建，GPU 任务不建议并行叠加。
4. **存储格式优化**
   - `matches.h5` 改为 int32 可将匹配原始负载从 16 B/匹配降到 8 B/匹配（需确认下游 h5_to_db 兼容性；当前代码为 int64，HDF5 未压缩）；
   - 描述子为 512 B/kp 的 float32 无压缩；若精度允许可评估压缩/量化，但会增加 CPU 开销且可能影响匹配精度，需单独实验验证，不在本次工程画像中直接假设可行。
5. **完善阶段计时与预算/超时控制**
   - 目前 `run_local.py` 只打印检测、匹配、RANSAC、重建 4 段；DB 导入、启动、聚类、写回只能从日志时间戳间接推断。建议显式记录所有阶段与每 dataset wall，并配合 9 h 截止做分阶段超时/降级/增量提交（本地 `run_local.py` 是一次性写 submission；kernel_gpu_v3 已有增量写 submission 的做法可参考）。
   - 本次 `gpu_pace=1.0` 使 GPU 阶段 wall 约翻倍：做 Kaggle 时间预算时既要用含 pacing 的 wall（如果沿用同一策略），也要给出纯工作估算；若资源策略允许更低 pace，可在监控确认峰值 <80% 的前提下缩短匹配 wall（最多约 2×），但这需要学习者批准，不属于本实验改动。
6. **重建（COLMAP）稳健性与成本**
   - 小数据上重建已是第二大项（9.5–15.0 s，占 15.6–47.5%）且方差明显：ETs 21/22 vs 历史 22/22，stairs 44/51 vs 历史 35/51 与 26/51。应优先关注重建随机性、largest-map 选择、失败重试/预算；N 大时重建可能成为主要成本，需单独 profile，不能用本表线性外推。
   - RANSAC 仅 0.1–0.2 s（<0.5%），DB 导入 ≤1.3 s，聚类/写回 0.01–0.03 s，均不值得作为首批优化目标；启动 2.2–2.9 s 是固定成本，对大量小数据集合有影响但不改变大 N 结论。

---

## 8. 假设、异常与局限

### 8.1 发现的异常/值得注意现象

- **匹配可复现，重建不可复现**：run1/run3 总匹配数与既有 `featureout` 完全一致（68,914 / 37,642），但 run1 注册 21/22（历史基线 22/22）；由 `graph clusters assigned to 19 registered images` 可推断全部 19 张场景图均已注册，missing 的是 1 张 GT outlier。stairs run3 注册 44/51，明显高于历史 EXP-004b 的 35/51 与 EXP-006 的 26/51（maps 数同为 2，但历史一次为 3 maps）；本次 auto 图聚类判定 modularity=0.285 < 0.35 跳过，与 EXP-004b 的 0.284 一致。这再次说明 COLMAP 重建结果的单次差异很大。
- **ETs 2048 重建 15.0 s 比 ETs 4096 的 9.5 s 更慢**：同 dataset、同 4 线程、同参数，仅特征数不同；不能据此说 2048 重建更慢，更可能是增量重建初始化/随机性导致。这也使 run2 的阶段占比呈现“重建 47.5% 第一、匹配 34.9% 第二”的特殊画面。
- **启动耗时**：约 2.2–2.9 s（含 PowerShell/run_env 与 torch/lightglue/pycolmap 导入），在 22–51 图运行中占 2.7–7.1%。
- **`gpu_pace=1.0` 的 wall 双倍效应**：匹配实测 46.68 ms/pair（2048 池化）包含 pacing 休眠；若误当纯算法耗时会把匹配成本高估约 2×。反过来，纯工作估算 wall/2 是上界（定时区间还包含加载/拷贝/开销），真实纯 GPU kernel 时间可能略低。
- **精度/静态产物细节**：`matches.h5` 为 int64；HDF5 未压缩；DB `descriptors` 表为空；DB 含 231/1275 行匹配记录但其中仅 157/566 非零；`two_view_geometries` 内点非零 pair 为 144/458。
- **shortlist 源码检查发现**（只读）：`get_image_pairs_shortlist` 的 `for st_idx in range(num_imgs-1)` 使最后一张图不作为检索源；fallback `argsort(dm[st_idx])[:min_pairs]` 把自身算入后再 `continue`，会导致严格 fallback 时实际约 K−1 个其他邻居；另外 `sim_th` 宽松时可能多于 K 个。外推表用的是 N*K/2–N*K 包络，不受单个 off-by-one 影响，但精确短名单数量需要在 DINOv2 检索真正运行后用实测统计（如 `notes/04_retrieval_and_shortlist.md` 所列待办）。

### 8.2 局限

- 每个配置只跑 1 次，无重复；除匹配计数可精确复现外，重建阶段 wall 与注册数存在随机性（尤其 stairs），单次阶段占比（如重建 22.8% vs 47.5%）不宜过度精确解读。
- 阶段计时打印只到 0.1 s：ETs 的 RANSAC 0.1 s 在分辨率边界，因此 0.43 ms/pair 只能当作“<0.5 ms/pair 量级”，不能用于精细比较。
- 外推是数量级估算：假设每 pair 匹配耗时在所有 N/场景保持 46.68 ms（2048）或 109.09 ms（4096），未考虑 GPU 调度、内存压力、失败重试、图对内容差异、min_matches 过滤导致的存储差异；shortlist 未计算 DINOv2 成本与召回变化，且用对称/无互惠包络而非实际检索结果；重建、DB 导入与启动未纳入大规模时间估算（仅提取成本做了线性估算）。
- 存储外推按观测 per-image/per-pair 字节线性放大，实际匹配密度随 dataset/场景重叠度变化，且 N=1300 的 DB/重建大小未实测；shortlist50 上限仅按 N*50 对估算，未减去互惠去重。
- 监控采样 0.5 s、nvidia-smi 解析有亚秒级阻塞开销；阶段资源统计在短阶段（RANSAC、DB 导入）可能只有 0–2 个采样点，存在边界归属误差。显存为 nvidia-smi 全卡 used 口径（含本机空闲基线约 1.6–1.7 GiB），不是进程独占值。
- 结果绑定本机环境与当前依赖版本（torch 2.12/pycolmap 3.11/RTX 5070/Windows）；Kaggle 不同 GPU（如 T4/P100）上的绝对时间会有差异，但阶段占比与配对增长关系可作为方向参考。

---

## 9. 产出文件与复现

- 脚本与包装：
  - `work/experiments/EXP-012_cost_profile.py`（静态测量、3 次运行编排、解析、单位成本、规模/存储外推、日志与 JSON）
  - `work/experiments/EXP-012_monitor.py`（psutil + nvidia-smi 监控包装、GPU>80% 连续 3 采样保护、超时终止）
- 摘要产物：
  - `work/experiments/EXP-012_cost_profile.log`（人类可读完整日志）
  - `work/experiments/EXP-012_results.json`（完整结构化结果，含每次运行 partition、phase_resources、consistency_checks、scaling、storage_scaling）
  - `work/experiments/EXP-012_report.md`（本文件）
  - `work/experiments/EXP-012_tmp/<run>/{run.log, monitor_summary.json, summary.json}`（各 run 日志/摘要，共 0.56 MiB；临时 featureout/db/重建产物已删除）
- 实验记录：`learning/experiments/EXPERIMENT_LOG.md` 追加 EXP-012 行（状态：已完成，结果待讲解）。未修改 `INITIAL_REVIEW.md`、`PROGRESS.md`、`learning/notes/`、核心代码、`data/` 或 Kaggle 提交。

复现命令（PowerShell，项目根目录）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& tools/run_env.ps1 -u work/experiments/EXP-012_cost_profile.py
# 仅基于已保留的 summary.json 重算 log/json（不重跑 pipeline）：
& tools/run_env.ps1 -u work/experiments/EXP-012_cost_profile.py --reuse-profiles
```
