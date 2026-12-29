# EXP-033 报告：自实现 Global SfM 阶段 A+B——两视图相对位姿与 SO(3) Rotation Averaging

- 状态：**已完成，结果待讲解**
- 预注册：`work/experiments/EXP-033_preregistration.json`（脚本开始计算前写入；sha256 `de7db9cc…c6f1fc`）
- 执行时间（UTC）：2026-12-22T09:57:18Z → 2026-12-22T09:57:28Z；总脚本耗时 **10.73 s**（纯 CPU，OMP/MKL=4、`cv2.setNumThreads(4)`；无 GPU、无 Kaggle、无 COLMAP mapping/BA）
- 核心结论：
  1. **阶段 A 通过预注册判据（正）**：ETs 主 K（`featureout ETs colmap_rec_aliked/0` 的 per-image SIMPLE_PINHOLE，合法性检查 21/22 + 1 张回退 DB prior）下，157 对全部完成 E+recoverPose（0 退化），96 条可靠边；其中同场景可靠边 69 条，相对旋转误差中位 **2.10°**（p90 8.32°，均值 8.03°，max 169.38°，6/69 条 >10°），内点率中位 0.989、cheirality 比中位 1.000；跨场景 22 条“可靠边”的 E 内点率中位 0.80、cheirality 1.00，但相对旋转与 GT 中位差 118.64°（几何自洽但旋转错误，与 GT 场景独立世界系/错误匹配一致）。所有约定/方向 sanity check 通过。
  2. **阶段 B 通过预注册判据（正）**：ETs 可靠边图 = 1 个 21 节点巨分量（another_ET 10 + ET 9 + outliers 2；96 边）+ 1 个孤立离群图（`outliers_out_et001/002/003` 中 `out_et002` 孤立）。最大生成树初始化 + soft_l1（f_scale=0.05 rad）鲁棒优化收敛（success=True，nfev=17，cost **1.0006→0.7788**，边残差中位 5.18°→3.93°）；**逐 GT 场景 Kabsch gauge 对齐后全局旋转误差：19 张非离群图整体中位 1.481°、mean 1.755°、p90 2.063°、max 7.295°**（another_ET 中位 1.275°/max 7.295°，ET 中位 1.889°/max 2.402°）；RA 隐含同场景可靠边相对旋转误差中位 **1.126°**（p90 3.638°），不高于阶段 A。22/22 条跨场景边优化后残差仍 >5°（中位 51.2°），被鲁棒损失实质降权/排除；与 COLMAP 重建旋转对照中位差 1.21°（another_ET）/1.78°（ET），COLMAP 自身 vs GT 中位 0.22°/0.30°。K 敏感性：DB prior pinhole 全局中位 3.539°，EXP-025 radial BA 全局中位 0.925°，均 <10°。
  3. **stairs 困难对照（负，符合预期）**：同场景相对旋转 all-pairs 中位误差 **71.59°**（可靠边中位 24.86°、p90 177.22°；180° 翻转/平面歧义与重复结构明显）；175 条可靠边（111 同场景 + 64 跨场景）连成 50 节点混合巨分量；RA 后边残差中位 41.80°→9.61°（126/175 仍 >5°），全局旋转误差（逐场景对齐）中位 **22.17°**、mean 61.15°、p90 167.42°；算法在 stairs 上失效。
  4. **阶段 C（可选）已按触发条件执行**（ETs 主运行 1.481° < 10°）：用 RA 残差 <5° 的旋转一致边（96→57 条）+ 2-core 剪叶 + 线性谱平移平均；恢复出两个独立场景的粗略相机中心形状（逐场景 Umeyama 对齐：ET 中位绝对误差 0.132、相对场景 RMS 3.00%；another_ET 中位 0.514、相对 RMS 13.10%），但远超 ETs 距离阈值（0.002–0.04），**metric 风格 mAA = 0.0**（两场景各阈值命中数均 0）。阶段 C 仅作可选探索，不作正判据，未集成。
  5. **资源/完整性**：总 wall 10.73 s（stairs 阶段 A 3.96 s + no-flip 审计 3.90 s 为主）；进程 CPU 均值 99.8%（单核）、峰值 143.3%，RSS 峰值 125.9 MB；临时目录 `EXP-033_tmp` 已清理且不存在；150 个受保护文件前后 size/mtime_ns/sha256 全一致；未改核心代码/源数据/受保护文件，未提交 Kaggle。

---

## 1. 预注册判据、固定配置与 GT 使用边界

预注册内容写在脚本顶部 `PRE_REG`，运行前落盘 `EXP-033_preregistration.json`。关键固定项：

| 项 | 固定值 / 规则 | 依据 |
|---|---|---|
| raw matches 下限 | ≥15 | 与 baseline `min_matches=15` 一致；5 点最小解有 ≥3× 冗余；数据中所有存储配对均 ≥15（ETs min 15，stairs min 15） |
| E 估计 | `cv2.findEssentialMat(p1_norm, p2_norm, I, method=cv2.RANSAC [5-point], prob=0.999, threshold=4/sqrt(f1·f2), maxIters=1000)`；每次调用前 `cv2.setRNGSeed(20261222)` | 与 EXP-024 `E_RANSAC4` 同口径（归一化 Sampson 阈值） |
| 位姿恢复 | `cv2.recoverPose(E, p1_norm, p2_norm, I, mask=maskE)`；`n_valid` = 输出 mask 的 cheirality-valid 内点数 | 标准 cheirality 检验 |
| 可靠边（GT-free） | `n_E_inliers ≥ 30` 且 `n_E_inliers/n_raw ≥ 0.5` 且 `n_valid/n_E_inliers ≥ 0.8` | 固定几何阈值；不使用 GT 选边 |
| 阶段 B 权重 | `w = n_valid`（cheirality 内点数）；残差中除以分量中位权重 `sqrt(w/median_w)` | 强同场景边权重可达 ~2354，跨场景/离群边仅 24–66 |
| 阶段 B 初始化 | 每个连通分量：root = 加权度最大节点（并列取字典序），`R_root=I`；按权重降序 Kruskal 最大生成树传播 `R_j=R_ij R_i` | 只用边权，不用 GT |
| 阶段 B 优化 | `scipy.optimize.least_squares(method='trf', loss='soft_l1', f_scale=0.05 rad, max_nfev=200, xtol=ftol=gtol=1e-10)`；参数 = 非 root 节点的绝对旋转向量；残差 = `sqrt(w_rel)·Log(R_j^T R_ij R_i) ∈ R³`（rad） | 固定 loss / 尺度；无网格搜索 |
| 阶段 B 评估 gauge | **逐 GT 场景世界系右乘对齐**：`Q = argmin Σ_i ‖R_est_i Q − R_gt_i‖_F²`，`R_aligned = R_est Q`，`err_i = geodesic(R_aligned_i^T R_gt_i)` | 对 world→camera 旋转，`R_ij=R_j R_i^T` 只在世界系右乘 `R_i→R_i Q` 下不变 |
| 判据 A | sanity 全通过 ∧ 可靠同场景边 ≥20 ∧ 中位相对旋转误差 <5° ∧ 中位内点率 ≥0.5 ∧ 中位 cheirality 比 ≥0.9 | 预注册 |
| 判据 B | ETs 主运行最大连通分量非离群估计图：逐场景对齐全局旋转误差中位 <10° ∧ 优化收敛且 cost 下降 ∧ RA 隐含同场景可靠边相对旋转误差中位 ≤ max(10°, 阶段 A 中位+2°) | 预注册 |
| 阶段 C 触发 | ETs 主运行阶段 B 全局旋转误差中位 <10° | 任务条件触发；仅可选 |
| GT 使用 | `data/train_labels.csv` **仅**用于评估、类别统计、坐标约定/方向校验；不参与边选择、权重、初始化或优化 | 任务边界 |

`sanity` = 合成 h5 方向单测 ∧ SO(3) exp/log 往返 ∧ 合成 E+recoverPose 约定检查 ∧ 合成 rotation averaging 符号/转置检查（见 §2.3）。

---

## 2. 原理、坐标/旋转方向约定与 sanity 校验

### 2.1 相机位姿与相对位姿约定

- 每张图 i 的位姿为 world→camera：`X_cam_i = R_i X_world + t_i`，相机中心 `c_i = −R_i^T t_i`（与 `third_party/metric.py::read_csv` 一致）。
- 对 canonical 无序配对 `(i,j), i<j`，`findEssentialMat(p_i,p_j)` + `recoverPose(p_i,p_j)` 返回 `(R_ij, t_ij)` 满足 **`X_cam_j = R_ij X_cam_i + t_ij`**，即：
  - `R_ij = R_j R_i^T`（把相机 i 坐标系旋转到相机 j 坐标系；**不是** `R_i R_j^T`）；
  - `t_ij = t_j − R_ij t_i`（单位向量，方向由 cheirality 确定）。
- 相对旋转与全局旋转的关系：`R_pred_ij = R_j R_i^T`；RA 残差 `r_ij = Log(R_j^T R_ij R_i) = Log(R_pred_ij^T R_ij)`，最优为 0。
- 世界系 gauge 不变性：`R_i → R_i Q`（Q∈SO(3)）保持所有 `R_j R_i^T` 不变；因此评估必须**右乘** Q 对齐（`R_est_i Q ≈ R_gt_i`）。初始推导中曾误用左乘 `R_align R_est`，导致合成 RA 与 ET 场景全局误差虚高（详见 §9）。

### 2.2 阶段 B 目标与初始化

- 每个连通分量独立优化：root 固定 `R_root=I`，非 root 节点 3 自由度旋转向量 `w_i`，`R_i=exp([w_i]_×)`；参数数 `3(n−1)`（ETs 主分量 60 个参数）。
- 初值沿最大生成树（权重 `n_valid` 降序）精确传播：`R_child = R_parent_edge R_parent`，所有树边初值残差为 0（`edge_residual_deg_before` median 5.18° 来自非树边）。
- 权重处理：`w_rel = n_valid / median(n_valid)`，残差乘 `sqrt(w_rel)`；ETs 主分量 `w_rel ∈ [0.0713, 6.996]`（对应 `n_valid` 24–2354，中位 336.5）。
- 鲁棒损失：`soft_l1`，`f_scale=0.05 rad`。跨场景/离群边权重低（sqrt 0.27–0.4），大残差进入线性区，梯度饱和，因此对强同场景边主导的内部结构影响有限。

### 2.3 约定与数值 sanity check（全部通过）

| 检查 | 结果 | 判定 |
|---|---|---|
| 合成 h5 方向单测（构造 `b.png→a.png` key1>key2 与 `a.png→b.png` 两种存储方向） | 规范化后 rows 与期望逐行一致 `[[0,2],[2,0],[3,1],[4,1],[5,0]]`；不翻转列的错误版本得到 `[[0,2],[1,4],[2,0],[3,1],[5,0]]` 不同 | ✅ |
| SO(3) `exp/log` 往返（50 个随机向量 + 近零 + 近 π） | 最大角误差 `1.71e-6°` | ✅ |
| 合成 E + recoverPose（300 点，`X2=R_gt X1+t_gt`） | `angle(R_est^T R_gt)=0.0000°`；错误转置 `angle(R_est R_gt)=33.07°`；`t_est·t_gt=1.000000`；cheirality 300/300 | ✅ |
| 合成 Rotation Averaging（7 节点 11 条精确边，无 outlier） | 全局中位误差 0.0°、max 0.0°、相对边中位误差 0.0° | ✅ |
| 合成 Rotation Averaging + 1 条低权 gross outlier 边（w=20 vs 110–120） | outlier 边残差 82.08°；inlier 边残差中位 0.647°；全局中位 0.635°、max 1.558°（soft_l1 非红降损失的低权 outlier 仍有小幅有界拉动） | ✅ |
| 真实数据 no-flip 审计（ETs 主 K，仅评估；模拟 EXP-031 bug） | 正确方向同场景 all-pairs 相对旋转误差中位 **2.24°**；不翻转列时中位 **74.90°**（p90 169.38°，71 对可评估，5 对越界/退化跳过） | ✅ 方向 bug 会彻底破坏相对位姿 |

---

## 3. 数据、匹配方向校验与相机内参 K

### 3.1 数据概况（只读）

| 数据集 | 图像 | GT 场景 | keypoints | 存储配对（=无序对） | `key1>key2` 存储条目 | 总匹配 | raw/对 min/med/max | 同/跨/离群对 | 文件 sha256（前 12） |
|---|---:|---|---:|---:|---:|---:|---|---|---|
| ETs | 22 | another_ET 10，ET 9，outliers 3 | 89,943 | 157 | **125（79.6%）** | 68,914 | 15 / 53 / 2,681 | 76 / 50 / 31 | kp `a5b3f9aca75e`，mt `022876f4ae21` |
| stairs | 51 | stairs_split_1 28，stairs_split_2 23 | 104,448 | 566 | **210（37.1%）** | 37,642 | 15 / 31 / 767 | 313 / 253 / 0 | kp `920d736d11fc`，mt `42cb13809af0` |

- 两数据集 `rows/cols` CSV 校验均 0 越界、0 精确重复行、0 many-to-one、keypoints 全部落在 DB 图像分辨率范围内（`[0,W]×[0,H]`）；h5 key 集合 = DB images = labels 图像集合；`data/train_labels_{ds}.csv` 与主表过滤集合一致（ETs 22、stairs 51）。
- 所有 raw pairs ≥15，未触发跳过；E 估计 0 退化（ETs 157 对、stairs 566 对）。

### 3.2 匹配方向约定与单元校验

- `third_party/h5_to_db.py::add_matches` 把 `matches.h5[group[key_1]][key_2]` 的每行 `(c0,c1)` 直接写入 `id_1=key_1, id_2=key_2`，即：**c0 索引 key_1，c1 索引 key_2**。
- 本实验 `load_matches_h5` 归并为 canonical 无序对 `(a,b), a<b` 时：若存储 `key_1<key_2` 保留列序；若 `key_1>key_2` 则**交换两列**（`arr[:, ::-1]`）。读取后按 `(col0,col1)` 字典序排序。
- 小单元校验 `orientation_unit_test`（合成 h5）：同时包含 `b→a`（key1>key2）与 `a→b` 两种存储方向，验证规范化后列 0 指向 a、列 1 指向 b 且与期望逐行一致，不翻转的错误版本必不同；通过。
- 真实数据审计：ETs `key1>key2` 占 79.6%、stairs 37.1%；正确方向下 ETs 同场景相对旋转中位误差 2.24°，no-flip 下 74.90°（见 §2.3），证明该翻转逻辑是必要的。

### 3.3 相机内参 K：来源、合法性检查与处理

合法性检查：参数有限；`f>0`；`0<cx<W, 0<cy<H` 且主点居中（`0.25W≤cx≤0.75W`、`0.25H≤cy≤0.75H`）；`f_ratio=f/(1.2·max(W,H)) ∈ [0.3,1.5]`；`|k|≤1.0`；radial 在角点可逆（`k<0` 时 `r_d/r_d,max ≤0.90`）；相机宽高必须与 DB 中该图尺寸一致（每张图独立 K，不跨分辨率混用）。

| 数据集 / 用途 | K 来源 | 合法 / 回退 | 模型 | 分辨率组（张数） | f 范围 (px) | f_ratio 范围 | k 范围 | 处理 |
|---|---|---|---:|---|---:|---|---:|---|
| **ETs 主 K**（`recon_pinhole`） | `work/featureout/ETs/colmap_rec_aliked/0/cameras.bin`（已有重建 per-image 相机） | **21 / 1**：`outliers_out_et001` f_ratio=1.790 非法 → 回退 DB prior pinhole | SIMPLE_PINHOLE | 360×640 (10), 480×640 (9), 262×450, 300×300, 344×500 各 1 | 167.58–773.18（19 张非离群：another_ET 535.9–554.4，ET 716.9–728.0） | 0.466–1.289 | 0 | 归一化 `(p−[cx,cy])/f`；主点全部 `(W/2,H/2)` |
| ETs 敏感性 `db_prior_pinhole` | `featureout/ETs/colmap.db` 初始 prior 相机 | 22 / 0 | SIMPLE_PINHOLE | 同上 | 360–768（=1.2·max(W,H)） | 1.000 | 0 | 同上 |
| ETs 敏感性 `exp025_radial` | `EXP-025_tmp/artifacts/ETs_radial_fresh_rep1/run_summary.json` BA 后相机（sha256 `…` 见 JSON） | **21 / 1**：`outliers_out_et003` k=2.5788 非法（|k|>1）→ 回退 recon pinhole f=773.18；其余 21 张合法 | SIMPLE_RADIAL 21 + SIMPLE_PINHOLE 1 | 同上 | 229.88–773.18 | 0.639–1.289 | −0.1900–+0.0211 | radial 用 `cv2.undistortPointsIter(K,[k,0,0,0], count+eps 100 iters, 1e-12)` 去畸变；主点均中心 |
| **stairs 主 K**（困难对照） | `featureout/stairs/colmap.db` prior 相机（全部 51 图） | 51 / 0 | SIMPLE_PINHOLE | 1280×1024 (51) | 1536.0（=1.2·1280） | 1.000 | 0 | 归一化 `(p−[cx,cy])/f` |

- 说明：`featureout/stairs/colmap_rec_aliked/0` 只覆盖 22/51 图（baseline 最大 map），且 f 范围 234.4–1984.9（1 张 f_ratio=0.153 非法，其余离散极大），作为 stairs K 既不全也不稳定；因此 stairs 主 K 用完整、合法的 DB prior pinhole。EXP-024 已显示 prior K 与 BA K 对 E 的 AUC 几乎相同（差 <0.008）。
- ETs 主 K 来自现有 featureout 重建相机（BA 优化 simple-pinhole），但注意该重建使用了同一批 matches，存在**循环性**；因此同时报告 DB prior pinhole 与 EXP-025 radial BA 两套敏感性 K（均合法、结果方向一致）。
- 所有 22 个 ETs 主 K、51 个 stairs K 过合法性检查；`all_cx_cy_central=True`。

---

## 4. 阶段 A：两视图相对位姿结果

### 4.1 ETs 主运行（`ETs_primary`，recon pinhole K）

157 对、0 退化、0.561 s；可靠边 96/157（阈值 `nE≥30, inlier_ratio≥0.5, cheirality_ratio≥0.8`，GT-free）。相对旋转误差 = `geodesic(R_est^T R_gt_rel)`，GT 仅评估：

| 类别 | all 对数 | 可靠边数 | all rel err 中位/p90 (°) | 可靠边 rel err 中位 / mean / p90 / max (°) | 可靠边 inlier_ratio 中位 | 可靠边 cheirality 比中位 |
|---|---:|---:|---|---|---:|---:|
| **same_scene** | 76 | **69** | 2.24 / 49.52 | **2.10** / 8.03 / 8.32 / 169.38 | 0.989 | 1.000 |
| cross_scene | 50 | 22 | 105.73 / 163.13 | 118.64 / 112.46 / 161.97 / 173.39 | 0.804 | 1.000 |
| outlier_involved | 31 | 5 | —（GT 旋转为 NaN） | — | 0.922 | 0.960 |

- 同场景 69 条可靠边中 6 条 >10°：3 条低内点边（39–54 内点，误差 78.4°/81.3°/169.4°）+ 3 条较高内点边（`another_et007↔another_et010` nE=210/nvalid=186 err 31.3°；`et_et000↔et_et007` nE=160 err 13.4°；`et_et004↔et_et005` nE=293 err 12.5°）。这些是 E 分解的 twisted-pair/平面退化或错误匹配，权重相对强边（nvalid 400–2354）较小。
- 交叉验证：错误转置约定 `geodesic(R_est R_gt_rel)` 在同场景可靠边中位 **64.51°**（正确约定 2.10°），再次确认 `R_ij=R_j R_i^T` 方向正确。
- **跨场景边的性质**：50 对跨场景全部 GT 相对旋转差 ≥26.8°（中位 105.73°），但 E 仍能在其中找到内点（可靠 22 条：nE 中位 39，内点率中位 0.80，cheirality 1.0）。与 EXP-024 结论一致：**两视图几何自洽不等于场景身份正确**；内点率/cheirality 不能区分跨场景错误边，只能靠多视图旋转一致性/鲁棒优化处理。注意 GT 的 ET 与 another_ET 是独立场景（各自世界系不同，metric 逐场景 Horn 对齐），因此跨场景“GT 相对旋转误差”仅作诊断，并非物理可辨识量。
- 判据 A：sanity 全过；可靠同场景 69≥20；中位 2.10°<5°；内点率 0.989≥0.5；cheirality 1.000≥0.9 → **passed=True**。

### 4.2 ETs K 敏感性与 stairs 困难对照的阶段 A

| run | K | 可靠边 | 同场景可靠边 | 同场景可靠 rel err 中位 / p90 / max (°) | 同场景可靠 inlier/cheirality 中位 | 跨场景可靠边 | 时间 (s) |
|---|---|---:|---:|---|---:|---:|---:|
| **ETs_primary** | recon pinhole | 96 | 69 | **2.10** / 8.32 / 169.38 | 0.989 / 1.000 | 22 | 0.561 |
| ETs_sens_prior | DB prior pinhole | 93 | 69 | 4.62 / 15.08 / 90.00 | 0.979 / 1.000 | 19 | 0.578 |
| ETs_sens_radial | EXP-025 radial BA | 96 | 70 | 1.72 / 6.94 / 168.96 | 0.988 / 1.000 | 21 | 0.556 |
| stairs_primary | DB prior pinhole | 175 | 111 | **24.86** / 177.22 / 179.97 | 0.743 / 1.000 | 64 | 3.960 |

- ETs K 越接近真实标定（radial BA > recon pinhole > prior），同场景相对旋转误差越小（1.72° vs 2.10° vs 4.62°）；三者都在“可解释”范围内，结论对 K 来源不敏感。
- **stairs 阶段 A**：566 对 0 退化；313 对同场景 all-pairs 误差中位 **71.59°**（p90 175.95°），可靠同场景 111 条中位 24.86°、p90 177.22°；误差分布（111 条）：<5° 11 条、5–20° 36 条、20–90° 25 条、90–150° 8 条、>150° 31 条——大量 180° 翻转（twisted-pair / 重复楼梯结构）和错误匹配；inlier ratio 中位 0.74、cheirality 1.00 仍显示“几何自洽”。跨场景可靠 64 条（中位 65.96°）。额外快速诊断（未写入 results JSON）：改用 EXP-025 `stairs_radial_rep2` / `stairs_pinhole_rep2` K 后同场景 all-pairs 中位仍 ~65–72°，K 不是 stairs 失败的主因。

---

## 5. 阶段 B：Rotation Averaging

### 5.1 ETs 主运行：连通分量与初始化（`ETs_primary`）

- 可靠边图：**连通分量 0 = 21 节点 / 96 边**（another_ET 10 + ET 9 + outliers 2：`outliers_out_et001`、`outliers_out_et003`）；**分量 1 = 孤立节点** `outliers_out_et002`（无可靠边 → 无旋转估计）。
- root = `another_et_another_et002.png`（加权度最大）；最大生成树 20 条边：19 条高权同场景边 + 1 条跨场景边 `another_et002↔et_et007`（w=62，连接两个场景子树）。两个离群图作为叶节点挂到 `another_et001`：`out_et001`（w=48）、`out_et003`（w=26）。
- 初始化含义：another_ET 与 ET 各自子树内相对旋转由强同场景树边确定；ET 子树相对根节点的**跨场景 gauge** 由一条低权跨场景边（w=62）任意指定，跨场景 gauge 本身不可由错误边正确确定（由后续逐场景对齐吸收）。

### 5.2 ETs 主运行：优化过程与收敛

| 指标 | 数值 |
|---|---|
| 分量 0：自由节点 / 参数 | 20 / 60；loss=soft_l1，f_scale=0.05 rad，max_nfev=200 |
| 权重（n_valid）：中位 / `w_rel` 范围 | 336.5 / [0.0713, 6.996]（n_valid 24–2354） |
| 优化状态 | success=True，status=2，**nfev=17**，njev=16，optimality=5.25e-7，耗时 0.071 s |
| 鲁棒 cost（与 scipy 一致） | **1.0006 → 0.7788**（decreased=True） |
| 加权残差范数（sqrt(w_rel)·rad） | 3.1027 → 2.5801 |
| 全部 96 边无权重残差角：中位 / mean / p90 / max | 优化前 **5.183°** / 25.67° / 94.54° / 170.13° → 优化后 **3.933°** / 20.81° / 76.98° / 170.03° |
| 优化后残差 >5° 边数 | 39/96（其中同场景 13/69，跨场景 22/22，离群 4/5） |

说明：全部边残差中位数/p90 仍大，是因为 96 条边里包含 22 条本质错误/跨场景边 + 离群边 + 若干同场景坏边（它们被 soft_l1 降权，优化器优先满足强同场景边）；同场景可靠边自身残差中位 1.77°。

### 5.3 ETs 主运行：全局旋转误差（逐 GT 场景右乘 Kabsch 对齐，评估）

- 公式：对每个 GT 场景 S，`Q_S = argmin Σ_{i∈S} ‖R_est_i Q − R_gt_i‖_F²`（SVD of `Σ R_est_i^T R_gt_i`），`err_i = geodesic((R_est_i Q_S)^T R_gt_i)`。

| 场景 / 范围 | n | min (°) | 中位 (°) | mean (°) | p90 (°) | max (°) |
|---|---:|---:|---:|---:|---:|---:|
| **another_ET** | 10 | 0.492 | **1.275** | 1.770 | 2.292 | 7.295（`another_et010`） |
| **ET** | 9 | 1.217 | **1.889** | 1.739 | 2.063 | 2.402 |
| **整体（19 张非离群估计图）** | 19 | 0.492 | **1.481** | 1.755 | 2.063 | 7.295 |

- 逐图误差（°）：another_ET — 001:1.481, 002:1.601, 003:1.329, 004:1.736, 005:0.805, 006:1.221, 007:0.528, 008:1.215, 009:0.492, 010:7.295；ET — 000:1.978, 001:1.253, 002:1.217, 003:1.977, 004:1.341, 005:1.624, 006:1.889, 007:1.965, 008:2.402。
- 单参考对齐（`another_et001` 为参考，`Q=R_est_ref^T R_gt_ref` 全局一个 gauge）整体中位 8.77°、p90 110.82°、max 111.47°：另一场景（ET）整体相差约 110°，反映**两场景间 gauge 由错误跨场景边任意决定**，且 GT 两场景世界系独立；因此逐场景对齐是合理主指标。
- 边一致性（可靠边）：
  - same_scene（69 条）：优化后残差中位 1.770°、p90 5.942°；>5° 13/69；**RA 隐含相对旋转 `R_j R_i^T` vs GT 误差中位 1.126°、mean 1.883°、p90 3.638°、max 7.79°**（全部 76 条同场景对 RA 隐含误差中位 1.253°、p90 3.926°、max 8.771°）。
  - cross_scene（22 条）：残差优化前中位 73.16°→优化后 **51.23°**（p90 96.19°，min 8.16°），**22/22 仍 >5°** → 被鲁棒核实质当作 outlier 降权/排除。
  - outlier_involved（5 条）：残差前 26.08°→后 16.90°，4/5 >5°（树边 `out_et003↔another_et001` 残差≈0 是叶节点构造使然）。
- 与 COLMAP 重建旋转对照（`featureout/ETs/colmap_rec_aliked/0/images.bin`，逐场景右乘对齐）：

| 场景 | 共同图 | RA vs COLMAP 中位 (°) | COLMAP vs GT 中位 (°) | RA vs GT（同子集）中位 (°) |
|---|---:|---:|---:|---:|
| another_ET | 10 | 1.208（p90 2.145） | 0.222（max 0.520） | 1.275 |
| ET | 9 | 1.776（p90 1.968） | 0.298（max 0.685） | 1.889 |

  COLMAP 使用全部 matches 做增量 SfM+BA，旋转精度 ~0.2–0.3°；本实验纯两视图 E + 仅旋转平均达到 1–2° 量级，与 COLMAP 差约 1.2–1.8°，属合理差距。

### 5.4 离群图状态（ETs）

- `outliers_out_et002.png`：无可靠边（孤立），**无旋转估计**（预期：匹配少且不可靠）。
- `outliers_out_et001.png`、`outliers_out_et003.png`：作为叶节点经 1 条可靠边（nvalid=48/26）挂在 another_ET 主分量上，RA 赋了旋转值（root gauge 下）；但 GT 对其旋转为 NaN，**无法验证有效性**，且 4/5 条离群相关可靠边优化后残差 >5°，其旋转不具可信度（仅叶边自洽）。结果 JSON 中保留其 root-gauge 旋转矩阵，评估时剔除。

### 5.5 ETs K 敏感性（同一固定阈值/权重/loss）

| run | K | 可靠边 | 分量 | 优化（nfev，cost） | 全局旋转误差中位 / mean / p90 / max (°) | 分场景中位 (°) | 同场景可靠边 RA 隐含相对误差中位 / p90 (°) | 同场景 >5° 边 |
|---|---|---:|---|---|---|---:|---|---:|
| **ETs_primary** | recon pinhole | 96 | 21+1孤立 | 17；1.0006→0.7788 | **1.481** / 1.755 / 2.063 / 7.295 | another 1.275，ET 1.889 | 1.126 / 3.638 | 13/69 |
| ETs_sens_prior | DB prior pinhole | 93 | 21+1孤立 | 16；1.0032→0.7279 | 3.539 / 4.180 / 6.523 / 11.001 | another 5.030，ET 2.381 | 3.902 / 9.980 | 22/69 |
| ETs_sens_radial | EXP-025 radial BA | 96 | 21+1孤立 | 23；0.9084→0.7187 | **0.925** / 1.214 / 1.369 / 6.158 | another 0.909，ET 0.952 | 1.079 / 2.179 | 8/70 |

三套 K 全部 <10°；radial 最佳（0.925°），prior 最差（3.539°）但仍远优于阈值。跨场景边在三个 K 下均为 100% >5° 残差（19–22/19–22）。判据 B：最大分量 19 张非离群估计图中位 1.481°<10°，优化 success 且 cost 下降，RA 隐含相对误差 1.126° ≤ max(10°, 2.098+2)=10° → **passed=True**。

### 5.6 stairs 困难对照（阶段 B，`stairs_primary`）

- 可靠边 175 条（同 111 / 跨 64），连通分量 0 = **50 节点 / 175 边**（stairs_split_1 27 + stairs_split_2 23，混合），分量 1 = 孤立 `stairs_split_1_…667117`（28 张 split_1 中 1 张无可靠边）。
- root = `stairs_split_2_1710453786375.png`；49 个自由节点 / 147 参数；success=True，nfev=29（0.385 s）；鲁棒 cost **8.975→3.427**；边残差中位 **41.80°→9.61°**、p90 105.35°→49.69°、max 170.90°→150.98°；优化后 >5° 边 **126/175**（同场景 81/111、跨场景 45/64）。
- 全局旋转误差（逐场景 Kabsch 对齐）：

| 场景 / 范围 | n | 中位 (°) | mean (°) | p90 (°) | max (°) |
|---|---:|---:|---:|---:|---:|
| stairs_split_1 | 27/28 | 17.12 | 40.81 | 158.62 | 171.58 |
| stairs_split_2 | 23/23 | 26.73 | 85.02 | 168.87 | 176.82 |
| **整体** | 50 | **22.17** | 61.15 | 167.42 | 176.82 |

- RA 隐含同场景可靠边相对旋转误差中位 20.92°、p90 177.81°；比阶段 A 单边中位 24.86° 仅略降，远未收敛到一致解。
- COLMAP 对照（stairs 重建仅 22 图部分 map）：split_1 共同 9 图，RA vs COLMAP 中位 15.67°，COLMAP vs GT 中位 6.43°（mean 43.2°）；split_2 共同 13 图，RA vs COLMAP 26.10°，COLMAP vs GT 中位 53.50°——stairs 上不仅 E 相对位姿大面积错误（含大量 180° 翻转），COLMAP 自身在 split_2 子集也严重失败，与 EXP-004b/006/009/011/024/025 的重复结构结论一致。

---

## 6. 阶段 C（可选，已按触发条件执行）

- **触发**：ETs 主运行阶段 B 最大分量非离群估计图中位全局旋转误差 1.481° <10° → `triggered=True`。
- **方法**（GT-free）：(1) 仅保留 RA 后旋转残差 <5° 的可靠边（96→57：同场景 56、跨场景 0、离群 1）；(2) 过滤后图连通分量 + 迭代删除度 ≤1 节点（2-core，剪掉叶节点 `out_et003`）；(3) 每个分量 root 固定 `c_root=0`，对每条边 `(a,b)` 计算世界系单位方向 `d_ab = −R_b^T t_ab`（= `c_b−c_a` 方向），权重 `w=n_valid/median`，最小化 `Σ w_e ‖(I−d_e d_e^T)(c_b−c_a)‖²`，取约化矩阵 `L=Σ w B_e^T (I−d_e d_e^T) B_e` 的最小特征向量（RMS 半径归一化为 1）；(4) 评估：逐场景 Umeyama 相似变换对齐 + `third_party/metric.py` 的 `register_by_Horn`（inl_cf=0, strict_cf=-1）与 `mAA_on_cameras`（skip_top=2, to_dec=3）风格 analog（GT 仅评估）。
- **过程透明记录**：最初尝试非线性 soft_l1 最小二乘 + 尺度惩罚，在齐次 cross-product 目标下退化为 C≈0 / 单点局部化解（`stage_c_translation_averaging_nonlinear_prototype`，保留作审计、不调用）；改为“旋转一致边 + 2-core + 线性谱特征向量”后得到下述结果。

| 分量 | 原始节点/边 → 2-core | 场景组成 | root | 最小 3 特征值 | 边方向残差 中位 / p90 / max (°) |
|---|---|---|---|---|---:|
| comp0 | 11/32 → **10/31**（剪 `out_et003`） | another_ET 10（+1 outlier 被剪） | another_et002 | 0.000989, 0.006555, 0.05574 | 1.433 / 2.930 / 3.39 |
| comp1 | 9/25 → **9/25** | ET 9 | et_et001 | 0.001592, 0.018636, 0.25385 | 1.641 / 3.489 / 4.61 |

| 场景 | 估计中心 | Umeyama 绝对误差 中位 / p90 / max | 相对场景 GT RMS 中位 / p90 | 场景 GT RMS | 各阈值命中数（0.002–0.04） | metric 风格 Horn mAA |
|---|---:|---|---:|---:|---|---:|
| ET | 9/9 | 0.1324 / 0.1621 / 0.1717 | **0.0300** / 0.0368 | 4.408 | 全 0 | **0.0** |
| another_ET | 10/10 | 0.5141 / 0.8811 / 1.0696 | **0.1310** / 0.2245 | 3.925 | 全 0 | **0.0** |

- 19 张图整体相对中心误差（相对场景 RMS）中位 0.0708、p90 0.2063、max 0.2725；三个离群图均无 center。
- **结论**：线性平移平均能恢复两个场景的粗相对布局（ET 相对 RMS 3.0%，another_ET 13.1%；方向残差 1.4–1.6°），但绝对误差 0.13–0.51 远大于 ETs 阈值 0.002–0.04，metric 风格 mAA 0.0；缺少尺度一致性、全局 BA/三角化精化，不能作为度量级定位。阶段 C 仅作条件触发的可选探讨，不算正判据，不集成。

---

## 7. 预注册判据核对

| 判据 | 预注册定义 | 实测 | 判定 |
|---|---|---|---|
| sanity | h5 方向单测、SO(3) 往返、合成 E/recoverPose、合成 RA 全通过 | 全部 passed=True | ✅ |
| **阶段 A** | 可靠同场景边 ≥20；相对旋转误差中位 <5°；中位内点率 ≥0.5；中位 cheirality ≥0.9 | 69 条；2.10°；0.989；1.000 | **通过（正）** |
| **阶段 B** | ETs 主运行最大分量非离群估计图逐场景对齐全局旋转误差中位 <10°；优化收敛/cost 下降；RA 隐含同场景可靠边相对误差中位 ≤ max(10°, A中位+2°) | 19 张，1.481°（p90 2.063°）；success=True，cost 1.0006→0.7788；1.126° | **通过（正）** |
| K 敏感性（辅助） | 不参与主判据 | prior 3.539°、radial 0.925°，均 <10° | 稳健 |
| stairs 困难对照 | 观察项（不作正判据） | 阶段 A 同场景可靠中位 24.86°（all 71.59°）；阶段 B 全局中位 22.17°、p90 167.42°；126/175 边 >5° | 失败（符合困难对照预期） |
| 阶段 C（可选） | 仅当 B 中位 <10° 触发；不作正判据 | 已触发；相对 RMS 3.0%/13.1%，mAA 0.0 | 可选探索，度量精度未达 |

---

## 8. 资源、清理与完整性

| 项目 | 数值 |
|---|---|
| 环境 | Python 3.10.20、Windows-10-10.0.19045、numpy 2.2.6、cv2 4.13.0、scipy 1.15.3、h5py 3.12.1、pycolmap 3.11.1、psutil；`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`OPENBLAS/NUMEXPR=4`、`cv2.setNumThreads(4)`；CPU only |
| 总 wall | **10.73 s**（脚本 UTC 09:57:18→09:57:28） |
| 阶段耗时 | unit/sanity 0.016 s；load data+K 0.111 s；ETs_primary Stage A 0.561 + B 0.073 + eval 0.004；ETs_sens_prior 0.578 + 0.070 + 0.004；ETs_sens_radial 0.556 + 0.102 + 0.004；stairs Stage A 3.960 + B 0.385 + eval 0.008；no-flip 审计 3.898 s；Stage C 0.021 s；cleanup 0.000 s |
| CPU / 内存（psutil 0.1 s 采样，97 samples） | 进程 CPU 平均 **99.8%**（≈1.0 核），峰值 143.3%；系统 CPU 平均 8.46%、峰值 19.4%；CPU user 10.625 s + sys 0.203 s；**RSS 峰值 125.95 MB**（均值 119.67 MB），峰值工作集 125.95 MB；无 GPU |
| 清理 | `work/experiments/EXP-033_tmp/` 已删除不存在；调试期间清理探索脚本/日志/CSV/控制台日志共 ~177 KiB（其中最终 results.json 记录的最终运行清理数 `removed_files=[]`、`removed_bytes=0`、`tmp_dir_removed=True`）；外部控制台日志在系统 Temp，不在项目内 |
| 完整性 | 运行前后对 150 个受保护文件（`work/featureout` 全部、`data` 全部、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION}.md`）做文件集/size/mtime_ns/sha256 快照：**all_unchanged=True**（added=[]，removed=[]，changed=[]）；`EXPERIMENT_LOG.md` 脚本运行期间未改动，脚本结束后仅按任务追加 EXP-033 一行 |
| 源数据哈希 | ETs kp `a5b3f9ac…8758`、matches `022876f4…80f5`；stairs kp `920d736d…0035`、matches `42cb1380…be25f`（与 EXP-032 一致） |

---

## 9. 异常、透明记录与局限

1. **开发迭代与修复（阈值/判据未因此改动）**：
   - 先用一次性探索脚本在 `EXP-033_tmp` 中核对 h5 方向统计、合成 E/recoverPose 约定与各 K 变体的相对旋转误差量级；固定阈值（nE≥30、inlier_ratio≥0.5、cheirality≥0.8、f_scale=0.05 rad、max_nfev=200）在正式脚本运行前写入预注册，**未根据 GT 调整阈值或网格式搜索**。
   - 正式脚本首轮运行暴露 `numpy.eye(N,3,3)` 形状问题（第三参是 diagonal offset）→ 改为 broadcast 单位阵；SO(3) 往返测试阈值 1e-6° 对近 π fallback 过严（实际最大 1.71e-6°）→ 放宽数值容差到 1e-4°；合成 RA 测试最初误加重复边/未测鲁棒子项 → 拆成“精确一致性”和“带 1 条低权 outlier”两项。
   - **评估 gauge 公式修正**：最初 Kabsch 实现为左乘 `R_align R_est ≈ R_gt`，对 world→camera 旋转不是 gauge（正确为右乘 `R_est Q ≈ R_gt`；`R_ij=R_j R_i^T` 仅在 `R_i→R_i Q` 下不变）。修正后合成 RA 精确图误差为 0，ETs 主运行全局误差由误报的 another_ET 1.67°/ET 16.95° 变为正确的 1.275°/1.889°。该修正只涉及评估对齐，不涉及估计/优化。
   - `robust_cost_soft_l1` 初版与 scipy `soft_l1` cost 差常数因子 `1/f_scale²`；修正为与 `res.cost` 完全一致（最终运行 cost_initial_computed == scipy 口径，cost_final_computed == res.cost）。
   - Stage C 第一版非线性 soft_l1 平移平均退化为 C=0 / 局部化解（cost→0 伪解），已废弃并改用线性谱方法 + RA 一致边过滤 + 2-core；旧函数保留在脚本中明确标注 NOT CALLED 作为审计。
   - 最终产物全部来自上述修复后的**单次干净完整运行**（09:57:18–09:57:28 UTC）；此前调试运行均已覆盖，最终结果未再改动。
2. **K 循环性**：ETs 主 K 来自使用同一批 raw matches 的 COLMAP 重建 `colmap_rec_aliked/0`（baseline pinhole BA）；不是独立标定。改用完全独立的 DB prior K 或 EXP-025 radial BA K 结论不变（阶段 B 中位 3.539°/0.925°，均通过）。
3. **两场景与 GT 坐标系**：ETs 的 ET 与 another_ET、stairs 的 split_1 与 split_2 在 GT 中各自独立场景（metric 逐场景 Horn 对齐），跨场景相对旋转 GT 差无物理可比性；本实验对跨场景边只通过 RA 残差/cycle 一致性评估（22/22 ETs、45/64 stairs 被标为 >5° 残差），不把跨场景 GT 相对误差当准确率。逐场景 Kabsch 对齐是度量一致的主指标；单参考对齐结果（p90 110.8°）说明跨场景 gauge 不可辨识。
4. **可靠边过滤非完美**：固定 GT-free 阈值仍放过 5 条同场景坏边（ETs）和 22 条跨场景边（E 内点率 0.8）；ETs 靠强边权重 + soft_l1 吸收，stairs 因大量 180° 翻转同场景边与跨场景边权重接近而失败。soft_l1 非红降损失对低权 outlier 仍有有界拉动（合成测试 0.635°；ETs radial 中 another_et010 7.3° 误差与坏边 `…007↔…010` 31° 及 `…008↔…010` 跨边有关）。
5. **未做**：无 COLMAP mapping/BA、无 GPU、无 Kaggle 提交、无官方 score；阶段 C 仅简化线性平移平均（非官方 metric 完整评分流程，mAA 为 `metric.py` 底层函数 analog），未做 translation averaging 鲁棒 IRLS/BA 精化；stairs 仅主 K 一次运行（另有未入 JSON 的快速 K 诊断）。RANSAC 随机性通过固定 seed 20261222 确定化，但不同 OpenCV 版本/线程可能微差。
6. **来源痕迹**：源静态 `work/featureout` 只读打开（sqlite `mode=ro&immutable=1`、pycolmap/h5py 只读），未生成 DB sidecar；`third_party` 以 `sys.dont_write_bytecode=True` 导入避免 `__pycache__` 写入；完整性快照已证实 150 文件不变。

---

## 10. 产出文件与复现

产物（`work/experiments/`）：

- `EXP-033_rotation_averaging.py`（123,488 B；sha256 `732782ab76030337…`）：完整可复现脚本（纯 CPU 4 线程；预注册、方向单测、K 合法性、阶段 A/B/C、评估、资源采样、清理、完整性、JSON/CSV/log）。
- `EXP-033_preregistration.json`（4,120 B；sha256 `de7db9cc5612dc36…`）：运行前写入的固定配置与判据。
- `EXP-033_results.json`（370,433 B；sha256 `298826095c5539e8…`）：结构化结果（数据/方向/K/sanity/阶段 A 各 run/阶段 B 每分量 full_components 含树边、优化与逐图旋转/误差/COLMAP 对照/阶段 C/判据/资源/清理/完整性）。
- `EXP-033_analysis.log`（18,721 B；sha256 `8c39715ee647d428…`）：完整运行分析日志（UTF-8）。
- `EXP-033_pairs.csv`（293,356 B；sha256 `0f4eaff726396c77…`）：1,037 行 × 23 列（ETs 157×3 K 变体 + stairs 566）配对级表：raw、nE、inlier_ratio、cheirality、reliable、weight、相对旋转 GT 误差（含错误转置对照）、平移方向 GT 误差、RA 初/末残差、>5° 标记、逐图 RA 误差。
- `EXP-033_report.md`：本报告。
- `learning/experiments/EXPERIMENT_LOG.md`：追加 EXP-033 一行（状态“已完成，结果待讲解”）。

复现命令（项目根目录 PowerShell；纯 CPU 约 11 s）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& tools\run_env.ps1 -u work\experiments\EXP-033_rotation_averaging.py
```

---

## 11. 一句话结论

在固定 raw matches + 合法 per-image K 上，自实现的 5-point E/recoverPose + 最大生成树初始化 + soft_l1 SO(3) rotation averaging 在 ETs 上**达到预注册正判据**：阶段 A 同场景可靠边相对旋转中位 2.10°，阶段 B 19 张非离群图全局旋转误差中位 **1.481°**（p90 2.063°）、cost 1.0006→0.7788，跨场景错误边 22/22 残差 >5° 被鲁棒降权；K 敏感性（prior 3.539°、radial 0.925°）稳健；stairs 重复结构困难对照失败（同场景 all 中位 71.59°，RA 全局中位 22.17°）；阶段 C 线性平移平均仅恢复粗布局（相对 RMS 3.0%/13.1%），metric 风格 mAA=0.0，未达度量精度。
