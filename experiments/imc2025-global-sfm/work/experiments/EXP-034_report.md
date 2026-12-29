# EXP-034 报告：Global SfM 阶段 C——平移方向估计、Translation Averaging 精修与相机中心恢复

- 状态：**已完成，结果待讲解**
- 预注册：`work/experiments/EXP-034_preregistration.json`（脚本开始计算前写入；sha256 `8f823d60…a897`）
- 执行时间（UTC）：2026-12-22T10:13:58Z → 2026-12-22T10:14:04Z；最终干净完整运行总 wall **6.00 s**（纯 CPU；`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`cv2.setNumThreads(4)`；无 GPU、无 Kaggle、无 COLMAP mapping/BA、无核心代码修改）
- 核心结论：
  1. **阶段 A/B 复用与校验通过**：只读导入 EXP-033 脚本（sha256 `732782ab…e467`，未修改）重跑 ETs 主 K（`recon_pinhole`，21 合法 + 1 回退 DB prior）Stage A（157 对、0 退化、96 可靠边）与 Stage B RA；RA 全局旋转误差整体中位 **1.481°**（another_ET 1.275°、ET 1.889°），与 EXP-033 存档差值 0.0000°，21 张图的 root-gauge 旋转矩阵最大绝对差 **4.96e-10**。Stage C 旋转一致边过滤 96→57（GT 仅评估：同场景 56、跨场景 0、离群 1），2-core 后自然分成两个纯场景分量（GT 仅评估确认）：`cluster0` = another_ET 10 节点/31 边（剪掉 `out_et003`），`cluster1` = ET 9 节点/25 边；19 张图恢复相机中心，3 张离群图无中心（outliers/NaN）。
  2. **坐标约定与算法 sanity 全通过**：合成多相机 3D 点投影 + 5-point E/recoverPose 验证 `R_ab=R_b R_a^T`（最大误差 0.0000°）、`t_ab` vs `-R_b(c_b-c_a)`（0.0000°）、世界系方向 `d_ab=-R_b^T t_ab ∥ (c_b-c_a)`（0.0000°）；错误符号 `+R_b^T t_ab` 最小偏差 180.00°，错误 `-R_a^T t_ab` 最小 8.60°，错误转置 `R_ab` 最小 24.86°；位姿往返 `c=-R^T t ↔ t=-R c` 误差 8.88e-16。合成 TA 精确恢复（线性/非线性 rel median ~1e-15）；合成 1 条低权 120° 离群边时非线性把中心相对误差 median 从 **12.17%→0.21%**，离群边残差 120.29°、内点残差中位 0.031°。另发现并修复线性谱目标对边方向符号不敏感的全局符号歧义（见 §2.4），真实数据两分量均 `sign_flipped=False`；线性结果与 EXP-033 Stage C 逐图复现（中心最大差 4.92e-10、评估指标差 0.0）。
  3. **平移平均精修结论（预注册正判据达成 verdict = POSITIVE）**：线性谱初始化 + `soft_l1`（f_scale=0.05 rad）有向单位方向残差非线性精修，19 张估计图的中心误差整体显著下降：绝对误差 median **0.2779→0.1640**（降 **41.0%**）、RMS **0.4694→0.2553**（降 **45.6%**）、相对场景 RMS 误差 median **7.08%→3.75%**（降 47.0%）、相对 RMS **11.92%→6.24%**（降 47.6%）。分场景：another_ET 大幅改善（绝对 median **0.5141→0.1944**，相对 median **13.10%→4.95%**，相对 RMS **16.20%→7.02%**）；ET 略变差（绝对 median **0.1324→0.1531**，相对 median **3.00%→3.47%**（+15.6%，仍在场景 guard ≤+25% 内），相对 RMS **2.85%→5.23%**，主要因 `et_et003` 单点误差 0.538）。
  4. **本地 metric 从全零变为非零但量级很小**：ETs-only `third_party/metric.py::score`：线性 **score 0.00% / mAA 0.00% / clusterness 100%**（A=0/52，cluster 19/19）→ 非线性 **score 3.77% / mAA 1.92% / clusterness 100%**（A=1/52，cluster 19/19；`metric.score` 与显式分解交叉校验差 0.0）。唯一命中来自 ET 场景在阈值 0.04 下 Horn 最佳三点对齐后有 **4 张**相机入阈（超出 `to_dec=3` 的 1 个命中；`et007/et001/et002/et005`），another_ET 各阈值最多 3 张故 0；场景 Umeyama 全局对齐下所有相机在 0.002–0.04 阈值命中数仍全 0。与参考对比：EXP-033 Stage C 线性 mAA=0、相对 3.0%/13.1%；COLMAP pinhole 基线（EXP-001）42.42%/26.92%/100%，simple-radial（EXP-023）均值 61.94%/44.87%；本实验 **远未达 COLMAP 度量精度**。
  5. **瓶颈量化**：保留的 56 条同场景边在 RA 后的世界系方向误差中位 **2.14°**（p90 4.48°、max 6.93°；ET 2.07°、another_ET 2.15°；Stage A 相机系 t 中位 2.03°）。Oracle 用 GT 方向时线性/非线性均精确（rel median 3–4e-14）；用 GT 方向加高斯方向噪声（5 次）：sigma=1° 时相对 median ~1.5%/1.3%，**2° 时 ~7.0%/4.1%**，3° 时 ~8.2%/5.9%——真实数据误差正落在方向噪声决定的量级上。ETs 阈值 0.008–0.04 m 仅相当于场景 RMS 的 0.2%–1%，而仅方向约束的平移平均噪声底为 3–7% RMS（0.13–0.28 m），差约一个数量级；非线性精修能降低线性解被高权噪声边（如 `another_et004↔005` nvalid=1959 但方向误差 8.57°）拉偏的偏差，但无法恢复度量级尺度/深度信息。
  6. **stairs 可选困难对照（Stage A+B only）**：重跑得 175 可靠边（同 111/跨 64，GT 仅评估），50 节点混合巨分量 + 1 孤立；RA 全局旋转中位 **22.17°**（p90 167.42°），未达 `<10°` 触发条件，故不运行 TA，复现 EXP-033 stairs 失败。
  7. **资源/完整性**：总 wall 5.995 s（stairs 对照 4.408 s 占主要；ETs 部分约 1.5 s）；进程 CPU 均值 98.9%（约 1 核）、峰值 129.0%，RSS 峰值 119.47 MB（工作集 119.47 MB）；临时目录 `EXP-034_tmp` 已清理（删 2 个临时过滤 CSV 共 5,559 B）；受保护 150 文件与额外只读目标（EXP-033 4 个产物 + `work/experiments/__pycache__`，合计 157 文件）前后 size/mtime_ns/sha256 全一致；脚本运行期间 `EXPERIMENT_LOG.md` 未改动，运行后仅追加 EXP-034 一行；未提交 Kaggle。

---

## 1. 预注册假设、判据与 GT 使用边界

预注册内容在脚本计算数据前写入 `EXP-034_preregistration.json`（JSON 内容亦存入 results meta）。核心固定项：

| 项 | 固定值 / 规则 |
|---|---|
| 假设 H1 | 有向单位方向残差 + `soft_l1` 的非线性平移平均相对线性谱初始化能降低整体相机中心误差（尤其线性投影目标受高权噪声边偏差时） |
| 假设 H2 | 中心精度改善可能带来少量 ETs 阈值命中/非零 mAA；但由于保留边方向误差 ~2–3°，而阈值仅 0.008–0.04 m（~0.2–1% 场景 RMS），**不预期**仅方向 TA 达到 COLMAP 度量精度 |
| Stage A/B | 完全复用 EXP-033 主配置：ETs `recon_pinhole` K（合法性门槛 + DB prior 回退）、raw≥15、5-point E RANSAC（prob .999、threshold 4/sqrt(f1 f2)、maxIters 1000、seed 20261222）、recoverPose cheirality、可靠边 `nE≥30 & nE/raw≥0.5 & nvalid/nE≥0.8`；RA 权重 `n_valid/median`、soft_l1 f_scale=0.05 rad、max_nfev=200、root 最大加权度 `R_root=I`、最大生成树初始化 |
| Stage C 边过滤（GT-free） | 可靠边中 post-RA 旋转残差 `<5.0°`；连通分量；对 ≥3 节点分量迭代剪除度 ≤1 节点（2-core）；剩余 <3 节点或无边的分量不输出中心 |
| 线性初始化 | 同 EXP-033 Stage C：`min Σ_e w_e ||(I−d_e d_e^T)(c_b−c_a)||²`，`w_e=n_valid/median_component(n_valid)`，root=max weighted degree，`c_root=0`，取约化 L 最小特征向量，RMS 半径归一化为 1；**新增 GT-free 全局符号规范化**（见 §2.4） |
| 非线性精修 | 变量 = 除 root 外全部相机中心（3(n−1)）；root=0；残差内 C 归一化 RMS=1（尺度 gauge；残差本身尺度不变）；每边残差 `r_e = sqrt(w_e) · (unit(c_b−c_a) − d_e) ∈ R³`，若 `||c_b−c_a||≤1e-12` 则 `unit=0`（坍缩时残差范数 1，形成惩罚）；`scipy.optimize.least_squares(method='trf', loss='soft_l1', f_scale=0.05 rad, max_nfev=200, xtol=ftol=gtol=1e-10)`，初值=线性解；固定 loss/权重/尺度，无网格搜索 |
| 场景标签/提交（GT-free） | 每个最终 2-core 分量 = 一个用户场景 `cluster{component_id}`；无中心图 → `outliers` + NaN R,t；`R_i`=RA 旋转，`t_i=−R_i c_i`（验证 `c_i=−R_i^T t_i`） |
| 评估 | 逐 GT 场景 Umeyama 相似对齐到 `c_gt=−R_gt^T t_gt`；统计绝对误差与除以场景 GT RMS 的相对误差（`rel_median=median(err/RMS)`、`rel_rms=sqrt(mean((err/RMS)²))`；EXP-033 报告里的“相对 RMS 3.0%/13.1%”对应 `rel_median`）；整体合并 19 张估计非离群图；metric 用临时过滤 GT/threshold 文件调用 `third_party/metric.py::score(inl_cf=0, strict_cf=-1)`，并用 metric helpers 显式分解交叉校验；另算逐场景 Horn/mAA 风格 analog |
| 判据 | ① sanity 全通过且 RA 复现（中位差 <0.05°、旋转矩阵差 <1e-6）；② `center_overall_significant`：整体绝对 median 降幅 ≥20% 且整体绝对 RMS 降幅 ≥20%；③ `scene_guard`：任一场景相对 median 恶化不超过 25%；④ `metric_nonzero`：metric score>0 且 mAA>0 且 clusterness ≥ 线性（100%）；**positive** = ①②③ 且（② 或 ④）；否则 partial/negative |
| GT 使用 | `data/train_labels.csv` 仅用于评估、类别统计、坐标约定 sanity、oracle/噪声底诊断；**不参与**边选择、权重、初始化、优化、场景标签或 loss/阈值选择 |

---

## 2. 坐标约定、公式与 sanity 校验

### 2.1 位姿与相对平移方向

- 全局位姿（world→camera）：`X_cam_i = R_i X_world + t_i`，相机中心 `c_i = −R_i^T t_i` ↔ `t_i = −R_i c_i`（与 `third_party/metric.py::read_csv` 一致）。
- 规范无序配对 `(a,b), a<b`：`findEssentialMat(p_a,p_b)` + `recoverPose(p_a,p_b)` 返回 `(R_ab,t_ab)` 满足
  `X_cam_b = R_ab X_cam_a + t_ab`，即 `R_ab = R_b R_a^T`，`t_ab = t_b − R_ab t_a = −R_b(c_b − c_a)`。
- 因此**世界系有向单位方向** `d_ab = −R_b^T t_ab = unit(c_b − c_a)`。RA 的 root-gauge 右乘不变性 `R_i→R_i Q` 会把 `d_ab` 旋转为 `Q^T d_ab`，同一分量内一致，不影响中心恢复；评估时逐场景右乘对齐得到 `Q_scene`，再比较对齐后的世界方向误差 `angle(Q_scene^T d_est, unit(c_b^gt−c_a^gt))`（结果见 `results.diagnostics`）。

### 2.2 平移平均目标

线性（同 EXP-033）：
`min_{c, c_root=0} Σ_e w_e ||(I − d_e d_e^T)(c_b − c_a)||²`，约化 `L = Σ_e w_e B_e^T (I − d_e d_e^T) B_e`，取最小特征向量，RMS 半径=1。

非线性鲁棒精修（本实验新增）：令 `C = C_raw / RMS(C_raw)`（root=0），`u_e = (c_b−c_a)/||c_b−c_a||`（长度近零置 0），
`r_e = sqrt(w_e) · (u_e − d_e) ∈ R³`；`min Σ_e ρ_soft_l1(||r_e||?)`——注意 `scipy.least_squares` 对残差**每个标量分量**施加 soft_l1；由于 `||u_e−d_e|| = 2 sin(θ_e/2) ≈ θ_e`（rad），尺度 `f_scale=0.05 rad ≈ 2.86°` 与 RA 的 robust scale 相同。与 EXP-033 早期在 cross-product 原始向量残差上坍缩到 C=0 的原型不同：unit 残差在有向方向不一致时即使对坍缩点也给出 `||−d_e||=1` 的非零惩罚，同时尺度在残差内归一化，不会坍缩。

### 2.3 合成 3D 方向/位姿 sanity（全部通过）

构造 6 相机（旋转不同、中心围成圆、深度 z≈7.5–8.5）、400 个 3D 点，投影到 5 个相机对，用与正式流程相同的 `estimate_relative_pose` 估计 `(R_ab,t_ab)`：

| 检查 | 结果 |
|---|---|
| `R_ab` vs `R_b R_a^T` 最大误差 | 0.0000° |
| `t_ab` vs `−R_b(c_b−c_a)/norm` 最大误差 | 0.0000° |
| `d_est=−R_b^T t_ab` vs GT 中心方向 `(c_b−c_a)/norm` 最大误差 | 0.0000° |
| 错误符号 `+R_b^T t_ab` vs GT 最小误差 | 180.00° |
| 错误旋转 `−R_a^T t_ab` vs GT 最小误差 | 8.60° |
| 错误转置 `angle(R_ab R_ab_gt^T)` 最小误差 | 24.86° |
| 位姿往返 `c=−R^T t`、`t=−R c` 最大误差 | 8.88e-16 |
| 最小深度 / cheirality | 7.07 / 全部 ~400 点 |

### 2.4 线性谱目标符号歧义与修复（重要技术细节）

线性目标只惩罚 `c_b−c_a` 垂直于 `d_e` 的分量（`I−d_e d_e^T` 对 `(c_b−c_a)→−(c_b−c_a)` 不变），故**特征向量整体取负对应中心关于 root 的中心反演（反射，det=−1）**，Umeyama 真旋转无法吸收，会把真实解变成完全错误的方向。开发期 oracle 测试中第一组精确 GT 方向就出现该现象（`eigh` 符号任意，最大特征向量可能为 `−C*`，世界方向全部反 180°、中心相对误差 24%）。正式实现加入 **GT-free 全局符号规范化**：计算 `S = Σ_e w_e dot(unit(c_b−c_a), d_e)/Σ_e w_e`，若 `S<0` 则整体翻转 `C→−C`。真实 ETs 两分量符号均原本为正（`sign_flipped=False`，oriented cosine 0.99963 / 0.99944），因此线性结果与 EXP-033 完全一致；该修复让线性初始化/基线在 oracle 上精确恢复，并使非线性初值处于正确有向分支。

### 2.5 合成 TA sanity

| 检查 | 结果 |
|---|---|
| 7 节点 11 条精确方向边：线性 rel median / max | 1.89e-15 / 6.79e-15（sign_flipped=False） |
| 同上：非线性 rel median / max（nfev=1） | 1.89e-15 / 6.79e-15，边残差中位 0° |
| 加 1 条低权 120° 离群边（w=10 vs 内点 110–120）：线性 rel median | 12.17% |
| 同上：非线性 rel median / max | **0.21% / 0.99%**（nfev=34），离群边残差 **120.29°**，内点边残差中位 **0.031°** |

---

## 3. RA 复用与 Stage C 边集/分量

- 只读导入 EXP-033 脚本（`sys.dont_write_bytecode=True`，未产生/修改 `__pycache__`）。ETs 数据 sha256：keypoints `a5b3f9aca75e…`、matches `022876f4ae21…`（与 EXP-033 一致），K 主来源 21 + 回退 1（`outliers_out_et001` f_ratio 非法回退 DB prior）。
- Stage A：157 对、0 退化、96 可靠边（同场景 69 / 跨场景 22 / 离群 5，GT 类别仅评估）；可靠同场景相对旋转中位 2.098°、相机系相对平移方向中位 2.387°（GT 仅评估）。
- Stage B RA：重算耗时 0.074 s；整体中位 **1.481°**（`abs_diff=0.0000` vs EXP-033 存档 1.48099°），root-gauge 旋转矩阵与 EXP-033 最大绝对差 **4.96e-10**（21 张）；分场景 another_ET 中位 1.275°（max 7.295°，`another_et010`）、ET 中位 1.889°（max 2.402°）。RA 复用检查 `passed=True`。
- Stage C 过滤（GT-free）：可靠边 96 → RA 残差 <5° 的 **57** 边（GT 仅评估：同场景 56、跨场景 0、离群 1）。连通分量（过滤后）：`(0, 11节点)`、`(1, 9节点)`、`(2, 1节点)`、`(3, 1节点)`。2-core：comp0 剪掉 `outliers_out_et003` → **10 节点/31 边**（10 张 another_ET）；comp1 → **9 节点/25 边**（9 张 ET）；两个单节点分量无中心。最终 19/22 张图有中心；3 张离群图 `out_et001/002/003` 无中心 → 提交到 `outliers`（NaN R,t）；用户场景 `cluster0`（10 图）/`cluster1`（9 图），GT 评估组成分别纯 another_ET / 纯 ET，clusterness=100%。

---

## 4. Translation Averaging：线性初始化 vs 鲁棒非线性精修

算法细节见 §1/§2；每分量结果：

| 分量 | 节点/边 | 场景(GT eval) | root | 线性最小 3 特征值；gap | 线性符号翻转 | 线性方向残差中位/p90/max (°) | 非线性 success/status/nfev/njev | 非线性 cost（初始→最终，scipy 一致） | 非线性方向残差中位/p90/max (°) | 中心变化 RMS/max | 非线性优化耗时 |
|---|---|---|---:|---|---:|---|---:|---|---:|---|---:|
| comp0 (`cluster0`) | 10 / 31 | another_ET 10 | `another_et002` | 0.000989, 0.006555, 0.055740；gap 0.005566 | False | 1.433 / 2.930 / 3.386 | True / 2 / 24 / 15（27 参数） | 0.011547 → 0.0090186（decreased=True） | 1.083 / 2.703 / 3.676 | 0.1183 / 0.2780 | 0.011 s |
| comp1 (`cluster1`) | 9 / 25 | ET 9 | `et_et001` | 0.001592, 0.018636, 0.253851；gap 0.017044 | False | 1.641 / 3.489 / 4.612 | True / 3 / 27 / 13（24 参数） | 0.010742 → 0.0074598（decreased=True） | 1.225 / 3.520 / 5.122 | 0.0333 / 0.0944 | 0.009 s |

- 权重：`w_e = n_valid/median`（每分量），非线性目标对权重归一化；非线性收敛 success=True（status=2/3 为 ftol/xtol 收敛），scipy cost 与自算 `robust_cost_soft_l1` 完全一致；两个分量总优化耗时 ~0.020 s（含在 Stage C 总 0.024 s 内）。
- 观察：comp0（another_ET）残差中位 1.43→1.08°，中心移动 RMS 0.118（相对 RMS 半径 1），显著改变形状并带来巨大 GT 中心误差改善；comp1（ET）残差中位 1.64→1.23° 但 p90/max 略升（3.49→3.52、4.61→5.12），中心移动 RMS 0.033。说明非线性器在两组数据上找到不同的局部盆地：comp0 远离线性偏差源，comp1 更接近线性解且精修会拟合噪声。

---

## 5. 相机中心误差与 metric 评估（ETs 主）

### 5.1 中心误差（逐场景 Umeyama 相似对齐，GT 仅评估）

| 场景 / 方法 | n | 场景 GT RMS | 绝对误差 median | mean | p90 | max | RMS | 相对 median（rel median） | 相对 RMS（rel rms） | Horn mAA analog |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ET** 线性 | 9/9 | 4.4077 | 0.1324 | 0.1186 | 0.1621 | 0.1717 | 0.1256 | **3.00%** | 2.85% | 0.0 |
| **ET** 非线性 | 9/9 | 4.4077 | 0.1531 | 0.1848 | 0.3260 | 0.5382 | 0.2307 | **3.47%** | 5.23% | 4.17% (1/24) |
| **another_ET** 线性 | 10/10 | 3.9249 | 0.5141 | 0.5884 | 0.8811 | 1.0696 | 0.6359 | **13.10%** | 16.20% | 0.0 |
| **another_ET** 非线性 | 10/10 | 3.9249 | 0.1944 | 0.2412 | 0.4791 | 0.4820 | 0.2756 | **4.95%** | 7.02% | 0.0 |
| **整体 19 图** 线性 | 19 | — | 0.2779 | 0.3658 | 0.8097 | 1.0696 | 0.4694 | **7.08%** | 11.92% | — |
| **整体 19 图** 非线性 | 19 | — | **0.1640** | **0.2145** | 0.4795 | 0.5382 | **0.2553** | **3.75%** | **6.24%** | — |

- 相对变化（非线性 vs 线性）：整体绝对 median **−41.0%**、绝对 RMS **−45.6%**、相对 median −47.0%、相对 RMS −47.6%；another_ET 绝对 median −62.2%、相对 median −62.2%（13.10→4.95%）、相对 RMS −56.7%；ET 绝对 median +15.6%、相对 median +15.6%、相对 RMS +83.7%（仍满足场景 guard：相对 median 比率 1.156 ≤1.25）。
- 逐图绝对中心误差（米；线性→非线性）：another_ET — 001: 0.5394→0.1278, 002: 0.2919→0.1241, 003: 0.6411→0.2267, 004: 0.4687→0.2048, 005: 0.4887→0.1005, 006: 0.4490→0.1840, 007: 1.0696→0.4820, 008: 0.7971→0.1640, 009: 0.2779→0.4788, 010: 0.8602→0.3192；ET — 000: 0.1717→0.2730, 001: 0.0906→0.1605, 002: 0.0446→0.1531, 003: 0.1465→0.5382, 004: 0.1597→0.1653, 005: 0.1083→0.0730, 006: 0.1474→0.1377, 007: 0.0661→0.0599, 008: 0.1324→0.1028。可见 ET 的 `et003`（0.538）与 `et000`（0.273）是 ET 退化的主要来源，且 `et002/001` 也变差；非线性并非单调改善每个相机。
- EXP-033 Stage C 复现：本实验线性结果与 EXP-033 存档逐图中心最大差（允许整体符号）**4.92e-10**；逐场景绝对/相对 median 完全一致（ET 0.132386/0.030035；another_ET 0.514086/0.130979，差值 0.0）。因此对比基线就是 EXP-033 的线性谱粗布局。

### 5.2 本地 metric（ETs-only，临时过滤 GT/threshold + `third_party/metric.py`）

提交：`EXP-034_submission.csv`（非线性，19 行位姿 + 3 行 outliers NaN；`max|c−(−R^T t)|=8.88e-16`）与 `EXP-034_submission_linear.csv`（线性）；GT-free 场景标签 `cluster0/cluster1/outliers`。临时 GT/threshold 文件位于 `EXP-034_tmp`（运行后清理，未写 data 目录）。

| 方法 | score | mAA | clusterness | 细节 |
|---|---:|---:|---:|---|
| EXP-033 Stage C 线性（参考） | 0.0%（analog） | 0.0% | — | 阈值命中全 0 |
| EXP-034 线性（复现） | **0.00%** | **0.00%** | **100.00%** | A=0/52；cluster 19/19；ET Horn hits `[0,1,1,1,3,3]`，another_ET `[0,0,1,1,3,3]`（均未超过 to_dec=3） |
| **EXP-034 非线性（主结果）** | **3.77%** | **1.92%** | **100.00%** | A=**1/52**（mAA=1/52=1.923%）；cluster 19/19；harmonic score=2·1.923·100/(101.923)=3.774% |
| COLMAP pinhole 基线（EXP-001，参考） | 42.42% | 26.92% | 100% | 未重跑 |
| COLMAP simple-radial（EXP-023 均值，参考） | 61.94% | 44.87% | 100% | 未重跑 |

- `metric.score` 返回的 ETs-only score 与显式用 `register_by_Horn/get_clusterness_score/get_mAA_score` 逻辑分解结果交叉校验一致（差值 0.0）。
- 非线性逐场景 Horn/mAA 详情：GT[ET] ↔ `cluster1`（n_common=9, user_scene_sum=9）：阈值 0.002–0.04 命中数 `[1,1,3,3,3,4]`，仅 **0.04 m** 阈值有 4 张（超出 3 得 1 个命中），mAA=1/(4·(9−3))=4.17%；GT[another_ET] ↔ `cluster0`（n=10/10）：命中 `[2,3,3,3,3,3]`，各阈值均 ≤3，mAA=0。完整 metric mAA=(1+0)/(4·(9−3)+4·(10−3))=1/52=1.923%。Umeyama 全局对齐下所有 19 张图在全部阈值命中数均为 0，说明非零 mAA 完全来自 metric 的逐阈值最佳三点 Horn 子集对齐（ET 中 0.04 m 内 4 张：`et007/et001/et002/et005`），属真实但非常边缘的命中，不能解读为稳定度量定位。
- 与 EXP-033 对比：线性基线精确复现（mAA 0）；非线性把 ET 场景从“全 0 命中”提升到 0.04 m 下 4 张命中（score 0→3.77、mAA 0→1.92），但相对 COLMAP 基线仍差约 11× score、14× mAA（vs simple-radial 差约 16×/23×）。

---

## 6. 瓶颈量化、oracle 与失败原因分析

- 保留的 57 条边中，56 条同场景边的世界系方向误差（`Q_scene^T(−R_b^T t_ab)` vs GT `unit(c_b−c_a)`，含 Stage A 相对平移噪声 + RA 1.48° 旋转误差）：
  - 整体 median **2.14°**、p90 **4.48°**、max **6.93°**；ET n=25：2.07°/4.25°/6.43°；another_ET n=31：2.15°/4.70°/6.93°。
  - Stage A 相机系相对平移方向（保留同场景边）中位 2.03°（GT eval）；RA 隐含相对旋转误差 ~1.1–1.9° 叠加到世界方向。个别边方向误差很大（如 `another_et004↔005` 8.57° 且 nvalid=1959 高权；`another_et008↔010` 10.26°；这些是线性谱解的偏差来源，被 nonlinear soft_l1 降权后 comp0 大幅改善）。
- Oracle 诊断（GT 方向，仅评估）：纯 GT 方向下线性/非线性均恢复到机器精度（rel median 2.95e-14 / 3.81e-14）→ 求解器、线性符号规范化、非线性收敛均正确；问题不在优化器。
- 方向噪声模拟（同图同权，GT 方向加 N(0,σ) 切向扰动，5 次）：comp0（another_ET）σ=1°→rel median 1.53%，**2°→7.03%**，3°→8.21%；comp1（ET）σ=1°→1.26%，**2°→4.14%**，3°→5.92%。真实数据非线性结果（another_ET 4.95%，ET 3.47%）与 σ≈1.5–2° 的噪声底一致，说明中心误差的 3–7% 主要受**相对平移方向噪声**限制（RA 误差 + E 分解/两视图方向误差），不是求解器 bug。ET 线性 3.00% 优于 2° 噪声均值（随机幸运/平滑），非线性 3.47% 略变差但同量级；another_ET 线性 13.1% 显著差于噪声底（高权粗差边偏差），非线性修正到噪声底附近。
- 度量阈值差距：ETs 场景 RMS ~4 m，阈值 0.002–0.04 m 相当于 0.05%–1% 场景 RMS；方向噪声 ~2° 导致中心相对误差 3–7%（0.13–0.28 m），高 1 个数量级。逐边方向只有角度约束（无尺度/深度观测），单靠 pairwise E 方向 + 全局旋转无法达到 BA 级三角化精度；即使理想鲁棒 2° 方向噪声，也几乎不可能稳定让 4 张以上相机落在 0.04 m 内（线性/非线性在 Umeyama 全场景对齐下命中均为 0，非线性仅靠 Horn 三点子集命中 1 次）。
- 其他局限：ET 场景非线性变差（`et003` 0.538 m），显示目标非凸且对小图/弱约束节点存在局部盆地与过拟合方向噪声；没有联合优化全局旋转与中心（RA 误差直接进入方向残差）；没有 3D 点三角化/BA、无共享内参/径向畸变联合精修；2-core + RA<5° 过滤在 ETs 上自然分成两纯场景（GT eval 确认），但该分离依赖 RA 质量，stairs 上 RA 失败时无法工作。

---

## 7. 可选 stairs 困难对照

| 项 | 结果 |
|---|---|
| 重跑配置 | `stairs` DB prior pinhole K（51 图 1280×1024 f=1536）、相同 Stage A 阈值/seed |
| 可靠边 | 175（同场景 111 / 跨场景 64，GT 仅评估） |
| 分量 | 50 节点/175 边混合巨分量（split_1 27 + split_2 23）+ 1 孤立 split_1 |
| RA 全局旋转误差（逐场景对齐） | 中位 **22.17°**、mean 61.15°、p90 167.42°、max 176.82°（p90/max 来自 EXP-033 一致复现；本脚本 log 打印 med/p90） |
| Stage C 触发 | 中位 22.17° ≥10° → **未触发**；TA 跳过（`stage_c_run=False`），复现 EXP-033 “ stairs RA 失败”结论 |

---

## 8. 预注册判据核对

| 判据 | 预注册定义 | 实测 | 判定 |
|---|---|---|---|
| sanity | 方向约定 + 位姿往返 + TA 精确 + 离群边鲁棒全部通过 | 全部 passed=True（方向误差 0.0000°，错误约定 ≥8.6°/180°，TA 精确 ~1e-15，离群 12.17%→0.21%） | ✅ |
| RA 复用 | 中位差 <0.05° 且 root-gauge 旋转最大差 <1e-6 | 中位 1.481° vs 1.481°，差 0.0000°；max dR 4.96e-10 | ✅ |
| 中心改善（整体显著） | 整体 19 图绝对 median 降幅 ≥20% 且 RMS 降幅 ≥20% | median 0.2779→0.1640（−41.0%）；RMS 0.4694→0.2553（−45.6%） | ✅ |
| 场景 guard | 任一场景相对 median 恶化 ≤25% | another_ET ratio 0.378；ET ratio 1.156（+15.6% ≤25%） | ✅ |
| metric 非零 | score>0 ∧ mAA>0 ∧ clusterness ≥线性（100%） | score 3.77%、mAA 1.92%、clusterness 100%（线性 0/0/100） | ✅ |
| **总体 verdict** | ①∧③∧（②∨④） | 全部：`verdict = positive`；非线性相对线性同时改善整体中心误差与非零 metric | **POSITIVE**（有限/伴随 ET 变差与远低 COLMAP 的说明） |
| stairs 对照 | 观察项，不作正判据 | RA 中位 22.17°、触发未达，TA 跳过 | 失败复现（符合预期） |

---

## 9. 资源、清理与完整性

| 项目 | 数值 |
|---|---|
| 环境 | Python 3.10.20、Windows-10-10.0.19045-SP0、numpy 2.2.6、cv2 4.13.0、scipy 1.15.3、h5py 3.12.1、psutil 7.2.2；`OMP/MKL/OPENBLAS/NUMEXPR=4`、`cv2.setNumThreads(4)`；CPU only |
| 总 wall | **5.995 s**（UTC 10:13:58→10:14:04） |
| 阶段耗时 | sanity 0.0225 s；load ETs 0.0272 s；Stage A 0.564 s；Stage B RA 0.074 s；Stage C（线性+非线性+评估预处理）0.0236 s；evaluation（Umeyama/Horn/metric）0.114 s；diagnostics（方向/oracle/噪声模拟）0.389 s；stairs 对照（Stage A+B）4.408 s；cleanup 0.0005 s |
| CPU / 内存（psutil 0.1s 采样，53 samples） | 进程 CPU 平均 98.9%（≈1 核），峰值 129.0%；系统 CPU 平均 8.36%、峰值 16.4%；CPU user 5.578 s + sys 0.500 s；RSS 峰值 **119.47 MB**（均值 110.87 MB），峰值工作集 119.47 MB；无 GPU |
| 清理 | `EXP-034_tmp` 已删除不存在；清理 `gt_ETs.csv`、`th_ETs.csv` 2 文件共 5,559 B；开发期临时探索脚本/临时目录已删除；保留的 submission CSV 各 3,794 B（小文件，作为提交证据） |
| 完整性 | 运行前后对 150 个受保护文件（`work/featureout` 全部、`data` 全部、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION}.md`）做文件集/size/mtime_ns/sha256 快照：**all_unchanged=True**（added=[]、removed=[]、changed=[]）；额外只读目标（EXP-033 4 产物 + `work/experiments/__pycache__`）共 7 文件亦全部不变（总 157 文件 all_unchanged=True）；`EXPERIMENT_LOG.md` 脚本运行期间未改动（`experiment_log_untouched_by_script=True`），脚本结束后仅追加 EXP-034 一行 |
| 源数据哈希 | ETs keypoints `a5b3f9aca75e…`、matches `022876f4ae21…`（与 EXP-033/032 一致） |

---

## 10. 异常、透明开发记录与局限

1. **开发期运行与修复（最终结果来自 10:13:58–10:14:04 UTC 单次干净完整运行）**：
   - 开发探索（独立 scratch 脚本，最终已删除，不进入判定）：确认坐标符号 `d=−R_b^T t_ab`、RA 复用、线性谱复现；发现线性谱目标全局符号歧义并在最终实现加入 GT-free oriented-sign 规范化（oracle 由 24% 恢复为 ~1e-14）；比较了标量角度残差（`atan2` 非光滑、在 comp0 停滞于线性解附近）与有向单位方向弦残差（最终采用），以及若干鲁棒尺度/权重变体仅用于确认稳定性；未用 GT 调整正式 loss/权重/阈值。
   - 正式脚本首次试跑在合成 TA sanity 暴露 `specs` 缺少 `"weight"` 键（`KeyError`）→ 改为用 `w_raw` 计算加权度；第二次试跑暴露非线性残差数组键名拼写（`edge_dir_residual_deg_after_deg` vs `edge_dir_residual_after_deg`）→ 修正。第三次完整运行发现 `colmap_reference` 字典重复键覆盖了 pinhole mAA（26.92 被 44.87 覆盖）→ 改名 `EXP001_ETs_pinhole_mAA_percent` / `EXP023_simple_radial_mAA_percent` 后重跑最终干净版本；所有最终数字与判定未变。
   - 线性对比基线在最终脚本中显式重算并加有向符号修复；真实数据两分量未触发翻转，故与 EXP-033 数值逐位一致（差 ≤4.92e-10）。
2. **判据解释与局限**：预注册 positive 允许“中心误差显著改善 **或** metric 非零（clusterness 不差）”，本实验两者同时成立；但必须强调：（a）整体改善由 another_ET 主导，ET 场景非线性略变差（rel median +15.6%、rel RMS +83.7%，`et003` 0.538 m），非线性并非每场景单调改进；（b）metric 非零只有 1 个命中（ET 阈值 0.04 下 4 张），mAA 1.92% / score 3.77% 远低于 COLMAP 42.42%/26.92%，且全部来自 Horn 最佳三点子集，Umeyama 全场景命中仍为 0；（c）输入仍为同一批 h5 matches，ETs 主 K 来自同一批 matches 的 COLMAP 重建（循环性，与 EXP-033 相同）。
3. **未做/下一步建议**：未做 Joint Rotation-Translation Refinement/BA、未用 3D 三角化恢复尺度、未改核心代码/未提交 Kaggle。若要把方向 TA 推进到 metric 级：① 用全局旋转+平移方向联合优化全局旋转（降低 ~1.5° RA 误差对方向的影响）；② 由多视图三角化/3D 点轨迹提供尺度与深度约束，做全局 BA（或使用 COLMAP/GloMAP 类点级优化）；③ 利用更好 K/共享内参（ETs 径向模型）与更强的 outlier/跨场景过滤；④ 对 ET 场景采用更稳健的局部盆地选择/多初值策略或按分量诊断条件数。当前结论：仅 stages A+B+方向 TA（即使鲁棒非线性精修）可在 ETs 上从粗布局明显改善到相对 3–5% median，并挤出 1 个阈值命中，但离度量级定位仍差约一个数量级，瓶颈是 ~2° 的两视图方向噪声/缺少尺度与 BA。

---

## 11. 产出文件与复现

产物（`work/experiments/`）：

- `EXP-034_global_translation_averaging.py`（89,166 B；sha256 `e735629c42b4fdcdf1716349a7d004f6f2456734b9edfecb3d3b644fc7ec368f`）：完整可复现脚本（纯 CPU 4 线程；预注册、坐标/TA sanity、EXP-033 只读导入、Stage A/B 复跑、线性+非线性 TA、评估/metric、oracle/噪声诊断、stairs 对照、资源/清理/完整性）。
- `EXP-034_preregistration.json`（6,662 B；sha256 `8f823d60c997d400285010f6275c74b5ec6a5111258b1681bab161c83cafa897`）：运行前落盘的固定配置/假设/判据。
- `EXP-034_results.json`（140,195 B；sha256 `3bb1d454be0f1792261ac195f315bd466a3960b907f09c32d8b25806cce44333`）：结构化结果（meta/RA 复用/Stage C 每分量每边/线性/非线性/中心误差/metric 分解/诊断/stairs/判据/资源/清理/完整性）。
- `EXP-034_analysis.log`（10,523 B；sha256 `a37c564fbbe2b65357b6fd28a21d3b8707c34efcd777e73baf45c47abb4c9620`）：完整分析日志。
- `EXP-034_pairs.csv`（33,318 B；sha256 `3d4a2b682a3b4c446952b4aa7b0bc68dc767bcf75a7c4630140d3ade137a0f52`）：157 对 ETs 主 K 配对表（Stage A 指标、RA 末残差、是否 kept/in_2core/分量、RA 对齐后世界方向 GT 误差（eval）、线性/非线性方向残差）。
- `EXP-034_submission.csv`（3,794 B；sha256 `1b2b70630d53e190fbe2c36042f00c1b94ce0d1bd4ec18ef45c8fcab779d0135`）：非线性最终提交（19 位姿 + 3 outliers NaN，GT-free cluster0/cluster1 标签）。
- `EXP-034_submission_linear.csv`（3,794 B；sha256 `b8099cb0be85cf10e22eead09a21629883550eacfe40c76bcc5ac07431f8d4e0`）：线性初始化对照提交。
- `EXP-034_report.md`：本报告。
- `learning/experiments/EXPERIMENT_LOG.md`：脚本结束后追加 EXP-034 一行（状态“已完成，结果待讲解”）。

复现命令（项目根目录 PowerShell；纯 CPU 约 6 s）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& tools\run_env.ps1 -u work\experiments\EXP-034_global_translation_averaging.py
```

---

## 12. 一句话结论

在 EXP-033 ETs Stage A/B 复用（RA 中位 1.481°、逐图复现）基础上，线性谱平移平均 + 有向单位方向残差 `soft_l1` 鲁棒非线性精修把 19 张估计图的中心误差整体 median 0.2779→0.1640 m（−41.0%，RMS −45.6%），another_ET 从 13.1%→4.95% 相对 median 明显去偏；本地 ETs metric 由线性 0.00%/0.00%/100% 提升为非零 **3.77%/1.92%/100%**（仅 ET 阈值 0.04 下 4 张 Horn 命中，1/52），达成预注册 positive，但 ET 场景略变差（3.00%→3.47%）、相对 COLMAP pinhole 42.42%/26.92% 仍差一个数量级；oracle/噪声模拟证明 ~2° 两视图方向噪声决定 3–7% 中心误差底，缺少尺度/3D 点/BA 是度量级定位的根本瓶颈。
