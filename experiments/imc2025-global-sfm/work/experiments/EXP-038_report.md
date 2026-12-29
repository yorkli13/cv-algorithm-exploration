# EXP-038 报告：EXP-037 主方案 `staged_fk_scaled_centered` 的重复性、采样稳定性、初始化与数据量敏感性（ETs）

- 状态：**已完成，结果待讲解**
- 预注册：`work/experiments/EXP-038_preregistration.json`（真实数据计算前落盘；sha256 `3812101a051c27b4ceb7b2e0a893e0c9d479865f5388ae314cdb3210087f904f`）
- 最终干净运行（UTC）：2026-12-22T12:36:08Z → 2026-12-22T12:38:44Z；总脚本 wall **155.80 s**（约 2.6 min，在 4–6 min 目标内；纯 CPU、`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`、`cv2.setNumThreads(4)`；无 GPU；无 Kaggle 提交；未改核心代码/源数据/受保护文件）
- 脚本：`work/experiments/EXP-038_ba_repeatability.py`（sha256 `ccb0d2523e0f826c…`，运行前后一致）
- 复用：只读复用 ETs `featureout/ETs/{keypoints.h5,matches.h5}`、`recon_pinhole` K、EXP-033 RA / EXP-034 TA / EXP-035 轨迹+三角化+pinhole BA、EXP-034/metric 评估流程，以及 EXP-037 脚本（importlib 只读导入 `StagedRadialBAModel`、`build_model`、`run_variant`、`PRIMARY`/冷启动变体配置与 `r0²` 计算代码路径）；EXP-037 产物文件未被写入（纳入只读完整性快照，207 文件前后一致）

---

## 0. 核心结论

1. **基线复现完全通过（逐位一致）**：确定性 EXP-035 top-2000 轨迹 + pinhole fixedR/jointR + EXP-037 主方案 `staged_fk_scaled_centered`（per-image f+k sqc，soft_l1 f_scale=4px，staged S1 60/S2 150/S3 800，pinhole jointR 热启动）复现 EXP-037 存档：RA/TA/tracks 池与选择统计、pinhole BA（nfev/status/cost）、主方案两分量 BA（nfev 4/5/**94** 与 4/21/**474**，status=2，cost **8563.931007 / 10864.001410**，k/f/重投影/深度差异均 **0.0**）、中心误差与 metric（**51.4286% / 34.6154% / 100%**，A=18/52）全部误差 0.0；主方案与 pinhole jointR 提交 CSV 的 sha256 与 EXP-037 存档**完全相同**（`f2a96b7daa869975…`）。
2. **随机采样重复性——精度稳定，但预注册“严格收敛”判据未达（verdict = negative）**：4 个独立 seed（101/202/303/404）从同一有效多视图轨迹池（length≥3）中均匀随机无放回抽 2000 条/分量并重跑完整流程（RA/TA/轨迹/三角化/pinhole BA/径向 BA/metric）：
   - **中心/指标精度**：所有 4 个 seed 均 clusterness **100%**、metric 均高于 COLMAP pinhole 参考（score 47.06–59.46% vs 42.42；mAA 30.77–42.31% vs 26.92）；均值±样本 std：score **52.87 ± 5.15%**（中位 52.47%，极差 12.40pp）、mAA **36.06 ± 4.81%**（中位 35.58%，极差 11.54pp）；整体中心误差 rel median **0.597 ± 0.079%**、rel RMS **0.829 ± 0.069%**（均值 <1.2%，范围 0.760–0.924%，无精度崩坏）；整体 abs median **0.02486 ± 0.00269 m**、abs RMS **0.03408 ± 0.00321 m**。相对各自同子集 pinhole jointR 热启动，径向 BA 在每个 seed 上都提升 metric（+15.0 至 +17.0 pp score）并改善中心误差。
   - **严格收敛**：4 个 seed 中 **3 个**（101/303/404）两分量均 `success=True, status=2` 且非上限；**seed_202 comp1 在 800/800 次触上限（status=0, success=False）**，但 cost 仍在下降（7216.7→6673.6）、obs/track RMS 均下降、metric 仍达 53.52%/36.54%、rel RMS 0.812%。另外 **seed_101 comp0** 虽然 `status=2, success=True, nfev=189/800` 且 cost 下降 18.24，但 track RMS 从 1.56833→1.56868 px（+0.00035 px），触发 EXP-037 继承的 `ok_ba_converged` 健康条件（要求 obs 与 track RMS 均下降）→ 记为 `False`。
   - **预注册判据**：R1（4/4 seeds 两分量 `ok_ba_converged`）= **False**；R2（metric）= **True**（全部 seed 高于阈值且 mean−std 47.71/31.25 也高于阈值）；R3（rel RMS 均值 <1.2% 且无 seed 崩坏）= **False**（均值 0.829% 达标，但“无崩坏”定义包含 `both_converged`，seed_101 comp0 健康门槛与 seed_202 comp1 触上限使其为 False）。因此 `repeatability_positive=False, verdict=negative`。**未修改判据**。需要区分两层：**精度/指标/中心重复性达标且无精度崩坏**，但**严格收敛重复性不是 4/4**（7/8 个分量运行真正 ftol status=2，1/8 触上限；另 1 个 ftol 收敛分量因 track RMS 微小上升被健康门槛判 False）。
3. **初始化敏感性（seed 101）**：热启动 primary（59.46%/42.31%，rel RMS 0.760%）对比两种 pinhole fixedR 冷启动——(a) EXP-037 已定义冷变体 `staged_fk_scaled_uncentered_cold_fixedR`（sq）：comp0 status=2/201 次收敛，**comp1 800/800 触上限 status=0**，metric **55.56%/38.46%/100%**，rel RMS **0.742%**（中心略优于热启动，score −3.90 pp）；(b) 匹配 primary sqc 冷启动（r0² 在自身 fixedR 初态计算）：两分量均收敛（241/643 次，status=2），metric **57.53%/40.38%/100%**，rel RMS **0.741%**（中心略优，score −1.93 pp）。两种冷启动都远离失败模式且高于 COLMAP pinhole，说明结果不依赖 jointR 热启动才能得到好解；但收敛速度/是否触上限对初值与采样敏感，预注册 `init_sensitivity_pass=False`（partial=True，仅 matched sqc 同时满足“收敛 + 阈值”）。
4. **数据量敏感性（seed 101 全量有效多视图轨迹 3733/3696）**：轨迹数 1.87×、观测数约为 seed_101 2000 轨迹运行的 1.85×/1.86×（15481/13779），两分量均 status=2 收敛（106/754 次，**comp1 754/800 逼近上限**），metric **49.28%/32.69%/100%**，rel RMS **0.819%**。按预注册宽松门槛 `data_volume_ok=True`（收敛、clusterness 100%、高于 COLMAP pinhole、rel RMS≤1.2%），但**相对 seed_101 的 2000 轨迹运行明显下降**（score −10.18 pp、mAA −9.62 pp、rel RMS +0.058 pp、rel median +0.139 pp、abs median +0.00379 m、耗时 +15.56 s），相对确定性 top-2000 基线 metric 也低 2.15 pp（中心 rel RMS 0.819% 优于基线 0.942%），相对 4 seed 均值 metric 低（49.28 vs 52.87）而 rel RMS 略优（0.819 vs 0.829）。**没有证据表明仅把轨迹加到全量能进一步提分或显著改善中心**；更接近“饱和/回到基线水平”，同时 comp1 优化接近迭代上限。
5. **资源/完整性**：总 wall 155.80 s；单 run 14.84–31.80 s；进程 CPU 均值 99.91%、峰值 129.0%（约 1 核）；RSS 均值 149.65 MB、峰值 185.64 MB（峰值工作集 187.11 MB）；清理 `EXP-038_tmp` 18 文件 66,272 B 并删除目录；受保护目标 150 文件 + 额外只读（EXP-033..037 全部产物/脚本与 `__pycache__`）共 207 文件前后 size/mtime_ns/sha256 全一致；脚本运行期间 `EXPERIMENT_LOG.md` 未改动，运行后仅追加 EXP-038 一行。

---

## 1. 预注册假设、预测、设计与 GT 边界

预注册在真实数据计算前写入 `EXP-038_preregistration.json` 并完整存入 `EXP-038_results.json.meta.pre_registration`。核心固定项：

| 项 | 预注册内容 |
|---|---|
| **H1 基线复现** | 确定性 top-2000 + 主方案 sqc 应精确复现 EXP-037 存档（nfev 94/474、status=2、cost 8563.931/10864.001、metric 51.43%/34.62%/100%、中心 0.6503%/0.9416%） |
| **H2 采样稳定性** | 确定性 top-2000 是按长度/视差质量偏置的选择；从同一 len≥3 有效多视图池均匀随机抽 2000 条/分量，4 个独立 seed 应仍使两分量收敛、metric 高于 COLMAP pinhole（42.42%/26.92%）、clusterness 100%、rel RMS 均值 <1.2%；若某 seed 失败或下降则如实报告 |
| **H3 初始化敏感性** | seed 101 上比较热启动 jointR primary 与两种 fixedR 冷启动（EXP-037 已定义 sq 冷变体；匹配 primary sqc 冷启动）。预测：sq 冷启动能收敛并过阈值（EXP-037 top-2000 上 165/436 次、49.28/32.69）；matched sqc 冷启动可能收敛或更慢/触顶，如实报告 |
| **H4 数据量敏感性** | seed 101 上扩展到全量有效 len≥3 多视图轨迹（3733/3696，<4000 上限故取全量可用），预期保持收敛与高于 COLMAP pinhole，精度改善或饱和；耗时控制在预算内 |
| **固定流程** | 每次 run 完整重跑 RA（EXP-033 Stage A+B）/TA（EXP-034 Stage C，<5° 边过滤+2-core+线性/非线性）/轨迹与 DLT 三角化（EXP-035：冲突感知并查集，深度>0、track RMS<20px、视差≥2°）/pinhole fixedR+jointR BA（max_nfev=50）/径向 BA/metric；每 run 验证 RA/TA/轨迹池与 EXP-033/034/035 存档一致（任一不符即中止） |
| **采样规则** | 采样帧 = 各分量有效多视图轨迹（length≥3，规范 track_id 顺序；comp0 池 3733、comp1 池 3696）。基线：EXP-035 确定性排序取前 2000；随机 seed：`rng = np.random.default_rng([seed, cid])`，`choice(len(pool), 2000, replace=False)`，索引排序后按 track_id 顺序构造；全量：全部 len≥3 有效轨迹（无随机） |
| **主方案配置** | `staged_fk_scaled_centered`：per-image f+k，`s'=f/f0+q·r0²`、`q=sk`、r² 按分量均值中心化（sqc），`k_mode/f_mode=per_image`，无正则，`loss=soft_l1 f_scale=4px`，`trf x_scale='jac'`，xtol=ftol=gtol=1e-7，解析稀疏 CSR 雅可比（每 run 首阶段 FD 检查），S1 60 / S2 150 / S3 800，pinhole jointR 热启动，边界 `s'∈[0.55,1.45], q∈[−0.4,0.4]` |
| **r0² 实现注记** | sqc 预条件标量 r0² 沿用 EXP-037 `compute_r0_sq` 原代码路径（暖启动取其 pinhole jointR 态；matched 冷启动取自身 fixedR 初态）。**观察**：EXP-037 该函数实际计算 `mean(yn² + r2²)`（comp0 0.110820、comp1 0.071832），并非字面 `mean(r2)`（真实 0.111636/0.091736）。该标量只改变参数化/预条件坐标，不改变模型和最优解；为逐位复现未修改原实现，同时记录真实 mean(r2) |
| **评估** | 中心误差：逐 GT 场景 Umeyama 相似对齐（19 图整体 abs/rel median、RMS；逐场景 abs/rel median、RMS、Horn mAA/hits）；metric：`third_party/metric.py::score`（harmonic, inl_cf=0, strict_cf=-1, skip_top=2, to_dec=3），临时过滤 ETs GT/threshold 于 `EXP-038_tmp`（已清理），GT-free 簇标签 cluster0/cluster1/outliers；交叉校验 breakdown |
| **GT 边界** | `data/train_labels.csv`、`data/train_thresholds.csv` 仅用于评估、metric 与 eval-only 诊断（中心误差、旋转误差、pinhole/径向对比）；不参与 RA/TA、轨迹/三角化、采样、pinhole/径向 BA 变量、残差、loss、bounds、初值、停止或提交生成 |
| **预注册判据** | ① `baseline_reproduction`；② `R1_all_seed_converged`：4 个 seed 两分量 `ok_ba_converged=True`（最终阶段 success=True、status∈{1,2,3,4}、nfev<800、有限、cost 下降、obs RMS 与 track RMS 均下降、深度全正、gauge/root/root-rotation ok、边界 ok）；③ `R2_metric`：所有 seed clusterness=100% 且（所有 seed score>42.42 且 mAA>26.92，或 mean−1×std > 42.42 且 > 26.92）；④ `R3_center`：rel RMS 跨 seed 均值 <1.2% 且无 seed 崩坏（每 seed n_estimated=19、收敛、score>42.42、mAA>26.92、rel RMS<1.5%）；`repeatability_positive = 基线复现 ∧ R1 ∧ R2 ∧ R3`；初始化/数据量按预注册门槛单独报告；**判据不因结果调整** |

---

## 2. 基线复现（确定性 top-2000）

| 校验项 | 本次复现 | EXP-037 / EXP-035 存档 | 误差 | 判定 |
|---|---|---|---|---|
| RA/TA/轨迹池复现 | RA 中位 1.48100°，TA/场景映射一致，池 6227/6390（len≥3 3733/3696） | EXP-033/034/035 | 与存档差异 ≤4.96e-10（存档 9 位舍入量级）/计数完全一致 | ✅ |
| 基线轨迹选择 | comp0 2000/10097 obs（len hist {4:805,5:644,6:304,7:160,8:70,9:17}）；comp1 2000/8691 obs（{3:145,4:1412,5:204,6:124,7:77,8:37,9:1}） | 完全一致 | 0 | ✅ |
| pinhole fixedR/jointR BA | comp0 nfev 27/17，cost 23304.222/8617.349；comp1 nfev 33/23，cost 27905.681/11506.093；全部 status=2 | 完全一致 | cost/中心/旋转差 0.0 | ✅ |
| pinhole jointR 评估 | metric 34.9206%/21.1538%/100%；absMed 0.030639、absRMS 0.049113、relMed 0.7806%、relRMS 1.1604%；提交 sha 同 `fd63d2c0…` | 完全一致 | 0.0 | ✅ |
| 主方案 BA comp0 | r0²=0.110820（真 mean r2=0.111636）；S1/S2/S3 nfev **4/5/94**，status=2，cost **8617.349→8563.931**；obs med 0.6122→0.6119 px、obs RMS 1.7718→1.7675、track RMS 1.7771→1.7732；k∈[−0.02138,+0.01747]、f/f0∈[0.99527,1.00372] | 完全一致 | 全部 0.0 | ✅ |
| 主方案 BA comp1 | r0²=0.071832（真 mean r2=0.091736）；S1/S2/S3 nfev **4/21/474**，status=2，cost **11506.093→10864.001**；obs med 0.5322→0.4318 px、obs RMS 2.5183→2.4734、track RMS 2.4214→2.3778；k∈[−0.12497,−0.09830]、f/f0∈[0.96789,0.98268] | 完全一致 | 全部 0.0 | ✅ |
| 主方案中心/metric | absMed 0.026474、absRMS 0.039124、relMed 0.6503%、relRMS 0.9416%；metric **51.4286%/34.6154%/100%**，A=18/52；提交 sha `f2a96b7daa869975…` | 完全一致 | 0.0 | ✅ |

基线复现 8 项检查全通过，主方案与 pinhole jointR 提交 CSV sha256 均与 EXP-037 存档完全相同。本次复现同时明确记录了上面“r0² 实现注记”（不影响最优解，只影响预条件数值）。

---

## 3. 采样/随机性重复性（4 个独立 seed）

### 3.1 各 seed 采样与基线差异

随机采样帧为有效多视图（len≥3）轨迹池。由于确定性 top-2000 偏向更长/高视差轨迹，随机均匀抽样的平均 track 长度/观测数低于基线（但同一筛选/三角化规则）：

| Run | 采样 | comp0 轨迹/obs（平均长度；track_id sha16） | comp1 轨迹/obs（平均长度；track_id sha16） |
|---|---|---|---|
| baseline_repro | deterministic top-2000 | 2000 / 10097（5.05；a253dd3956516433） | 2000 / 8691（4.35；33355dfcdf72a312） |
| seed_101 | random 2000 | 2000 / 8376（4.19；71cb1d3d3e3c30a6） | 2000 / 7410（3.71；f7a4b8d89fd7d4c0） |
| seed_202 | random 2000 | 2000 / 8338（4.17；44f5c8a6d3e3e62b） | 2000 / 7471（3.74；a7f80060c0f2f748） |
| seed_303 | random 2000 | 2000 / 8392（4.20；a6f5ca9b812b1ec2） | 2000 / 7474（3.74；28037e62cf8cc7d9） |
| seed_404 | random 2000 | 2000 / 8311（4.16；97118744955ef8ea） | 2000 / 7444（3.72；f286b89dc59e8a0b） |

### 3.2 各 seed 收敛、重投影、参数范围与耗时

| Run | comp0 status/nfev(cap) / 收敛 | comp1 status/nfev(cap) / 收敛 | comp0 cost 初→末 | comp1 cost 初→末 | comp0 obs med/RMS 末 (px) | comp1 obs med/RMS 末 (px) | comp0 track RMS 初→末 | comp1 track RMS 初→末 | comp0 k 范围 / f/f0 | comp1 k 范围 / f/f0 | 径向 BA 耗时 / run 总耗时 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_repro | 2 / 94(800) ✅ | 2 / 474(800) ✅ | 8617.35→8563.93 | 11506.09→10864.00 | 0.6119 / 1.7675 | 0.4318 / 2.4734 | 1.7771→1.7732 | 2.4214→2.3778 | [−0.02138,+0.01747] / [0.99527,1.00372] | [−0.12497,−0.09830] / [0.96789,0.98268] | 11.99 / 15.88 s |
| seed_101 | 2 / 189(800) **健康门槛 False*** | 2 / 521(800) ✅ | 5869.73→5851.49 | 6085.11→5517.81 | 0.5558 / 1.5406 | 0.3880 / 1.7899 | 1.56833→**1.56868**（+0.00035） | 1.6925→1.6389 | [−0.00136,+0.01147] / [0.99722,1.00052] | [−0.13370,−0.09999] / [0.96629,0.98425] | 12.55 / 16.23 s |
| seed_202 | 2 / 133(800) ✅ | **0 / 800(800) 上限 ❌** | 6549.46→6534.76 | 7216.75→6673.61 | 0.5562 / 1.6967 | 0.3882 / 2.0306 | 1.6824→1.6821 | 1.9349→1.8844 | [−0.00713,+0.01044] / [0.99719,1.00133] | [−0.13563,−0.09507] / [0.97040,0.99092] | 15.61 / 19.43 s |
| seed_303 | 2 / 186(800) ✅ | 2 / 445(800) ✅ | 6588.37→6568.82 | 7043.05→6447.56 | 0.5534 / 1.7272 | 0.3927 / 2.0708 | 1.7857→1.7837 | 1.9063→1.8523 | [−0.00780,+0.01034] / [0.99756,1.00214] | [−0.13402,−0.09957] / [0.97089,0.98780] | 11.16 / 14.84 s |
| seed_404 | 2 / 134(800) ✅ | 2 / 545(800) ✅ | 6022.36→6008.86 | 6701.00→6190.96 | 0.5466 / 1.6876 | 0.3878 / 1.8539 | 1.6879→1.6865 | 1.7257→1.6803 | [−0.00361,+0.01113] / [0.99786,1.00208] | [−0.12794,−0.10361] / [0.96061,0.97598] | 12.08 / 15.61 s |

\* seed_101 comp0：最终阶段 `success=True, status=2, nfev=189/800`，所有阶段 success，cost 下降 18.24，obs RMS 微降 1.54086→1.54058，但 track RMS 微升 0.00035 px，因此 `ok_ba_converged=False`（健康条件要求 obs 与 track RMS 均下降）。其余所有分量全部深度>0、gauge/root/root-rotation 误差 0、无 k/f 碰界、无 NaN/Inf、角点尺度 0.957–1.005（无折叠）。各 seed 的 pinhole jointR 热启动均 status=2 收敛（nfev 17–26 / 10–23；metric 34.92–44.78% / 21.15–28.85%；rel RMS 1.073–1.163%）。

### 3.3 各 seed 中心误差与 metric

| Run | 整体 absMed (m) | 整体 absRMS (m) | 整体 relMed | 整体 relRMS | another_ET absMed / relMed / relRMS | ET absMed / relMed / relRMS | metric score / mAA / clusterness | A/52 | 全局旋转中位误差 |
|---|---:|---:|---:|---:|---|---|---|---:|---:|
| baseline_repro | 0.026474 | 0.039124 | 0.6503% | 0.9416% | 0.03311 / 0.8436% / 0.9514% | 0.02647 / 0.6006% / 0.9305% | 51.43% / 34.62% / 100% | 18 | 0.363° |
| seed_101 | **0.021921** | **0.030934** | **0.5157%** | **0.7603%** | 0.02158 / 0.5497% / 0.8854% | 0.02192 / 0.4973% / 0.5908% | **59.46% / 42.31% / 100%** | **22** | 0.397° |
| seed_202 | 0.023924 | 0.033609 | 0.5536% | 0.8120% | 0.02320 / 0.5910% / 0.8454% | 0.02392 / 0.5428% / 0.7731% | 53.52% / 36.54% / 100% | 19 | 0.355° |
| seed_303 | 0.025268 | 0.033231 | 0.6247% | 0.8184% | 0.02772 / 0.7064% / 0.9647% | 0.01981 / 0.4494% / 0.6165% | 51.43% / 34.62% / 100% | 18 | 0.328° |
| seed_404 | 0.028332 | 0.038553 | 0.6936% | 0.9240% | 0.02934 / 0.7475% / 0.9023% | 0.02481 / 0.5629% / 0.9475% | 47.06% / 30.77% / 100% | 16 | 0.397° |
| **4 seeds 均值±std** | **0.02486 ± 0.00269** | **0.03408 ± 0.00321** | **0.5969 ± 0.0787%** | **0.8287 ± 0.0687%** | 0.02546 ± 0.00367 / 0.6487 ± 0.0935% / 0.8995 ± 0.0496% | 0.02262 ± 0.00223 / 0.5131 ± 0.0505% / 0.7320 ± 0.1647% | **52.87 ± 5.15% / 36.06 ± 4.81% / 100%** | 18.75 | 0.369° ± 0.034° |
| **4 seeds 中位 / 极差** | 0.02460 / 0.00641 | 0.03342 / 0.00762 | 0.5892% / 0.1779pp | 0.8152% / 0.1637pp | — | — | 52.47% / 12.40pp；35.58% / 11.54pp | — | — |
| COLMAP pinhole 参考 | — | — | — | — | — | — | 42.42% / 26.92% / 100% | — | — |
| COLMAP simple-radial 参考 | — | — | — | — | — | — | 61.94% / 44.87% / 100% | — | — |

逐 seed 关键观察：
- 每个 seed 相对同子集 pinhole jointR 热启动都明显提升：pinhole jointR score 按 seed 101/202/303/404 为 42.42/44.78/40.00/37.50%，径向 BA 对应 59.46/53.52/51.43/47.06%（逐 seed 提升 +17.04/+8.74/+11.43/+9.56 pp；mAA：pinhole 26.92/28.85/25.00/23.08% → 42.31/36.54/34.62/30.77%，+15.38/+7.69/+9.62/+7.69 pp），中心 rel RMS 也从 1.073/1.116/1.121/1.163% 改善到 0.760/0.812/0.818/0.924%。热启动 pinhole 子集指标随 seed 波动更大（score 37.5–44.8），径向 BA 在每个子集上都有增益。
- 精度重复性良好：4/4 seeds metric 高于 COLMAP pinhole 阈值，score 均值−std = 47.71% > 42.42，mAA 均值−std = 31.25% > 26.92；clusterness 恒 100%；rel RMS 全部 <1.0%（均值 0.829% < 1.2%）；两个场景 rel RMS/median 均无异常崩坏（another_ET relRMS 0.845–0.965%，ET 0.591–0.948%）。
- 收敛重复性有瑕疵：comp1 迭代数 445–800（seed_202 恰在 800 触顶），说明对部分随机子集 comp1 的 S3 平坦尾段需要接近/超过 800 次预算；seed_101 comp0 出现极小的 track RMS 回退（+0.00035 px）而触发健康门槛。

### 3.4 预注册重复性判据核对（不调整判据）

| 判据 | 结果 | 说明 |
|---|---|---|
| `baseline_reproduction` | ✅ True | 8 项复现检查、提交 sha 全一致 |
| `R1_all_seed_converged` | ❌ **False** | seed_101 comp0 `ok_ba_converged=False`（ftol status=2 但 track RMS +0.00035 px）；seed_202 comp1 status=0、800/800 触上限；其余 6/8 分量 True。若只看优化器 status=2 且非上限：7/8 分量、3/4 seeds（101/303/404）通过 |
| `R2_metric` | ✅ **True** | all seeds clusterness 100%；all seeds score/mAA 均 > 42.42/26.92；mean−std 47.71/31.25 也 > 阈值 |
| `R3_center` | ❌ **False** | rel RMS 均值 0.829% <1.2% 达标；但预注册“no_seed_collapse”包含 both_converged，seed_101 comp0 与 seed_202 comp1 使其 False。仅看精度（n_estimated=19、score>42.42、mAA>26.92、rel RMS<1.5%）：4/4 seeds 均通过，无精度崩坏 |
| `repeatability_positive` / `verdict` | ❌ **False / negative** | 因 R1 与 R3 的字面定义（含严格 `ok_ba_converged`）未满足；未修改判据或补跑挑 seed |

**解读边界**：正式预注册结论为 negative（严格收敛重复性 4/4 未达）。同时事实是：精度/中心/metric 在 4/4 seeds 上稳定高于 COLMAP pinhole 且无精度崩坏；4 个 seed 中 3 个双分量 status=2 非上限，另 1 个 comp1 触 800 上限但解质量仍好（53.52/36.54，rel RMS 0.812%）。主会话/学习者可据此决定是否将“稳定收敛”口径改为允许少量分量接近/达到迭代上限，或对 comp1 增加预算做后续批准实验；本会话不改判据、不追加挑 seed。

---

## 4. 初始化敏感性（seed 101）

同一 seed 101 随机 2000 轨迹子集；pinhole fixedR 在 comp0/comp1 分别 nfev 32/29（status=2），cost 20780.05/17698.65；pinhole jointR 热启动 nfev 21/10（status=2），cost 5869.73/6085.11。

| Run / 变体 | 初值 | 参数化 | comp0 status/nfev / 收敛 | comp1 status/nfev / 收敛 | cost 初→末 (comp0 / comp1) | 整体 absMed / absRMS (m) | 整体 relMed / relRMS | metric score / mAA / clusterness | A/52 | Δ vs 暖启动 | 预注册 init_robust |
|---|---|---|---|---|---|---|---|---|---|---|---|
| seed_101（暖启动参考） | pinhole jointR | sqc（primary） | 2 / 189(800) / 健康门槛 False* | 2 / 521(800) ✅ | 5869.73→5851.49 / 6085.11→5517.81 | 0.02192 / 0.03093 | 0.5157% / 0.7603% | 59.46% / 42.31% / 100% | 22 | 基准 | — |
| init_cold_sq_fixedR_seed101（EXP-037 已定义冷变体） | pinhole fixedR | sq（无中心化） | 2 / 201(800) ✅ | **0 / 800(800) 触上限 ❌** | 20780.05→5847.22 / 17698.65→5529.57 | 0.02318 / 0.03025 | 0.5906% / **0.7424%** | 55.56% / 38.46% / 100% | 20 | score −3.90pp；mAA −3.85pp；relRMS −0.0178pp（中心略优） | ❌ False（comp1 未收敛） |
| init_cold_sqc_fixedR_seed101（匹配 primary 冷启动） | pinhole fixedR | sqc（r0² 取自 fixedR 初态） | 2 / 241(800) ✅ | 2 / 643(800) ✅ | 20780.05→5846.90 / 17698.65→5524.01 | 0.02324 / 0.03020 | 0.5921% / **0.7411%** | 57.53% / 40.38% / 100% | 21 | score −1.93pp；mAA −1.92pp；relRMS −0.0191pp（中心略优） | ✅ True |

- 两种冷启动的最终 cost/重投影/中心误差与暖启动同量级，rel RMS 甚至略好（0.742%/0.741% vs 0.760%），metric 也均远高于 COLMAP pinhole（55.56/57.53% vs 42.42%）。因此**主方案不是只能依赖 jointR 热启动才能取得好解**。
- 但初始化确实改变收敛路径与预算消耗：matched sqc 冷启动两分量都收敛但迭代更多（241/643 vs 189/521）；EXP-037 已定义 sq 冷启动在 EXP-037 确定性 top-2000 上曾 165/436 收敛，而在此随机 seed_101 子集上 comp1 800 次触上限（status=0），说明冷启动收敛性对轨迹子集/预算敏感。
- `init_sensitivity_pass=False, partial=True`（按预注册两冷变体都需“收敛+阈值”，只有 matched sqc 满足）。冷启动解的中心略好但 metric 略低（warm 59.46/42.31 vs 57.53/40.38），属不同局部最优/初值路径差异，未达“明显崩坏”。

---

## 5. 数据量敏感性（seed 101，全量有效多视图轨迹）

采样帧为全量有效 len≥3 轨迹（comp0 **3733** / comp1 **3696**；<4000 上限，取“全量可用 tracks 上限”），确定性顺序；包含 seed_101 的 2000 条随机子集；每分量完整重跑 pinhole fixedR/jointR + 径向 BA（同一 primary sqc，warm pinhole jointR 在全量轨迹上重算）。

| 项 | seed_101（2000 随机轨迹） | data_all_multiview_seed101（全量多视图） | 变化 |
|---|---:|---:|---|
| 轨迹数 comp0 / comp1 | 2000 / 2000 | 3733 / 3696 | ×1.87 / ×1.85 |
| 观测数 comp0 / comp1 | 8376 / 7410 | 15481 / 13779 | ×1.85 / ×1.86 |
| 平均 track 长度 comp0 / comp1 | 4.19 / 3.71 | 4.15 / 3.73 | 基本不变 |
| pinhole jointR cost comp0 / comp1 | 5869.73 / 6085.11 | 12053.54 / 13172.06 | — |
| pinhole jointR metric score / mAA | 42.42% / 26.92% | 37.50% / 23.08% | — |
| comp0 status / nfev / 收敛 | 2 / 189 / False*（健康门槛） | 2 / 106 / True | 迭代减少 |
| comp1 status / nfev / 收敛 | 2 / 521 / True | 2 / **754** / True（接近 800 上限） | 迭代 +44.5% |
| comp0 cost 初→末 | 5869.73→5851.49 | 12053.54→12029.95 | — |
| comp1 cost 初→末 | 6085.11→5517.81 | 13172.06→12175.46 | — |
| comp0 obs med / RMS 末 (px) | 0.5558 / 1.5406 | 0.5559 / 1.7209 | obs 组成变化 |
| comp1 obs med / RMS 末 (px) | 0.3880 / 1.7899 | 0.3909 / 2.0218 | obs 组成变化 |
| 整体 absMed / absRMS (m) | 0.02192 / 0.03093 | 0.02571 / 0.03353 | +0.00379 / +0.00260（变差） |
| 整体 relMed / relRMS | 0.5157% / 0.7603% | 0.6549% / 0.8187% | +0.1392pp / +0.0584pp（变差） |
| another_ET relMed / relRMS | 0.5497% / 0.8854% | 0.6696% / 0.9159% | 变差 |
| ET relMed / relRMS | 0.4973% / 0.5908% | 0.5623% / 0.6948% | 变差 |
| metric score / mAA / clusterness | 59.46% / 42.31% / 100% | **49.28% / 32.69% / 100%** | −10.18pp / −9.62pp |
| A/52 | 22 | 17 | −5 |
| 径向 BA / run 总耗时 | 12.55 / 16.23 s | 26.93 / 31.79 s | +14.38 / +15.56 s |

- 预注册 `data_volume_ok=True`（收敛、clusterness 100%、49.28%/32.69% > COLMAP pinhole、rel RMS 0.819% ≤1.2%），但这是“稳定性门槛”，**不是“数据量带来改善”**。
- **未观察到数据量收益**：相对同 seed 2000 轨迹运行，metric 低 10.18/9.62 pp、中心四项指标全部变差（rel RMS +0.058 pp、rel median +0.139 pp、abs median +0.0038 m、abs RMS +0.0026 m），耗时约 2×，comp1 S3 754/800 次接近上限。相对确定性 top-2000 基线 metric 也低 2.15/1.92 pp（中心 rel RMS 0.819% 优于基线 0.942%，rel median 0.655% 与 0.650% 接近）；相对 4 seed 均值 metric 更低（49.28 vs 52.87），rel RMS 略优（0.819 vs 0.829）。结论更符合“**无进一步改善/饱和并回到基线水平**”，而非精度随数据量提升。
- 可能原因（GT-free 可观察）：全量池包含更多短轨迹（平均长度 4.15/3.73，与随机 2000 子集相近但远低于确定性 top-2000 的 5.05/4.35），且包含所有质量较低但过门槛的轨迹（RMS 接近 20px、视差接近 2°），鲁棒 loss 下的有效观测构成改变；同时 comp1 参数/点数 1.85× 使 S3 平坦尾段更慢（754 vs 521 次），有限的 800 预算内未完全走到与 2000 子集同等收敛质量。

---

## 6. 预注册判据总表

| 判据 | 结果 | 摘要 |
|---|---|---|
| `baseline_reproduction` | ✅ True | RA/TA/tracks/pinhole/primary BA/centers/metric 全部与 EXP-037/035 存档一致（差异 0.0；提交 sha 相同） |
| `R1_all_seed_converged` | ❌ False | seed_101 comp0 健康门槛 False（ftol status=2，track RMS +0.00035 px）；seed_202 comp1 800 上限 status=0；3/4 seeds 两分量 status=2 非上限（7/8 分量） |
| `R2_metric` | ✅ True | 全部 seed clusterness 100%、score 47.06–59.46%（均>42.42）、mAA 30.77–42.31%（均>26.92）；mean−std 47.71/31.25 高于阈值；均值±std 52.87±5.15 / 36.06±4.81 |
| `R3_center` | ❌ False | rel RMS 均值 0.829% <1.2% 达标；因 no_seed_collapse 含 both_converged，seed_101/seed_202 使其 False；仅看精度则 4/4 seeds 无崩坏（rel RMS 0.760–0.924%） |
| `repeatability_positive` / `verdict` | ❌ **False / negative** | 预注册判据未达（不调判据） |
| `init_sensitivity_pass` / `partial` | ❌ False / ✅ partial | matched sqc 冷启动收敛+过阈值（57.53/40.38，relRMS 0.741%）；EXP-037 定义 sq 冷启动 comp1 触上限（metric 55.56/38.46，relRMS 0.742%） |
| `data_volume_ok` | ✅ True（但相对 seed101 变差） | 全量 3733/3696 轨迹：49.28/32.69/100%，relRMS 0.819%，两分量 status=2（comp1 754/800）；相对 seed101 metric −10.18/−9.62 pp、中心变差 |

---

## 7. 讨论、异常与局限

1. **采样稳定性 vs 严格收敛**：4 个随机 seed 的精度表现稳定且全部显著超过 COLMAP pinhole（即使最差 seed_404 也达 47.06%/30.77%，高于 42.42%/26.92%；均值 52.87/36.06，均值−std 47.71/31.25 仍高于阈值），中心误差 rel RMS 均值 0.829%（全部 <1.0%），说明 EXP-037 主方案的精度优势不是单一确定性 top-2000 采样的偶然结果。但严格“每个 seed 两分量都满足完整健康条件并 ftol 收敛”在 4 个 seed 中只有 3 个（seed_202 comp1 触 800 上限；seed_101 comp0 触发微小 track RMS 回退的健康门槛）。
   - `ok_ba_converged` 的健康门槛直接继承自 EXP-037（要求 obs RMS 与 track RMS 均下降）。seed_101 comp0 的径向解相对 pinhole jointR 初值改动极小（cost −18.24、obs RMS −0.00028 px、k 仅 ±0.011、f/f0 ±0.3%），track RMS 微升 0.00035 px（相对 0.022%）使该布尔量为 False；这是判据定义的严格性，而非优化器未收敛（scipy success=True、status=2、nfev=189<800）。报告中同时列出原始事实与预注册布尔值，不修改判据。
   - seed_202 comp1 是真正的预算/收敛问题：800/800 status=0，但 cost 仍下降 543、obs/track RMS 均下降、metric 53.52/36.54、rel RMS 0.812%，属于“未完全 ftol 收敛但解质量已好”的平坦尾段。若未来要提升收敛稳定性，可考虑对 comp1 增加 S3 预算（如 1200–1600）或检查该子集的病态/离群轨迹；本实验未调参、未追加。
2. **初始化**：冷启动 fixedR 的两个变体均达到与暖启动相当或略好的中心误差（rel RMS 0.741–0.742% vs 0.760%），metric 55.56–57.53% 仍远高于 COLMAP pinhole；说明主方案不依赖 jointR 热启动才能得到好解。但冷启动的迭代预算更紧：EXP-037 已定义 sq 冷变体在随机 seed_101 子集 comp1 800 次触上限（EXP-037 top-2000 上为 165/436 次），matched sqc 冷启动则 241/643 收敛。因此“初始化”对最终精度影响不大（中心略优、metric 略低 2–4 pp），对收敛速度/是否触上限影响明显。
3. **数据量**：全量有效多视图轨迹（1.87× 轨迹、1.85×/1.86× 观测）没有改善 metric/中心，反而相对 seed_101 2000 轨迹明显下降、相对确定性基线与 4 seed 均值也无优势（仅 rel RMS 0.819% 优于两者的 0.942%/0.829%）。这可能因为随机 2000 子集已覆盖主要高质量长轨迹，而全量池加入大量短/弱几何（但仍过 20px/2° 门槛）轨迹改变了鲁棒 cost 组成；同时 comp1 754/800 次显示更多轨迹并未让优化更容易。该变体只测了 1 个 seed/数据量点，不能排除其他采样量（如 3000）或按长度/质量分层的效应。
4. **采样规则差异**：EXP-035/037 原选择是确定性质量排序 top-2000（平均长度 5.05/4.35，obs 10097/8691）；本实验随机 seed 从 len≥3 有效池均匀无放回抽样（平均长度 4.16–4.20/3.71–3.74，obs 8311–8392/7410–7474），因此随机重复同时改变了“具体轨迹”和“长度/质量构成”（更短、更少观测）。这比“保持原长度分布的重采样”更接近无偏随机子集，也是随机 seed 的观测数低于基线的原因；若需区分“采样随机性”与“质量偏置”，后续可在相同长度分层内重采样。
5. **实现透明记录**：
   - 首次脚本尝试在 baseline 的 pinhole 评估处因 `evaluate_states` 未接收 `scene_map` 报 `KeyError: 'scene_map'`（尚未运行任何径向 BA/未产生结果），修复函数签名后重新从预注册开始干净运行；最终结果全部来自 12:36:08–12:38:44 UTC 的单次完整运行（脚本 sha 起止一致 `ccb0d252…`；失败尝试的临时预注册/日志已被覆盖，不进入结果）。
   - `r0²` 代码路径观察：EXP-037 `compute_r0_sq` 实际返回 `mean(yn² + r2²)`（0.110820/0.071832，真 mean r2 = 0.111636/0.091736）。本实验未改动 EXP-037 代码，为复现一致沿用同一公式；该标量仅为参数化预条件中心，不改变模型/最优解。matched 冷启动的 `r0²` 用同一公式在自身 fixedR 初态计算（0.113599/0.066042，真 mean r2 0.116891/0.087842）。此外 `run_variant` 的 sqc bounds 固定覆盖 k/f 合法范围，全部 run 未碰界（|k|≤0.136、f/f0∈[0.961,1.007]、角点尺度∈[0.957,1.008]）。
6. **局限**：仅 ETs 单数据集；4 个随机 seed（非大样本，std 用 ddof=1）；初始化/数据量仅在 seed 101 各测 1–2 个变体；全量数据量只测 len≥3 全池（未测 4000 含 len-2 或分层采样）；COLMAP pinhole/simple-radial 参考为历史日志值未重跑；metric 阈值严格（单命中=1.923 pp），seed 间 score 极差 12.4 pp 主要来自少量命中变化；未提交 Kaggle；未做网格搜索或后验删点。

---

## 8. 资源、清理与完整性

| 项目 | 数值 |
|---|---|
| 环境 | Python 3.10.20、Windows-10-10.0.19045-SP0、numpy 2.2.6、cv2 4.13.0、scipy 1.15.3、h5py 3.12.1、pycolmap 3.11.1、psutil 7.2.2；`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`、`cv2.setNumThreads(4)`；CPU only（16 逻辑核宿主，单进程 4 线程） |
| 总 wall | **155.80 s**（UTC 12:36:08→12:38:44；`script_sha256_at_start == script_sha256_at_end == ccb0d2523e0f826c…`） |
| 各 run 耗时（wall） | static load 0.053 s；baseline_repro 15.89 s；seed_101 16.24 s；seed_202 19.43 s；seed_303 14.84 s；seed_404 15.61 s；init_cold_sq_fixedR_seed101 21.50 s；init_cold_sqc_fixedR_seed101 20.05 s；data_all_multiview_seed101 31.80 s；cleanup 0.002 s |
| 优化耗时 | 径向 BA（comp0+comp1）：baseline 11.99 s；seeds 12.55 / 15.61 / 11.16 / 12.08 s；冷启动 17.84 / 16.38 s；全量 26.93 s；pinhole BA 1.41–2.73 s/run |
| CPU / 内存（psutil 0.1 s，1421 samples） | 进程 CPU 平均 **99.91%**（≈1 核）、峰值 **129.0%**；系统 CPU 平均 9.93%、峰值 47.3%；CPU user 138.97 s + sys 16.86 s；RSS 平均 **149.65 MB**、峰值 **185.64 MB**，峰值工作集 **187.11 MB**；无 GPU |
| 清理 | 脚本清理 `EXP-038_tmp/` 18 文件 **66,272 B**（GT/threshold 过滤文件 2 + 临时提交 CSV 16），删除 tmp 目录（`tmp_dir_removed=True`）；保留脚本/预注册/结果/日志/CSV/报告（小文件，无大数据残留） |
| 完整性 | 受保护目标 150 文件（`work/featureout` 全部、`data` 全部、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION}.md`）前后 size/mtime_ns/sha256 全一致；额外只读目标（EXP-033..037 全部产物与脚本、既有 `__pycache__`）共 57 文件；合计 **207 文件** `all_unchanged=True`（added/removed/changed 均空）；`EXPERIMENT_LOG.md` 脚本运行期间未改动，脚本结束后仅追加 EXP-038 一行 |
| 源数据哈希 | ETs keypoints `a5b3f9aca75ede5b…`、matches `022876f4ae21be7a…`（与 EXP-033..037 一致）；参考脚本 sha256：EXP-033 `732782ab…`、EXP-034 `e735629c…`、EXP-035 `e7baa8af…`、EXP-036 `13cb943e…`、EXP-037 `49ac52de…` |

---

## 9. 产出文件与复现

`work/experiments/` 下 EXP-038 产物：
- `EXP-038_ba_repeatability.py`（107,525 B；sha256 `ccb0d2523e0f826c…`）：完整脚本（预注册、静态数据、每 run 完整 RA/TA/轨迹/三角化/pinhole+径向 BA/metric、基线复现检查、聚合与判据、CSV/JSON/日志、资源/清理/完整性）。
- `EXP-038_preregistration.json`（11,363 B；sha256 `3812101a051c27b4…`）：运行前落盘的假设/配置/判据。
- `EXP-038_results.json`（491,749 B；sha256 `1f863c43ab46f1e2…`）：全部结构化结果（meta/静态数据/8 runs 完整 BA 与评估/基线复现 8 项检查/判据/资源/清理/完整性）。
- `EXP-038_analysis.log`（23,267 B；sha256 `2a04797f35606748…`）：完整运行日志。
- `EXP-038_runs_summary.csv`（15,093 B；sha256 `1cc7e7208d6de412…`）：8 runs × 135 列汇总表。
- `EXP-038_report.md`：本报告。
- `learning/experiments/EXPERIMENT_LOG.md`：脚本结束后追加 EXP-038 一行（状态“已完成，结果待讲解”）。

复现命令（项目根目录 PowerShell；纯 CPU 约 156 s）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& tools\run_env.ps1 -u work\experiments\EXP-038_ba_repeatability.py
```

---

## 10. 一句话结论

EXP-038 逐位复现了 EXP-037 主方案（51.43%/34.62%/100%，rel RMS 0.9416%）；4 个随机 track 采样 seed 的精度/中心/metric 稳定超过 COLMAP pinhole（score 52.87±5.15%，mAA 36.06±4.81%，clusterness 恒 100%，rel RMS 0.829±0.069%，全部 4/4 seeds > 42.42/26.92 且无精度崩坏），但预注册的严格收敛重复性判据未达（verdict=negative：seed_202 comp1 在 800 次触上限 status=0，seed_101 comp0 因 track RMS +0.00035 px 未过健康门槛；其余 6/8 分量与 3/4 seeds 双分量 status=2 收敛）；初始化方面冷启动 fixedR 同样得到高于 COLMAP pinhole 的解且中心略好（匹配 sqc 冷启动收敛 57.53/40.38%，rel RMS 0.741%；EXP-037 定义 sq 冷启动 comp1 触上限但 55.56/38.46%，rel RMS 0.742%），但收敛预算更敏感；数据量增至全量有效多视图轨迹 3733/3696 未带来改善（49.28/32.69%，rel RMS 0.819%，comp1 754/800），相对 seed_101 明显下降、仅回到接近基线水平；总 wall 155.8 s、RSS 峰值 185.6 MB、207 只读/受保护文件前后一致、未提交 Kaggle，正式预注册结论保持 negative 并如实交付，待讲解/决定是否追加收敛预算等后续实验。
