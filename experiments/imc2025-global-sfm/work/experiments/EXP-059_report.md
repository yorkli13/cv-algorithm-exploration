# EXP-059 报告：BA 局部不确定性 / Schur complement 剖析 + 旋转–中心解耦融合探针（ETs）

- 状态：**已完成，结果待讲解**（`diagnostic_complete=True`；`algorithm_probe_verdict=negative`：B1/B2 均未达强正/部分正门槛，按预注册保留 EXP-048/049 SBW-2000 为推荐主候选）
- 日期：2026-12-29（最终干净运行 UTC `2026-12-29T05:59:28Z` → `06:00:44Z`）
- 数据：ETs（22 图；2 个 GT-free 分量：comp0 `another_ET` 10 图、comp1 `ET` 9 图；3 张离群图无位姿；19 有效相机）
- 运行环境：纯 CPU 4 线程（`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`、`cv2.setNumThreads(4)`）；无 GPU、无 Kaggle 提交
- 预注册：`work/experiments/EXP-059_preregistration.json`（23,455 B；sha256 `3ae091f28219e5078f67404b120d5c84629fe235632aeae6d8e42cacd912892c`；在加载数据/任何 EXP-059 BA、Hessian、对齐或 metric 计算前写入并冻结；运行起止一致，未修改）
- 脚本：`work/experiments/EXP-059_ba_uncertainty_decoupling.py`（115,592 B；sha256 `f145ca04707f192fdd271b1fa669c9ca05f32d0b129cfd1958c3d585f98bb23e`，最终干净运行起止一致）
- 产物：`EXP-059_results.json`（1,522,866 B；sha256 `c0494ae9c282751c1a4b5b818775424891305e4907e00605a2c5c70ed0a942ec`）、`EXP-059_analysis.log`（9,627 B）、`EXP-059_runs_summary.csv`（4 行）、`EXP-059_uncertainty_{per_camera,components,coupling_global,eigenmodes,correlations}.csv`、`EXP-059_submission_{SBW_det_repro,RotTransfer_preBA,B1_fixedR,B2_jointR}.csv`、本报告
- 总 wall：**76.60 s（1.28 min，远快于 6–10 min 目标）**；进程 CPU 均值 100.13% / 峰值 129.0%；系统 CPU 均值 10.33% / 峰值 36.7%；RSS 均值 180.80 MB / 峰值 198.13 MB（Peak WSet 198.63 MB）；CPU user 64.94 s + sys 11.89 s
- GT 使用：GT labels/thresholds 仅用于官方 `third_party/metric.py` 评分、连续中心/旋转误差、逐相机/低支持/Horn 诊断及与不确定性预测的相关分析（eval-only）；**SBW state 恢复、Hessian/Schur/不确定性、世界旋转对齐 Q、RotTransfer 初值、B1/B2 优化/权重/停止、阈值/判据全部 GT-free**。

---

## 0. 核心结论

1. **SBW_det 参数状态精确恢复（差 0）**：
   - 静态 sanity（orientation / pycolmap `SIMPLE_RADIAL` max diff 5.68e-14 px / 合成 radial BA / pinhole 等价 / 旋转对齐合成单测 9.01e-15°）全过；primary RA/TA/pools 复现（RA 中位 1.4810°、keep_edges 57）。
   - fresh `baseline_top2000`：S1–S3 prepare 14.42 s + SBW S4 36.36 s；S4 nfev **150 / 1475**、status **2/2**、cost **6471.653848 / 6480.397028**（与 EXP-048 存档差 0.0）；从同一 S3 状态重算冻结 `w_sbw` 与 fresh `sbw_diag` 的 α/W 差 **0.0**；随后所有 Hessian、B1、B2 均使用同一冻结 `w_sbw`（不重算）。
   - 指标与存档完全一致：**57.5342% / 40.3846% / 100% / A=21/52**，absMed 24.953 mm、absRMS 35.674 mm、relMed 0.5887%、relRMS 0.8610%、rotMed 0.3282°、低支持6 34.089 mm、全体19 30.510 mm；fresh CSV sha256 `81271fd4…` 与存档相同；逐相机中心/旋转误差最大差 **0.0**。

2. **Part A（诊断完成）：Hessian/Schur 全 sanity 通过，旋转–中心–内参存在强局部耦合；预测不确定性对 GT 误差/f/k spread 有选择性解释力，但对 5-seed 旋转 spread 不成立**：
   - 在 x* 构造 IRLS/GN Hessian `H = J_eff^T diag(w_rob) J_eff`（`w_rob=1/sqrt(1+(r_eff/4)^2)`，`r_eff=sqrt(w_sbw) r_px`）：2m=20194/17382 标量残差，n_free=6073/6065（相机参数 73/65 + 点 6000/6000），dof=14121/11317；FD max **4.44e-9 / 4.20e-9**；robust cost 与 S4 终值一致（rel diff 0）；`H` 不对称相对 **1.2e-16 / 1.0e-16**；`w_rob∈[0.263,1.0]` / `[0.287,1.0]`；σ²_hat **0.8331 / 0.9874**（σ=0.913/0.994）。
   - 4000 个 3×3 点块全部直接可逆（**direct 2000+2000，regularized 0，singular 0**；条件数 min/median/max：comp0 2.31/22.4/4.35e3，comp1 2.86/32.3/255）；固定正则规则未触发。
   - Schur 补：重建相对误差 **1.42e-15 / 1.12e-15**，对称不对称 2.32e-16 / 1.29e-16；**S 正定**（λ_min 3.368e3 / 8.395e3，λ_max 6.435e8 / 7.383e8，cond_raw 1.911e5 / 8.795e4）；逆一致性 1.30e-12 / 8.38e-13；归一化 `S_norm` cond **4.333e4 / 2.388e4**；块条件数（归一化）center 195.5/82.2、rotation 46.0/**500.5**、intrinsics_sqc 47.5/117.0。
   - 全局归一化相关耦合（Frobenius RMS / max|corr| / max canonical / MI proxy）：comp0 center–rotation **0.253 / 0.829 / 5.85 / 54.94**、center–intr **0.251 / 0.783 / 5.31 / 27.61**、rot–intr **0.327 / 0.897 / 7.53 / 14.01**；comp1 center–rotation **0.226 / 0.953 / 3.81 / 56.38**、center–intr **0.166 / 0.542 / 2.96 / 27.90**、rot–intr **0.253 / 0.652 / 4.89 / 27.89**。**旋转、中心、径向内参在 SBW_det 最优点强耦合**；逐相机 center–rotation max|corr| 最高 0.953（et005）、0.861（et002）、0.829（an001/an010）。
   - 最弱/最强归一化特征向量：
     * comp0 最弱 λ=1.091e-4：type loading **center 70.8% / rotation 13.0% / intr_s 16.1% / intr_q 0.05%**；主要相机 an009 21.2%、an008 17.9%、an010 15.5%、an007 13.4%、an006 9.1%；主分量 an009/an010/an008 的 **center z**（+0.385/+0.358/+0.279）、an007/an006 center x（−0.259/−0.238）、an001 intr_s（+0.207）、an009 rot y（−0.176）。最强 λ=4.726：center 46.2%/rot 29.8%/intr 24.0%，an009 54.5%、an010 38.6% 主导。
     * comp1 最弱 λ=2.200e-4：**rotation 35.0% / intr_s 56.0% / center 9.0% / intr_q 0.04%**；et007 19.5%、et008 15.0%、et006 13.8%、et005 12.7%；主分量 et007/et008 rot y（−0.328/−0.292）与 et001/et002/et000/et003/et007/et004/et005/et006 的 **intr_s（−0.23~−0.28）同号齐动**（共享径向尺度弱模）。最强 λ=5.253：center 31.2%/rot 26.4%/intr 42.4%，et003 73.7%、et000 23.6% 主导。
   - 每相机相对中心化不确定性最高：**an010 6.608 mm、an009 5.760、an001 5.117、et003 4.932、an008 4.332、et004 3.306、et008 3.017**；最低 et001 1.810、an004 1.979。旋转：**an010 0.1723°、an009 0.1061°、an003 0.0896°、et008 0.0844°、et003 0.0755°**；最低 et002 0.0339°、et001 0.0389°。f/k：std_f 1.42–2.79 px、std_k 0.00231–0.00849（最高 an010 2.73 px/0.00849、an009 2.26/0.00653、et003 2.79/0.00542、et008 2.61/0.00582）。
   - 与 spread/GT 误差/obs 的相关（pooled19，Spearman ρ / p；完整 66 行见 `EXP-059_uncertainty_correlations.csv`）：
     * 预测中心 vs 5-seed 中心 spread：ρ=**+0.263** (p=0.276)，r=0.333 (p=0.163)；分分量 comp0 ρ=+0.636 (p=0.048)、comp1 ρ=+0.617 (p=0.077)。固定 gauge 块 ρ=+0.484 (p=0.036)。
     * 预测中心 vs GT 中心 abs 误差：ρ=**+0.332** (p=0.166)，r=0.218 (p=0.369)；comp0 ρ=−0.079 (p=0.829)、**comp1 ρ=+0.950 (p=0.0001)**。vs GT rel%：ρ=+0.372 (p=0.117)。
     * 预测旋转 vs 5-seed 旋转 spread：ρ=**−0.272** (p=0.260)，r=−0.223 (p=0.359)；comp0 +0.224 (p=0.533)、comp1 −0.117 (p=0.765) → **不支持正相关（HA3=False）**。
     * 预测旋转 vs GT 旋转误差：pooled ρ=+0.139 (p=0.572)，但 comp0 **ρ=+0.745 (p=0.013)**、comp1 **ρ=+0.883 (p=0.0016)**。
     * 预测中心/旋转 vs obs 数：ρ=**−0.511** (p=0.0255，r=−0.675 p=0.0015) / **−0.370** (p=0.119，r=−0.610 p=0.0056)（均负相关，观测支持越少不确定性越高）。
     * 预测 std_f/std_k vs 5-seed f/k spread：ρ=**+0.625** (p=0.0043，r=0.558 p=0.0131) / ρ=**+0.384** (p=0.104，r=0.457 p=0.0491)；vs obs ρ=−0.549 (p=0.015) / **−0.819** (p<1e-4)。
   - 符号预测 flags：HA1=True、HA2=True、**HA3=False**、HA4=True、HA5=True、HA_intrinsics_seed_spread_positive=True。诊断完整性 `diagnostic_complete=True`（与符号是否全支持无关）。

3. **Part B 对齐与混合初值**：
   - RadialK 旋转恢复与 CSV 差 ≤5.0e-10；逐分量 GT-free Kabsch Q：`det(Q)=+1.000000`、正交误差 4.4e-16 / 8.9e-16；对齐后与 SBW 旋转差中位/最大 **0.1001°/0.4857°**（comp0，max an010）与 **0.3138°/0.7499°**（comp1）；相对旋转不变量 `R_i R_j^T` 保持误差 **9.99e-16 / 8.88e-16**（相对 SBW 最大差 0.5885° / 1.3800°）。对齐后 rotMed **0.1559°** 与 RadialK 存档一致（差 4.7e-12°）。
   - RotTransfer preBA（C/X/k/f/w=SBW_det，R=aligned RadialK）：FD **4.32e-9 / 4.03e-9**，深度全正（minDepth 0.6599 / 1.0062，0 非正），robust cost **13335.378 / 90788.900**（SBW 终值 6471.65 / 6480.40）；加权 obs RMS 1.7794 / 5.3807 px（未加权 2.1995 / 5.6692 px，中位 1.1162 / 3.9620，max 66.60 / 67.49）；GT 评估：中心/metric 与 SBW 完全相同（**57.5342/40.3846/100/A=21、absMed 24.953、relRMS 0.8610%**），旋转 rotMed **0.1559°**、rotRMS 0.2793°（low6 34.089 mm）。仅作初值诊断，不作结果。

4. **B1 固定旋转加权 S4（核心探针）**：
   - 收敛：comp0 nfev **581/4800**、status **2**、success=True、cost 13335.378→**6481.468**（8.90 s）；comp1 nfev **163/4800**、status **4**（ftol+xtol 同时满足）、success=True、cost 90788.900→**6575.965**（2.73 s）；FD 4.74e-9/5.32e-9；深度全正（0.6567/1.0099）；k∈[−0.01892,+0.01785]/[−0.13450,−0.11382]，f/f0∈[0.99631,1.01083]/[0.92477,0.94479] 未碰界；gauge 全 0/≤5.1e-15/2.55e-14；旋转固定保持最大变化 2.55e-14°；加权 obs RMS 1.779→1.227 / 5.381→1.386 px；未加权 2.200→1.896 / 5.669→2.650 px。
   - 结果：**score 51.4286% / mAA 34.6154% / clusterness 100% / A=18/52**；absMed **27.253 mm**、absRMS **36.820 mm**、relMed 0.6756%、**relRMS 0.8853%**；**rotMed 0.1559°**（精确保持 RadialK 好旋转）、rotRMS 0.2793°；低支持6 **23.170 mm**（SBW 34.089，ratio 0.680，显著改善）、全体19 32.273 mm（SBW 30.510，略差）；最差中心 et008 75.98 mm，最差旋转 an010 0.764°。
   - Gate：`gate_B1_ok=False`，唯一原因 **comp1 status==4 而非预注册严格 status==2**（其余全部检查通过：success、非 cap 163<4800、FD、深度、gauge、约束、覆盖 2000 tracks/10097 & 8691 obs/pair 45/45 & 36/36、权重不变、clusterness 100%、CSV 校验通过）。按冻结门槛 B1 verdict=**negative**；且即使放宽 status，其 score 51.43<55、mAA 34.62<38 也不满足 partial 条件。

5. **B2 解冻旋转联合精修（从 B1 初值）**：
   - 收敛：comp0 nfev **323/4800**、status **2**、cost 6481.468→**6469.222**（8.13 s）；comp1 nfev **110/4800**、status **2**、cost 6575.965→**6465.560**（2.45 s）；全阶段严格 status=2 非 cap；FD 4.67e-9/3.89e-9；深度全正（0.6559/1.0132）；k∈[−0.00833,+0.01806]/[−0.14119,−0.11016]，f/f0∈[0.99593,1.01229]/[0.92360,0.94693] 未碰界；gauge 全过；加权 obs RMS 1.227→1.2256 / 1.386→1.3754 px；未加权 1.896→1.8964 / 2.650→2.643 px；非根旋转相对 B1 变化中位/最大 0.0191°/0.4274°（comp0）、0.0796°/0.1984°（comp1），相对 SBW 旋转中位/最大 0.0978°/0.1100°、0.2823°/0.6502°；中心相对 SBW 位移中位/最大 3.76/10.48 mm、3.50/6.06 mm。
   - Gate：**`gate_B2_ok=True`（两分量全过；覆盖 comp0 2000 tracks/10097 obs/pair 45/45/lt5=3/minobs 161，comp1 2000/8691/pair 36/36/lt5=0/minobs 539；权重 sha 不变；clusterness 100%；CSV 校验通过）**。
   - 结果：**score 51.4286% / mAA 34.6154% / clusterness 100% / A=18/52**；absMed **29.014 mm**、absRMS **34.882 mm**、relMed 0.6583%、**relRMS 0.8440%**（优于 SBW 0.8610%）、**rotMed 0.1682°**（≤0.20°、接近 RadialK 0.1559°）、rotRMS 0.2140°；低支持6 **26.436 mm**（SBW 34.089，ratio 0.775）、全体19 **30.474 mm**（SBW 30.510）；最差中心 et004 56.63 mm（优于 SBW 69.78）、最差旋转 an010 0.413°（优于 SBW et008 0.667°）；逐相机中心 8/19 改善、旋转 9/19 改善。
   - 注意：B2 在同一冻结 SBW 权重/同一 tracks/obs/同一模型与 loss 下，robust cost **6469.222/6465.560 低于 SBW_det 的 6471.654/6480.397**，说明 BA 目标存在多个局部最优盆地；B2 落在“旋转好（0.168°）、连续 relRMS/低支持/最差相机改善，但 Horn metric A=18 vs 21、absMed 变差”的邻近盆地。
   - **B2 预注册判定仍为 negative**：gate 通过且 rotMed≤0.20、relRMS≤0.8610% 均满足，但 score 51.4286% < 57.5342%、mAA 34.6154% < 40.3846%（partial 分支 a 要求 score≥55 & mAA≥38；分支 b 要求 score/mAA/relRMS 均不劣于 SBW），未达 partial/strong 阈值；不调门槛。

6. **总判定**：`diagnostic_complete=True`；`algorithm_probe_verdict=negative`（B1=negative，B2=negative）；`combined_verdict="diagnostic_complete=True; algorithm_probe_verdict=negative"`。按预注册规则，**推荐主候选仍为 EXP-048/049 SBW-2000**。算法结论：固定 RadialK 旋转做中心/点/内参 B1 会得到低支持中心明显改善但整体 metric/relRMS 变差的解（且 comp1 以 status=4 结束触发严格门槛失败）；再释放旋转的 B2 得到严格 gate 全过、同时具有好旋转 0.168° + 优于 SBW 的 relRMS 0.8440% + 低支持/最差相机改善的合法局部最优（且目标 cost 更低），但 Horn 离散命中少 3 hits（A=18）导致 metric 显著低于 SBW；旋转–中心解耦“部分有效但不足以同时满足预注册中心/metric/旋转门槛”。

---

## 1. 原理、假设与预注册设计

预注册在真实计算前写入 `EXP-059_preregistration.json`（sha256 `3ae091f2…`，运行前后一致），完整存于 `EXP-059_results.json.meta.pre_registration`。核心假设：

| 假设 | 预注册预测 | 结果 |
|---|---|---|
| **H_A1** gauge 固定 Hessian/Schur 正定 | `H=J^T W J` 对称 PSD、点块可逆、S 对称 PD、重建误差小 | **支持**：H 不对称 ≤1.2e-16；4000 点块全部直接可逆（cond max 4.35e3）；S 重建 1.4e-15/1.1e-15、PD、cond_norm 4.33e4/2.39e4 |
| **H_A2** 预测不确定性解释 spread/误差/obs | 中心/旋转/内参预测不确定性与 spread/GT 误差正相关、与 obs 负相关 | **部分支持/选择性**：中心–中心 spread ρ+0.263（p .276；分量 +0.636/+0.617）；中心–GT abs 仅 comp1 强（+0.950）comp0 无（−0.079）；旋转–GT rot 分分量强（+0.745/+0.883）但 pooled 弱（+0.139）；**旋转–旋转 spread 不支持（ρ−0.272，HA3=False）**；obs 负相关支持；f/k 预测 std 与 seed spread 正相关（f ρ+0.625，k ρ+0.384） |
| **H_A3** 耦合 | S^-1 块相关/MI 显示旋转、中心、内参显著耦合 | **支持**：全局归一化相关 RMS 0.17–0.33、max|corr| 0.54–0.95、max canonical 3.0–7.5、MI proxy 14–56；逐相机 CR max|corr| 高达 0.95 |
| **H_B1** 固定旋转融合 | 固定对齐 RadialK 旋转，仅优化中心/点/f/k 可保留好旋转并恢复 SBW 级中心/metric | **不支持（negative）**：旋转精确保留 0.1559°、低支持6 大幅改善至 23.17mm，但 score 51.43/mAA 34.62（−3 hits）、relRMS 0.8853% 变差，且 comp1 status=4 未过严格 gate |
| **H_B2** 联合精修 | 释放非根旋转后保持好旋转/中心盆地或回到 SBW 盆地；如实记录 | **结果 negative（但有信息量）**：严格 status=2 gate 全过，cost 低于 SBW，rotMed 0.1682°、relRMS 0.8440%、low6 26.44mm 同时改善，但 Horn A=18（−3 hits）导致 metric 未达 partial/strong 门槛 |

固定设计摘要：
- 复用 EXP-056 只读模块链（加载 EXP-048/046/045/044/041/040/039/038/037/035/034/033）；所有模块 `TMP_ROOT/TMP_DIR` 重定向到 `EXP-059_tmp/inner_tmp`。
- Part A：在 fresh SBW_det x* 处，用 `WeightedRadialModel`（sqc per-image f+k，`soft_l1 f_scale=4px`，冻结 `w_sbw`）构造 `H=J_eff^T diag(w_rob) J_eff`；点块固定正则规则（eig floor 1e-10·λmax，λmax≤1e-12 视为奇异）——实际 0 次触发；Schur 补、原始/归一化条件数、协方差 `σ²_hat S^-1`（dof 校正 IRLS 残差方差）；固定 gauge 块 + 质心去均值（recenter）gauge-covariant 块；f/k delta method；逐相机/全局耦合块归一化相关 RMS/max/canonical/MI proxy；与 EXP-049 5-seed spread、EXP-048 GT 误差、obs 和 5-seed f/k spread 的 Spearman/Pearson 相关（66 个 pair-scope 组合）。
- Part B：RadialK det 旋转来自 EXP-058 存档 JSON/CSV；逐分量 Kabsch 求 proper Q 使 `R_i^rad Q^T ≈ R_i^SBW`；hybrid RotTransfer 状态（R=aligned，C/X/k/f/obs/weights=SBW_det）；preBA 只诊断不参评；B1 `WeightedRadialModel joint=False`（仅中心/点/sqc 自由，冻结 w_sbw，`soft_l1 fs=4`、trf `x_scale='jac'`、tol 1e-7、bounds 不变、cap 4800）；B2 从 B1 终态 `joint=True` 释放非根旋转（同一 pc/weights/loss/solver/cap）。全部输出官方 metric/中心/旋转/逐相机/低支持/Horn；门槛/判据完全按预注册。

---

## 2. 基线恢复、Hessian/IRLS 权重与 Schur sanity

### 2.1 SBW_det 精确复现

| 检查 | Fresh 结果 | 存档/期望 | 差 |
|---|---|---|---:|
| S4 nfev comp0/comp1 | 150 / 1475 | 150 / 1475 | 0 |
| S4 status | 2 / 2（非 cap） | 2 / 2 | 0 |
| S4 cost comp0/comp1 | 6471.653848 / 6480.397028 | 同 | 0.0 |
| metric score/mAA/cluster/A | 57.5342 / 40.3846 / 100 / 21 | 同 | 0 |
| absMed / absRMS (mm) | 24.953 / 35.674 | 同 | 0 |
| relMed / relRMS (%) | 0.5887 / 0.8610 | 同 | 0 |
| rotMed (°) | 0.3282 | 0.3282 | 0 |
| low6 / all19 mean abs (mm) | 34.089 / 30.510 | 34.089 / 30.510 | 0 |
| submission CSV sha256 | `81271fd4…` | `81271fd4…` | 0 |
| 冻结 w_sbw 重算 vs fresh sbw_diag | max|Δα|=0, max|ΔW|=0 | — | 0 |

（逐相机 fresh vs archive 中心/旋转误差 max diff 0.0；`w_sbw` 观测数/轨迹 comp0 10097/2000、comp1 8691/2000；w 范围 [0.01775,2.0] / [0.01872,1.40595]。）

### 2.2 加权残差、soft_l1 IRLS 等效权重与解析 Hessian

- 观测残差（像素）：`r_px(x)∈R^{2m}`（每观测 x/y 两标量）；`r_eff(x)=sqrt(w_sbw)⊙r_px(x)`（与 `WeightedRadialModel.residual` 一致；实测 `max|r_eff - sqrt(w)r_px|=0`）。
- 优化目标（scipy `soft_l1`，`f_scale=4`）：`F(x)=f_scale² Σ_i (sqrt(1+z_i)-1)`，`z_i=(r_eff_i/f_scale)²`（等价 `0.5 Σ ρ(z_i)`，`ρ(z)=2(sqrt(1+z)-1)`）。
- 一阶/IRLS 权重：`ρ'(z_i)=1/sqrt(1+z_i)`；在 x* 处 `w_rob=1/sqrt(1+(r_eff/4)²)`（comp0 [0.2630,1.0000]，p1=0.790/p10=0.962/p90=0.9999；comp1 [0.2870,1.0000]，p1=0.670/p10=0.967）。
- 梯度 sanity：`g=J_eff^T(w_rob⊙r_eff)`；`||g||_inf=136.8 / 102.4`（对应 trf ftol 停止时的 optimality 量级；cost 与存档 S4 终值一致 0 差，说明 x* 即存档停机点）。
- **Gauss-Newton/IRLS 近似 Hessian**：`H = J_eff^T diag(w_rob) J_eff = J_px^T diag(w_sbw ⊗ w_rob) J_px`（省略残差二阶导与 ρ'' 曲率项的局部曲率近似，PSD by construction）。FD 方向导数校验（含 center/point/rot/intr 基方向 + 4 随机方向）max rel err **4.44e-9（comp0）/4.20e-9（comp1）**。
- 参数块（模型原 layout 经映射）：camera 参数 `[free centers, free non-root rotations(左扰动 exp(delta)R0), (s_col_i, q_col_i)]`：comp0 26+27+20=73；comp1 23+24+18=65；点 3×2000=6000；n_params 6073/6065；2m=20194/17382；dof=14121/11317。

### 2.3 3×3 点块与 Schur 补 sanity

| 量 | comp0 | comp1 |
|---|---:|---:|
| 点块 direct / regularized / singular | 2000 / 0 / 0 | 2000 / 0 / 0 |
| 点块条件数 min / median / max | 2.31 / 22.4 / 4,345 | 2.86 / 32.3 / 255 |
| `S` 重建 rel_fro / max_abs | 1.42e-15 / ~1e-7 | 1.12e-15 / ~1e-7 |
| `S` 对称不对称（对称化前） | 2.32e-16 | 1.29e-16 |
| `S` λ_min / λ_max / cond_raw | 3.3678e3 / 6.4349e8 / 1.911e5 | 8.3951e3 / 7.3834e8 / 8.795e4 |
| `S` 正定 / 逆一致性 rel_fro | True / 1.30e-12 | True / 8.38e-13 |
| `S_norm` λ_min / λ_max / cond | 1.0907e-4 / 4.7258 / 4.333e4 | 2.1995e-4 / 5.2529 / 2.388e4 |
| 块条件数（归一化）：center / rotation / intr_sqc | 195.5 / 46.0 / 47.5 | 82.2 / 500.5 / 117.0 |
| σ²_hat / σ_hat | 0.8331 / 0.9127 | 0.9874 / 0.9937 |

- `S = H_cc − Σ_k H_cp,k H_pp,k^{-1} H_pc,k` 完全按预注册；重建误差以同一逆计算，达机器精度；所有点块良态，无需正则/伪逆（记录规则但未触发，无 metric 调参）。

---

## 3. Part A：不确定性、参数耦合、特征模与相关性

（完整逐相机/耦合/模/相关表在 `EXP-059_uncertainty_*.csv` 与 `EXP-059_results.json.part_a_uncertainty`。）

### 3.1 逐相机不确定性表（19 相机；相对中心化块为主，单位 mm / ° / px）

| 相机 | c | obs | GT abs mm | GT rot ° | 5-seed spread mm | 5-seed rot ° | pred 中心 √trace mm | pred 中心 √λmax mm | pred 旋 √trace ° | pred 旋 √λmax ° | pred std f px | pred std k | CR corr max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| an001 | 0 | 1405 | 55.70 | 0.280 | 1.072 | 0.1245 | 5.117 | 4.963 | 0.0636 | 0.0556 | 2.560 | 0.00404 | 0.829 |
| an002 (root) | 0 | 1585 | 10.58 | 0.158 | 0.444 | 0.1232 | 2.867 | 2.703 | 0.0569 | 0.0518 | 2.013 | 0.00349 | — |
| an003 | 0 | 1215 | 47.62 | 0.239 | 1.236 | 0.1297 | 2.215 | 1.721 | 0.0896 | 0.0835 | 1.417 | 0.00263 | 0.759 |
| an004 | 0 | 1467 | 12.28 | 0.170 | 0.482 | 0.1363 | 1.979 | 1.751 | 0.0603 | 0.0536 | 1.548 | 0.00231 | 0.761 |
| an005 | 0 | 1448 | 10.50 | 0.348 | 0.644 | 0.1356 | 3.343 | 3.164 | 0.0708 | 0.0636 | 2.023 | 0.00280 | 0.513 |
| an006 | 0 | 1195 | 57.01 | 0.183 | 0.965 | 0.1014 | 2.862 | 2.674 | 0.0432 | 0.0339 | 2.030 | 0.00338 | 0.708 |
| an007 | 0 | 876 | 32.16 | 0.166 | 1.005 | 0.1568 | 2.878 | 2.508 | 0.0516 | 0.0427 | 1.871 | 0.00426 | 0.495 |
| **an008 T** | 0 | 496 | 6.51 | 0.197 | 2.096 | 0.1162 | 4.332 | 3.772 | 0.0668 | 0.0570 | 2.055 | 0.00539 | 0.511 |
| **an009 T** | 0 | 249 | 39.39 | 0.255 | 1.516 | 0.1148 | 5.760 | 4.793 | 0.1061 | 0.0944 | 2.258 | 0.00653 | 0.575 |
| **an010 T** | 0 | 161 | 24.15 | 0.328 | 1.791 | 0.2078 | 6.608 | 6.364 | 0.1723 | 0.1461 | 2.734 | 0.00849 | 0.803 |
| **et000 T** | 1 | 832 | 25.95 | 0.555 | 1.839 | 0.3527 | 2.528 | 1.831 | 0.0638 | 0.0545 | 2.219 | 0.00474 | 0.734 |
| et001 (root) | 1 | 1095 | 8.42 | 0.359 | 1.370 | 0.3513 | 1.810 | 1.547 | 0.0389 | 0.0324 | 2.346 | 0.00539 | — |
| et002 | 1 | 1072 | 21.21 | 0.240 | 1.929 | 0.3502 | 2.207 | 1.840 | 0.0339 | 0.0247 | 2.414 | 0.00487 | 0.861 |
| **et003 T** | 1 | 539 | 38.76 | 0.412 | 3.345 | 0.3267 | 4.932 | 4.360 | 0.0755 | 0.0599 | 2.788 | 0.00542 | 0.634 |
| **et004 T** | 1 | 709 | 69.78 | 0.396 | 3.181 | 0.3434 | 3.306 | 3.003 | 0.0574 | 0.0473 | 2.603 | 0.00395 | 0.474 |
| et005 | 1 | 1089 | 22.45 | 0.398 | 1.635 | 0.2765 | 2.317 | 2.090 | 0.0492 | 0.0402 | 2.181 | 0.00420 | 0.953 |
| et006 | 1 | 1224 | 17.79 | 0.367 | 1.122 | 0.2548 | 2.197 | 1.975 | 0.0466 | 0.0387 | 2.153 | 0.00370 | 0.747 |
| et007 | 1 | 1164 | 24.95 | 0.474 | 1.031 | 0.2569 | 2.335 | 2.110 | 0.0554 | 0.0475 | 2.372 | 0.00359 | 0.778 |
| et008 (gauge) | 1 | 967 | 54.47 | 0.667 | 1.616 | 0.2712 | 3.017 | 2.801 | 0.0844 | 0.0783 | 2.607 | 0.00582 | 0.517 |

- 注：an002/et001 为 root（中心 3 dof 与旋转 3 dof 被 gauge 固定，固定-gauge 块为 0，属 gauge 伪零，不解释为确定）；an010/et008 为 gauge 坐标相机（中心 2 自由 coords，固定轴置 0）。表中“pred 中心/旋”为 gauge-covariant 质心去均值块（跨相机可比的预注册主预测），固定-gauge 块（trace）见 CSV：如 an010 固定 8.717mm vs 相对 6.608mm，an008 6.651 vs 4.332，an009 固定 8.316 vs 相对 5.760，et007 3.528 vs 2.335。Higher uncertainty 集中在低 obs 相机（an010/009/008、et003/et004）与个别高支持但几何弱约束相机（an001/an003/et008）。
- 逐相机中心–旋转相关（CR frob RMS 0.274–0.551；max|corr| 0.474–0.953）、中心–内参（0.089–0.471）、旋转–内参（0.175–0.475）均普遍偏强；comp0 an010 CR frob 0.551，comp1 et005 max|corr| 0.953。

### 3.2 全局耦合与特征向量定位

| 分量/块对 | dims | 归一化 off-diag Frobenius RMS | max\|corr\| | max canonical | MI proxy |
|---|---|---:|---:|---:|---:|
| comp0 center–rotation | 26×27 | 0.2532 | 0.8285 | 5.85 | 54.94 |
| comp0 center–intrinsics(f,k) | 26×20 | 0.2508 | 0.7829 | 5.31 | 27.61 |
| comp0 rotation–intrinsics(f,k) | 27×20 | 0.3266 | 0.8968 | 7.53 | 14.01 |
| comp1 center–rotation | 23×24 | 0.2263 | 0.9526 | 3.81 | 56.38 |
| comp1 center–intrinsics(f,k) | 23×18 | 0.1657 | 0.5420 | 2.96 | 27.90 |
| comp1 rotation–intrinsics(f,k) | 24×18 | 0.2533 | 0.6523 | 4.89 | 27.89 |

- comp0 最弱模主要落在低支持 `another_ET` 相机的 **center z/x**（an009 0.212、an008 0.179、an010 0.155、an007 0.134、an006 0.091；type center 70.8%），伴随 an001 intr_s 与 an009 rot y；最强模由 an009/an010（合计 93.1% loading）驱动。
- comp1 最弱模是 **共享径向尺度 s_col 与 rot y 的联合弱方向**（et007/et008/et006/et005 等，intr_s 56.0% + rot 35.0%），最强模几乎全部由低支持 et003（73.7%）与 et000（23.6%）的 f/k/center/rot 联合驱动——SBW α 上采样（an009/an010 α=2、et003 1.41）虽提升其权重，但这些相机在局部几何上仍是最弱/最强约束集中点。

### 3.3 与 spread / GT 误差 / obs / 内参 spread 的相关（完整 66 行见 CSV）

pooled19（n=19）Spearman ρ (p) / Pearson r (p)：

| 预测 vs 目标 | Spearman ρ (p) | Pearson r (p) | 解释 |
|---|---:|---:|---|
| pred 中心 vs 5-seed 中心 spread (mm) | **+0.263** (0.276) | +0.333 (0.163) | 方向符合但弱；comp0 +0.636 (p=.048)、comp1 +0.617 (p=.077)；固定-gauge 块 +0.484 (p=.036) |
| pred 中心 vs 5-seed 中心 spread rel% | +0.200 (0.412) | +0.277 (0.252) | 同上 |
| pred 中心 vs GT abs 误差 (mm) | **+0.332** (0.166) | +0.218 (0.369) | comp0 −0.079 (p=.829) 无；**comp1 +0.950 (p=.0001)** 强 |
| pred 中心 vs GT rel% | +0.372 (0.117) | +0.247 (0.308) | — |
| pred 中心 vs obs 数 | **−0.511** (0.0255) | −0.675 (0.0015) | 支持（obs 越少越不确定） |
| pred 旋转 vs 5-seed 旋转 spread (°) | **−0.272** (0.260) | −0.223 (0.359) | **不支持（HA3=False）**；comp0 +0.224/comp1 −0.117 |
| pred 旋转 vs GT rot 误差 (°) | **+0.139** (0.572) | +0.099 (0.686) | pooled 弱；**comp0 +0.745 (p=.013)、comp1 +0.883 (p=.0016)** |
| pred 旋转 vs obs 数 | **−0.370** (0.119) | −0.610 (0.0056) | 支持 |
| std_f vs 5-seed f std (px) | **+0.625** (0.0043) | +0.558 (0.0131) | 支持 |
| std_k vs 5-seed k std | **+0.384** (0.104) | +0.457 (0.0491) | 方向支持、Spearman 边缘 |
| std_f vs obs 数 | −0.549 (0.0149) | −0.475 (0.0396) | 支持 |
| std_k vs obs 数 | **−0.819** (<1e-4) | −0.832 (<1e-4) | 强支持 |

- 关键知识：(1) 局部曲率高不确定相机（an010/an009/an008 等）确实对应更高的 obs 缺乏与更高 GT 中心/旋转误差（分量内尤为明显，comp1 中心/旋转 ρ 0.95/0.88）；(2) 但 **跨 5-seed 的旋转 spread 并非由 SBW_det 单点局部曲率解释（pooled 反向、分量不显著）**——结合 EXP-043/044/056/058，旋转 spread 更可能由随机子集/初始化盆地差异主导；中心 spread 在分量内有一定解释力（ρ≈0.62–0.64）但 pooled 受场景尺度/基线差异稀释；(3) 预测 f/k 不确定性与 seed f/k 变动及 obs 数强相关，支持内参局部可观测性解释。
- 符号 flags：`HA1_center_spread_positive=True, HA2_center_error_positive=True, HA3_rot_spread_positive=False, HA4_rot_error_positive=True, HA5_obs_negative=True, HA_intrinsics_seed_spread_positive=True`。

---

## 4. Part B：RadialK 旋转对齐、RotTransfer preBA、B1 固定旋转、B2 联合精修

### 4.1 GT-free 世界旋转对齐（Kabsch/chordal）

对每个分量求解 proper rotation Q 最大化 `tr(Q^T A), A=Σ_i (R_i^SBW)^T R_i^rad`，SVD `A=U S V^T`，`Q=U diag(1,1,det(UV^T)) V^T`，对齐 `R_i^aligned=R_i^rad Q^T`。合成单测恢复 Q 误差 9.01e-15°。

| 分量 | det(Q) | 正交误差 | aligned vs SBW geodesic 中位/最大 (°) | 相对旋转 `R_iR_j^T` 保持 max abs | 对齐后相对 SBW 相对旋转最大差 (°) |
|---|---:|---:|---:|---:|---:|
| comp0 | +1.000000 | 4.4e-16 | 0.1001 / 0.4857（an010） | 9.99e-16 | 0.5885 |
| comp1 | +1.000000 | 8.9e-16 | 0.3138 / 0.7499 | 8.88e-16 | 1.3800 |

- RadialK 存档旋转与 CSV 交叉核对 max abs diff 5.0e-10；对齐后 GT eval rotMed=0.1559°（与 RadialK 存档 0.155876° 差 4.7e-12°；root/world gauge 被逐场景旋转评估吸收，但 Q 本身由 GT-free Kabsch 确定并与 SBW 旋转差仅 0.1–0.75°）。`world_frame_RiTRj_diff`（gauge 依赖的 `R_i^T R_j`）数值 7.69e-4/5.78e-2 仅作记录，不用于保持性判定（正确不变量为 `R_i R_j^T`，误差 ~1e-15）。

### 4.2 RotTransfer preBA（混合初值诊断，非结果）

| comp | wObsRMS px | unwObsRMS px | unw median px | unw max px | minDepth | 非正深度 | robust cost fs4 | FD max rel | k 范围 | f/f0 范围 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| comp0 | 1.7794 | 2.1995 | 1.1162 | 66.60 | 0.6599 | 0 | 13335.378 | 4.32e-9 | [−0.01738,+0.01807] | [0.99583,1.00551] |
| comp1 | 5.3807 | 5.6692 | 3.9620 | 67.49 | 1.0062 | 0 | 90788.900 | 4.03e-9 | [−0.13127,−0.10633] | [0.94777,0.96638] |

- preBA GT eval：**57.5342%/40.3846%/100/A=21、absMed 24.953 mm、absRMS 35.674 mm、relMed 0.5887%、relRMS 0.8610%（中心/metric 与 SBW 完全同，因为 C/X 未变），rotMed 0.1559°、rotRMS 0.2793°**（R=aligned RadialK）；low6 34.089 mm。高初始 cost（尤其 comp1 90789，obs 中位 3.96 px）来自 SBW 中心与 RadialK 旋转之间的初始不一致，B1/B2 即从此状态优化。

### 4.3 B1/B2 收敛、残差、参数与门槛

| 阶段/分量 | nfev/cap | status/success | cost 前→后 | 加权 obs RMS 前→后 px | 未加权 obs RMS 前→后 px | 加权 track RMS 后 px | minDepth | k 范围 | f/f0 范围 | 旋转变化 (°) | FD max | 时间 s | gate |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|
| B1 comp0 | 581/4800 | 2/True | 13335.378→6481.468 | 1.7794→1.2270 | 2.1995→1.8960 | 1.2228 | 0.6567 | [−0.01892,+0.01785] | [0.99631,1.01083] | 固定 max 7.9e-15 | 4.74e-9 | 8.90 | comp0 pass |
| B1 comp1 | 163/4800 | **4**/True | 90788.900→6575.965 | 5.3807→1.3861 | 5.6692→2.6498 | 1.3229 | 1.0099 | [−0.13450,−0.11382] | [0.92477,0.94479] | 固定 max 2.55e-14 | 5.32e-9 | 2.73 | **comp1 fail（status=4）** |
| B2 comp0 | 323/4800 | 2/True | 6481.468→6469.222 | 1.2270→1.2256 | 1.8960→1.8964 | 1.2214 | 0.6559 | [−0.00833,+0.01806] | [0.99593,1.01229] | vs B1 med/max 0.0191/0.4274；vs SBW 0.0978/0.1100 | 4.67e-9 | 8.13 | pass |
| B2 comp1 | 110/4800 | 2/True | 6575.965→6465.560 | 1.3861→1.3754 | 2.6498→2.6428 | 1.3100 | 1.0132 | [−0.14119,−0.11016] | [0.92360,0.94693] | vs B1 med/max 0.0796/0.1984；vs SBW 0.2823/0.6502 | 3.89e-9 | 2.45 | pass |

- 两阶段所有分量：finite、深度全正、k/f 未碰界、root center=0、gauge coord err=0、root rotation 稳定 geodesic ≤2.55e-14°（相对初始固定根旋转）、正交误差 ≤6.7e-16、全部 2000 tracks/全部 obs 保留（10097/8691）、零观测相机 0、min obs/相机 161/539、pair coverage 45/45 & 36/36（lt5 3/0）与 SBW 基线相同、冻结 w_sbw 不变、clusterness 100%、CSV 校验全过；B1 旋转固定最大变化 2.55e-14°。
- **唯一 gate 失败**：B1 comp1 status=4（scipy 同时满足 ftol+xtol；success=True、nfev=163<4800 非 cap，其余全部通过）。预注册严格门槛要求 status=2，故 `gate_B1_ok=False`；不事后放宽。B2 `gate_B2_ok=True`（两分量 status=2 非 cap）。
- 注：B2 comp0/comp1 最终加权 robust cost **6469.222 / 6465.560 低于 SBW_det 的 6471.654 / 6480.397**（同一 obs/权重/模型/loss，可直接比较），表明目标函数存在更优（就 cost 而言）的邻近盆地；但 official Horn metric 反而更低（见 §4.5/§5）。

### 4.4 指标对比（GT eval-only；完整逐相机表见 JSON/CSV）

| 方法 / 状态 | score % | mAA % | cluster % | A/52 | absMed mm | absRMS mm | relMed % | relRMS % | rotMed ° | low6 mean mm | all19 mean mm | 最差中心 mm | 最差旋转 ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| SBW_det（fresh = 存档） | **57.5342** | **40.3846** | 100 | **21** | **24.953** | 35.674 | 0.5887 | 0.8610 | 0.3282 | 34.089 | 30.510 | et004 69.78 | et008 0.6673 |
| RadialK-Reinit det（EXP-058 存档） | 34.9206 | 21.1538 | 100 | 11 | 29.001 | 37.617 | 0.6594 | 0.9082 | **0.1559** | 28.585 | 33.526 | et005 61.47 | an010 0.7638 |
| RotTransfer preBA（初值诊断） | 57.5342 | 40.3846 | 100 | 21 | 24.953 | 35.674 | 0.5887 | 0.8610 | **0.1559** | 34.089 | 30.510 | et004 69.78 | an010 0.7638 |
| **B1 fixed-rotation weighted S4** | **51.4286** | **34.6154** | 100 | **18** | 27.253 | 36.820 | 0.6756 | 0.8853 | **0.1559** | **23.170** | 32.273 | et008 75.98 | an010 0.7638 |
| **B2 joint weighted S4 from B1** | **51.4286** | **34.6154** | 100 | **18** | 29.014 | **34.882** | 0.6583 | **0.8440** | **0.1682** | **26.436** | **30.474** | et004 56.63 | an010 0.4125 |
| EXP-057 Consensus-Direct-SBW det（存档） | 57.5342 | 40.3846 | 100 | 21 | 25.060 | 34.975 | 0.5686 | 0.8446 | 0.3483 | 32.176 | 30.024 | et004 66.61 | et008 0.6500 |
| EXP-051 COLMAP simple-radial 3-attempt 均值（参考） | 60.6238 | 43.5897 | 100 | 22.67 | 22.060 | 34.675 | 0.5252 | 0.8416 | 0.1508 | 30.30 | — | — | — |

相对 SBW_det 的 Δ：
- **B1**：Δscore **−6.1057 pp**、ΔmAA **−5.7692 pp**、ΔA **−3**、ΔabsMed +2.301 mm、ΔabsRMS +1.146 mm、ΔrelMed +0.0869 pp、ΔrelRMS **+0.0242 pp（变差）**、ΔrotMed **−0.1723°（ratio 0.475）**、Δlow6 **−10.919 mm（ratio 0.680）**、Δall19 +1.763 mm。
- **B2**：Δscore **−6.1057 pp**、ΔmAA **−5.7692 pp**、ΔA **−3**、ΔabsMed +4.062 mm、ΔabsRMS **−0.792 mm**、ΔrelMed +0.0696 pp、ΔrelRMS **−0.0170 pp（ratio 0.980）**、ΔrotMed **−0.1600°（ratio 0.513）**、Δlow6 **−7.653 mm（ratio 0.775）**、Δall19 **−0.036 mm**。
- 相对 RadialK det：B1/B2 metric 大幅提升（score +16.51pp、mAA +13.46pp、A +7），relRMS 更优（0.8853%/0.8440% vs 0.9082%），rotMed 基本保持（0.1559°/0.1682° vs 0.1559°），中心均值改善（all19 32.27/30.47 vs 33.53mm；low6 23.17/26.44 vs 28.59mm）。
- 相对 COLMAP EXP-051 3-attempt 均值：B2 旋转 0.1682° 接近 0.1508°（1.12×），relRMS 0.8440% 接近 0.8416%，但 metric 差 9.20/8.97 pp，低支持6 26.44 vs 30.30mm 更好，阶段/中心仍不足。

### 4.5 逐相机（19 有效相机；abs mm / rot °；T=固定低支持6 相机）

| 相机 | c | obs | T | SBW abs / rot | B1 abs / rot | B2 abs / rot | Δabs B1 | Δrot B1 | Δabs B2 | Δrot B2 | Radial abs / rot |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---|
| another_et001 | 0 | 1405 |  | 55.70 / 0.280 | 48.1 / 0.347 | 56.5 / 0.289 | −7.60 | +0.066 | +0.79 | +0.009 | 52.96 / 0.347 |
| another_et002 | 0 | 1585 |  | 10.58 / 0.158 | 6.5 / 0.230 | 9.0 / 0.168 | −4.09 | +0.072 | −1.57 | +0.010 | 7.03 / 0.230 |
| another_et003 | 0 | 1215 |  | 47.62 / 0.239 | 52.5 / 0.259 | 53.7 / 0.244 | +4.92 | +0.020 | +6.08 | +0.005 | 60.18 / 0.259 |
| another_et004 | 0 | 1467 |  | 12.28 / 0.170 | 18.7 / 0.238 | 15.9 / 0.177 | +6.45 | +0.068 | +3.65 | +0.007 | 23.88 / 0.238 |
| another_et005 | 0 | 1448 |  | 10.50 / 0.348 | 6.5 / 0.423 | 10.8 / 0.360 | −4.05 | +0.076 | +0.26 | +0.012 | 10.85 / 0.423 |
| another_et006 | 0 | 1195 |  | 57.01 / 0.183 | 55.5 / 0.259 | 51.4 / 0.202 | −1.51 | +0.076 | −5.61 | +0.019 | 47.33 / 0.259 |
| another_et007 | 0 | 876 |  | 32.16 / 0.166 | 46.3 / 0.156 | 41.6 / 0.168 | +14.11 | −0.010 | +9.48 | +0.002 | 50.84 / 0.156 |
| **an008** | 0 | 496 | T | 6.51 / 0.197 | 19.9 / 0.239 | 9.1 / 0.212 | +13.38 | +0.042 | +2.54 | +0.015 | 20.34 / 0.239 |
| **an009** | 0 | 249 | T | 39.39 / 0.255 | 27.1 / 0.406 | 30.6 / 0.278 | −12.32 | +0.151 | −8.83 | +0.023 | 23.68 / 0.406 |
| **an010** | 0 | 161 | T | 24.15 / 0.328 | 16.9 / 0.764 | 15.8 / 0.413 | −7.24 | +0.436 | −8.31 | +0.084 | 25.88 / 0.764 |
| **et000** | 1 | 832 | T | 25.95 / 0.555 | 25.4 / 0.094 | 17.5 / 0.166 | −0.58 | −0.462 | −8.42 | −0.389 | 29.00 / 0.094 |
| et001 | 1 | 1095 |  | 8.42 / 0.359 | 21.6 / 0.081 | 12.2 / 0.094 | +13.19 | −0.277 | +3.78 | −0.265 | 10.21 / 0.081 |
| et002 | 1 | 1072 |  | 21.21 / 0.240 | 27.3 / 0.121 | 33.2 / 0.089 | +6.04 | −0.120 | +11.97 | −0.151 | 52.68 / 0.121 |
| **et003** | 1 | 539 | T | 38.76 / 0.412 | 34.9 / 0.046 | 29.0 / 0.082 | −3.82 | −0.366 | −9.75 | −0.331 | 32.18 / 0.046 |
| **et004** | 1 | 709 | T | 69.78 / 0.396 | 14.8 / 0.134 | 56.6 / 0.220 | −54.94 | −0.262 | −13.15 | −0.177 | 40.43 / 0.134 |
| et005 | 1 | 1089 |  | 22.45 / 0.398 | 44.7 / 0.122 | 35.5 / 0.168 | +22.21 | −0.275 | +13.09 | −0.230 | 61.47 / 0.122 |
| et006 | 1 | 1224 |  | 17.79 / 0.367 | 29.8 / 0.084 | 24.8 / 0.142 | +11.99 | −0.283 | +7.03 | −0.224 | 25.15 / 0.084 |
| et007 | 1 | 1164 |  | 24.95 / 0.474 | 40.8 / 0.123 | 20.6 / 0.125 | +15.85 | −0.351 | −4.40 | −0.349 | 16.07 / 0.123 |
| et008 | 1 | 967 |  | 54.47 / 0.667 | 76.0 / 0.151 | 55.2 / 0.117 | +21.51 | −0.516 | +0.69 | −0.551 | 46.83 / 0.151 |

- 逐相机改善计数（vs SBW）：preBA 中心 0/19、旋转 10/19；B1 中心 **9/19**、旋转 10/19（B1 comp0 旋转误差=RadialK，但 an001–an010 中部分比 SBW 差）；B2 中心 **8/19**、旋转 **9/19**（B2 vs RadialK 中心 11/19、旋转 11/19 改善）。B2 低支持6 全面改善（an009 −8.8、an010 −8.3、et000 −8.4、et003 −9.8、et004 −13.2；an008 +2.5mm 略差），同时低支持旋转多数改善；高支持 an003/an007/et002/et005 变差抵消整体 > absMed。
- 分组均值：low6 B1 **23.170**、B2 **26.436** vs SBW 34.089（ratio 0.680/0.775），非低支持与全体见 JSON；B1 最差中心 et008 75.98mm、B2 et004 56.63mm；最差旋转 B1 an010 0.764°（同 RadialK），B2 an010 0.413°（均差于 SBW 最差 et008 0.667°? B2 0.413 < 0.667 更好）。

---

## 5. Horn 诊断（EXP-047 口径，GT 仅评估）

每场景阈值命中（阈值 0.002/0.005/0.008/0.01/0.02/0.04 m；beyond 阈值 0.008/0.01/0.02/0.04，`to_dec=3`；1 个 beyond hit=1/52=1.9231 pp）：

| 状态 | ET hits | ET beyond | another_ET hits | another_ET beyond | A/52 | ΔA vs SBW |
|---|---|---:|---|---:|---:|---:|
| SBW_det fresh | 3/4/5/5/6/8 | 12 | 1/4/4/4/5/8 | 9 | 21 | 0 |
| preBA | 3/4/5/5/6/8 | 12 | 1/4/4/4/5/8 | 9 | 21 | 0（中心未变） |
| RadialK 存档 | 2/3/3/3/4/6 | 4 | 3/3/3/4/5/7 | 7 | 11 | −10 |
| **B1** | 1/3/4/4/6/7 | 9 | 3/3/4/4/5/8 | 9 | 18 | **−3** |
| **B2** | 3/3/4/4/5/7 | 8 | 3/4/4/4/6/8 | 10 | 18 | **−3** |

- B1 −3 全部来自 ET beyond：0.008 5→4、0.01 5→4、0.02 6→6、0.04 8→7；another_ET beyond 不变 9（非 beyond 0.002 1→3、0.005 4→3）。B2 变化方向重排：ET beyond 12→8（0.008 5→4、0.01 5→4、0.02 6→5、0.04 8→7，−4），another_ET beyond 9→10（0.02 5→6，+1），净 −3；非 beyond another_ET 0.002 1→3、0.005 4→4。
- 按 EXP-047：单阈值/Horn 三元组切换可在位姿微扰下翻转，±1 hit 不单独当作几何变化证据。B1 的 −3 hit 与连续 relRMS/absRMS 变差方向一致（relRMS 0.8610→0.8853%）；B2 的 −3 hit 伴随连续 relRMS 改善（0.8610→0.8440%）与 absMed 变差（24.95→29.01mm），是 Horn 离散命中与连续中心 RMS 背离的又一例。本次仅记录每场景阈值 hits 与 ΔA，未重算 Horn 残差/交叉相机事件。

---

## 6. 预注册判据核对与结论

### 6.1 Part A

| 判据 | 要求 | 结果 | 判定 |
|---|---|---|---|
| 静态/RA-TA-pools/SBW 复现 | sanity、RA/TA/pools、SBW fresh nfev/status/cost/metric/CSV sha 全过 | 全部通过（差 0） | ✅ |
| Hessian sanity（两分量） | FD≤5e-8、robust cost 匹配≤1e-5、H 对称≤1e-12、点块处理、S 重建≤1e-8、S 对称 PD、逆一致性≤1e-8、无失败 flag | FD 4.44e-9/4.20e-9、cost diff 0、H asym 1.2e-16/1.0e-16、0 正则/奇异、重建 1.42e-15/1.12e-15、PD、逆 1.30e-12/8.38e-13 | ✅ |
| 输出完整 | 完整逐相机/块/模/耦合/相关表与 CSV | 19 相机×2、63 耦合行、4 模、66 相关行、5 CSV | ✅ |
| **`diagnostic_complete`** | 以上全部 | **True** | ✅ |
| 符号预测（描述性，不参与完成门槛） | HA1–HA5、HA_intr | HA1/HA2/HA4/HA5/HA_intr True；**HA3 False**（旋转 spread 不相关）；如实报告 | 记录 |

### 6.2 Part B

| 判据 | 要求 | B1 | B2 |
|---|---|---|---|
| Gate | 两分量 success=True、status=2、nfev<4800 非 cap、FD≤5e-8、clusterness 100%、tracks/obs 保留、pair coverage、权重/深度/gauge/边界/CSV 全过；B1 旋转固定 | **False**：comp0 全过；comp1 仅 status=4（ftol+xtol，success=True、163<4800、其余全过） | **True**：comp0 323/status2、comp1 110/status2，全部检查通过 |
| 强正门槛 | score≥57.5342 & mAA≥40.3846 & rotMed≤0.20 & relRMS≤0.8610 & gate | False（score 51.4286、mAA 34.6154、relRMS 0.8853；rotMed 0.1559 与 gate 亦失败） | False（rotMed 0.1682≤0.20、relRMS 0.8440≤0.8610、gate 过，但 score 51.4286<57.5342、mAA 34.6154<40.3846） |
| 部分正门槛 | gate 过 & 非强正 & rotMed≤0.25 & [(score≥55 & mAA≥38 & relRMS≤0.90) 或 (score≥57.5342 & mAA≥40.3846 & relRMS≤0.8610)] | False（gate 失败；且 score 51.43<55、mAA 34.62<38） | False（gate 过、rotMed 0.1682≤0.25，但 score 51.4286<55、mAA 34.6154<38，分支 a 失败；分支 b 失败） |
| 负 | 其余 | **negative** | **negative** |
| **总算法探针 verdict** | 任一强正→strong；任一 else 部分正→partial；否则 negative | **`algorithm_probe_verdict = negative`**（B1=negative，B2=negative） | — |
| **联合判定** | Part A/Part B 分别报告 | `diagnostic_complete=True; algorithm_probe_verdict=negative` | — |

- 未调整任何阈值/权重/正则/对齐/初始化/cap/判据，未删观测/track；预注册 sha 起止一致（`3ae091f2…`）。
- **最佳配置**：按冻结规则，算法探针 negative，**保留 EXP-048/049 SBW-2000 为推荐确定性主候选**（score/mAA 57.5342/40.3846/100、A=21、relRMS 0.8610%、rotMed 0.3282°）。B2 是唯一 gate 全过且同时实现 rotMed 0.1682°（接近 RadialK/COLMAP）与 relRMS 0.8440%（优于 SBW）、低支持6 26.44mm（ratio 0.775）、all19 30.47mm 的合法解，但 official metric A=18（−3 hits）不达门槛，不能按预注册推荐为主候选；作为重要诊断结果保留。

---

## 7. 讨论、机理与局限

1. **局部可观测性结论**：在 SBW_det 处所有 3×3 点块良态，S 正定且重建精确；全局最弱方向不是单一点退化，而是**多相机中心（comp0 低支持 another_ET 的 center z/x）**或**共享径向尺度 s_col + 多相机 rot y（comp1）**的联合弱模；最强方向高度集中在低支持相机（comp0 an009/an010 合计 93%、comp1 et003+et000 91%）。这说明低支持相机同时是最弱模与最强模的集中点：其大权重 α 使其主导某些刚性组合，但独立可观测性仍差（pred 中心/旋转/内参不确定性与 obs 数显著负相关）。
2. **强耦合是真实存在的**：S^-1 的全局与逐相机块相关/MI 均显示 center–rotation（max canonical 3.8–5.8、max|corr| 0.83–0.95）、center–intr（max canonical 3.0–5.3）、rotation–intr（max canonical 4.9–7.5）强耦合。固定旋转会迫使中心/内参沿着与旋转耦合的方向重调（B1 中 comp0/comp1 中心相对 SBW 位移最大 9.5/12.7 mm，k/f 也漂移），这解释了“旋转–中心解耦”并非简单冻结旋转即可同时保住好中心和好旋转。
3. **预测不确定性 vs spread/误差**：局部曲率能解释部分中心误差/不确定性、obs 支持与内参 spread（comp1 中心–GT abs ρ=0.950、旋转–GT rot ρ=0.883、std_f–seed f std ρ=0.625、std_k–obs ρ=−0.819），但**不能解释 5-seed 旋转 spread（HA3=False）**，中心 spread 也只分量内中等相关（ρ≈0.62–0.64）。这与 EXP-044/056/058 的“跨 seed spread 主要来自随机子集与多盆地/初始化，而非单点局部曲率”一致。固定-gauge 中心块与相对中心化块在 pooled 相关上有差异（0.484 vs 0.263），提醒 root/gauge 块零值会影响跨相机比较；主预测采用相对中心化块是必要的。
4. **B1/B2 的机理含义**：
   - B1（旋转固定为 RadialK 对齐）快速把 cost 压到 6481/6576（仍高于 SBW 6472/6480），保留好旋转 0.1559°、大幅压低低支持6 到 23.17mm（et004 69.8→14.8mm、an009/010 改善、et003/et000 改善），但非低支持相机（et005/et008/et007/et006/et001 等）中心变差，整体 relRMS 0.8853%、score 51.43 退化；说明“固定好旋转”本身会把中心/内参拉向与 SBW 不同的折中，不能保留 SBW metric。
   - B2 释放旋转后，只做了中位 0.019°/0.080° 的旋转微调（相对 SBW 仍保持 0.098°/0.282° 差异），却使 cost 降到 **6469.2/6465.6，低于 SBW_det 目标值**，同时得到 rotMed 0.1682°、relRMS 0.8440%、low6 26.44mm、all19 30.47mm、absRMS 34.88mm（均优于或接近 SBW）；但 Horn metric A=18（ET −4、another_ET +1）与 absMed 29.01mm 变差。即同一冻结目标/权重下确有“旋转更好、连续 RMS 更好、但 Horn 离散命中更差”的合法局部最优，且它的加权 robust cost 比 SBW_det 更低——**BA 目标与 Horn 度量/中位中心并不一致，且目标非凸多盆地**。
   - 因此，“旋转–中心解耦融合”在连续指标上部分可行（B2），但按预注册 strong/partial 门槛（要求 metric 不劣/不严重退化）仍为负；B2 的 3-hit 下降不能仅按边界噪声忽略（它改变了 official metric），但也不能解读为中心 RMS 全面变差（relRMS/absRMS/低支持/最差都改善，absMed 与部分相机变差）。按 EXP-047：Horn ±hits 是多阈值/三元组/相机集合变化的净结果；本次未做三元组/交叉相机分解，后续如需解释 B2 的 −3 hits 应做交叉相机与反事实分析。
5. **局限**：仅 ETs 单数据集（19 有效相机、2 分量）；Part A 是单点高斯-牛顿/IRLS 近似曲率（非精确 Hessian；软 L1 的 ρ'' 与残差二阶项省略；σ²_hat 为 IRLS dof 校正），相关性样本 n=19 检验力有限、仅统计不因果；spread 基于 5 个 SBW seeds 的 GT-free 对齐；B1/B2 为单次确定性初值（只考虑 RadialK det 旋转与 SBW_det 中心/权重，无多 seed/多对齐/权重重估/轨迹增删），B1 comp1 status=4 说明严格 status=2 门槛对快速收敛情形敏感但仍按预注册判失败；B2 的 Horn −3 未做三元组级归因；preBA 仅诊断。
6. **下一方向（未实现，供讨论）**：若要在保留 B2 好旋转/低 relRMS/低支持改善的同时恢复 Horn 命中，需针对 Horn 度量的离散多阈值/三元组或中心中位误差设计目标/选择（例如多盆地候选选择或多目标融合），而不是单一加权重投影 cost；也可检验其他 seed/对齐的 RadialK 旋转传输是否稳定落在同一 B2 盆地（需另行预注册多 seed 实验）。

---

## 8. 资源、清理、完整性与异常披露

- **耗时**：总 wall **76.60 s（1.28 min）**（UTC 05:59:28Z→06:00:44Z）：static sanity 0.181 s；SBW prepare S1–S3 14.417 s；SBW S4 branch 36.361 s（comp0 3.847 s、comp1 32.514 s）；SBW eval 0.121 s；Part A Hessian/Schur 0.263 s；Part A correlations 0.016 s；Part B alignment+preBA 0.196 s；B1 total 11.764 s（solve 11.627 s）；B2 total 10.719 s（solve 10.578 s）；analysis/write outputs <0.01 s；cleanup 0.0004 s。
- **资源**：进程 CPU 均值 **100.13%** / 峰值 **129.0%**（4 线程内）；系统 CPU 均值 10.33% / 峰值 36.7%；RSS 均值 180.80 MB / 峰值 198.13 MB（Peak WSet 198.63 MB）；CPU user 64.94 s + sys 11.89 s；纯 CPU、无 GPU。
- **清理**：脚本清理 `work/experiments/EXP-059_tmp/inner_tmp/{gt_ETs.csv, th_ETs.csv}`（2 文件 5,559 B）并删除 `EXP-059_tmp`（`tmp_root_removed=True`）；运行后人工确认无 `EXP-059_tmp` 残留、无 `__pycache__` 残留。
- **完整性**：受保护目标（`work/featureout`、`data`、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/INITIAL_REVIEW.md`、`EXPERIMENT_SESSION.md`、`EXPERIMENT_LOG.md`，脚本运行时未改）+ 只读 EXP-033–058 全部产物 + EXP-059 预注册/脚本共 **462 文件** 运行前后 size/mtime_ns/sha256 全部一致（`all_unchanged=True`，added/removed/changed 均为空）；`EXPERIMENT_LOG.md` 由本会话在脚本结束后仅追加 EXP-059 一行。未提交 Kaggle，未改核心代码/源数据/受保护文件。
- **异常/失败尝试披露**：
  1. 首次运行（UTC 05:52:38Z 启动）在 Part A 已算完 Hessian/Schur、进入相关分析时因脚本变量名不一致 `KeyError: 'gt_rot_err_deg'`（uncertainty 行键为 `gt_rot_deg`，预注册 pair 写 `gt_rot_err_deg`）中止，未写结果 JSON/未运行 Part B；修正为显式别名映射后重跑（未改预注册/判据）。
  2. 第二次运行（05:53:46Z 启动）在 B1 求解/评估完成、组装 gate 时因 `b1_recs` 键为 `"comp0"/"comp1"` 而 gate 用整数索引 `KeyError: 0` 中止，未写结果；修正键访问后重跑（未改 gate 规则，仍严格检查 status==2）。
  3. 第三次运行（05:55:12Z 启动，76.53 s）完成全部计算，但发现对齐诊断字段 `relative_rotation_preservation_max_abs` 原先用 `R_i^T R_j`（受世界旋转 Q 相似变换影响、非 gauge 不变量）而非正确相对旋转不变量 `R_i R_j^T`；修正该诊断公式（添加 `relative_rotation_preservation_RiRjT_max_abs` 与旧 gauge-dependent 字段作披露；数值：comp0/comp1 max abs 9.99e-16/8.88e-16），并补充 `uncertainty_tables` 元信息后重跑。
  4. **最终干净运行**为第四次（UTC 05:59:28Z→06:00:44Z，76.60 s），本报告与所有产物/哈希均来自该次运行；预注册文件 sha 起止始终一致 `3ae091f2…`，未因结果调整任何规则/阈值/权重/正则/对齐/初值/cap。前三次失败/中间运行均未改预注册与受保护文件，且未留下 `EXP-059_tmp`。
- **产出文件 sha256**（`work/experiments/`）：
  - `EXP-059_preregistration.json` `3ae091f28219e5078f67404b120d5c84629fe235632aeae6d8e42cacd912892c`
  - `EXP-059_ba_uncertainty_decoupling.py` `f145ca04707f192fdd271b1fa669c9ca05f32d0b129cfd1958c3d585f98bb23e`
  - `EXP-059_results.json` `c0494ae9c282751c1a4b5b818775424891305e4907e00605a2c5c70ed0a942ec`
  - `EXP-059_analysis.log` `c0d75d88e2406c32278132e7fd2d3b7380fd4edf7aad7fb48df4b094ac8cfb2a`
  - `EXP-059_runs_summary.csv` `ca0c7a174a2a7ed35783fef86fcffe2d320369519bb1548d3bea5b5dde34bbe8`
  - `EXP-059_uncertainty_per_camera.csv` `82608cb0b4e5c87d8181c92223068a8609ed112178c8a23369b44b9712839d4f`（19 行）
  - `EXP-059_uncertainty_components.csv` `0a4a1cc7c02426242497973a9ec3735a708a4efffc123c98b025e78f98ad0e38`（2 行）
  - `EXP-059_uncertainty_coupling_global.csv` `c60b05ced5298d5297097711a445a84e08c09f6ef91b0d4b22a3c7719d58eefb`（63 行）
  - `EXP-059_uncertainty_eigenmodes.csv` `2377f6522541dd6e5b55650e8798b53793412ba0861327e717b4fdfc5689e9a5`（4 行）
  - `EXP-059_uncertainty_correlations.csv` `64b602c6ad4314e6287ff92ed0febdbe77996201d9103280c7d4f15ed7211286`（66 行）
  - `EXP-059_submission_SBW_det_repro.csv` `81271fd4a5b0bb8fa3ce8eb3bda5b97fa109f95d92f44d0bd01bb07fb6efbd33`（22 行）
  - `EXP-059_submission_RotTransfer_preBA.csv` `31dd75fa772c3a2158df88f589e63d843b0dbaeefb894000ffb41d8d17353b8f`（22 行）
  - `EXP-059_submission_B1_fixedR.csv` `c5b29b7e7b6c681d8f6bb6376792193bd30b4f4b2c1fdb4aeb6ceb54971908d2`（22 行）
  - `EXP-059_submission_B2_jointR.csv` `8a295d7644e00ad95b4c00390caf87737fdfca31aacd3bf58b6bb10e8f9f3c19`（22 行）
  - 本报告 `EXP-059_report.md`
  - `learning/experiments/EXPERIMENT_LOG.md`（追加 EXP-059 一行）
