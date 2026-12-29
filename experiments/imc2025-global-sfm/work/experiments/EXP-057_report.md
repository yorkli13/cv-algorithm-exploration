# EXP-057 报告：Consensus-Direct-SBW —— 5-seed GT-free 共识初值直接进入 SBW 加权 S4 联合精修（跳过 S1–S3，ETs）

- 状态：**已完成，结果待讲解**（`overall_verdict = partial_positive`；按预注册规则推荐主候选仍为 **EXP-048/049 SBW-2000**）
- 日期：2026-12-25（最终干净运行 UTC `2026-12-25T09:50:42Z` → `2026-12-25T09:51:49Z`）
- 数据：ETs（22 图；2 个 GT-free 分量：comp0 `another_ET` 10 图、comp1 `ET` 9 图；3 张离群图无位姿；19 有效 GT 相机）
- 运行环境：纯 CPU 4 线程（`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`、`cv2.setNumThreads(4)`）；无 GPU、无外部权重、无 Kaggle 提交
- 预注册：`work/experiments/EXP-057_preregistration.json`（20,038 B；sha256 `53a7ce4457b4467585a98933ef2531abf04c4fc262b8721fd513a64efdcbf1d0`；在任何 EXP-057 BA/metric 计算前写入并冻结，运行起止一致，未事后修改）
- 脚本：`work/experiments/EXP-057_consensus_direct_sbw.py`（123,960 B；sha256 `7d5a581c7e09d2c1384d5f5beb9bdf17332a27ea61575011a386cce973c2abc0`，最终干净运行起止一致）
- 产物：`EXP-057_results.json`（1,099,107 B；sha256 `473dc27ed2dd7ddbf9d3831a96bd2615cfe1b851e06fac8b39e5ce4f50644de8`）、`EXP-057_analysis.log`（15,768 B；sha256 `c88e691566d30ff3f4e234be49dbbc453c408082bec419a2a2ae3f957e5ec1a6`）、`EXP-057_runs_summary.csv`（3,924 B；2 行；sha256 `6e2e1607e209962391029e5e0604d613d01498f0cc958c17a6bd2c5ec9090407`）、提交 CSV 3 个、本报告
- 总 wall：**67.18 s（1.12 min，优于 4–7 min 目标）**；进程 CPU 均值 99.50% / 峰值 129.0%；系统 CPU 均值 10.58% / 峰值 26.8%；RSS 均值 162.66 MB / 峰值 177.18 MB（Peak WSet 177.87 MB）；CPU user 61.42 s + sys 5.55 s
- GT 使用：GT labels/thresholds 仅用于官方 `third_party/metric.py` 评分、连续中心/旋转评估、逐相机/低支持/最差/Horn 诊断与判据计算；**5-seed 对齐、共识中心/旋转/内参、gauge、初值点/fallback、初始 V2/SBW 权重与 α、直接 S4、停止全部 GT-free**，GT 未参与任何选解/选初值/调参。

---

## 0. 核心结论

1. **基线、存档、共识初值复现全部通过（差 0）**：
   - 静态 sanity（orientation / pycolmap `SIMPLE_RADIAL` 公式 max diff 5.68e-14 px / 合成 radial BA / pinhole 等价）、RA/TA/pools 复现（RA 中位 1.4810°、keep_edges=57）全过。
   - 新选择 det + 5 seeds（101/202/303/404/505）共 12/12 分量与 EXP-048/049 存档 tracks/obs/sha16 完全一致（det 2000 tracks/10097 obs 与 2000/8691 obs）。
   - 11 个存档 CSV（C1 det、SBW det + 5 seeds、EXP-056 preBA、EXP-056 ConsensusInit、EXP-056 LOO drop404/drop505）sha256、格式、官方 metric/逐场景 hits、中心/旋转重算全部通过（差 0 / <1e-4°）。
   - fresh SBW_det 复现与 EXP-048 存档逐项一致：S4 nfev 150/1475、status 2/2、score 57.5342/mAA 40.3846/A=21、relRMS 0.8610%、rotMed 0.3282°，提交 CSV sha256 与存档相同（`81271fd4…`）。
   - 5-seed 共识构造与 EXP-056 完全一致（comp0 中心差 median/max 1.398/2.066 mm、旋转差 0.1303/0.1459°；comp1 2.016/4.245 mm、0.2741/0.3116°）；共识初值（gauge 归一化 + X_det/comp1 DLT fallback）与 EXP-056 存档初值逐项差 **0**（obs median/RMS/max、minDepth、r0_sq、x0 边界 margin、shift/s_g、fallback 计数），preBA GT 评估与 EXP-056 存档差 0，preBA 提交 CSV sha256 相同（`d144bb8f…`）：**51.4286/34.6154/100、A=18、absMed 23.246 mm、absRMS 31.565 mm、relMed 0.5923%、relRMS 0.7685%、rotMed 0.3782°、低支持6 26.795 mm、全体19 27.692 mm**。

2. **稳定 gauge 检查修复并透明记录旧方法伪影**：
   - 初值（root R 对 raw 共识 R）：两分量矩阵 max abs 差均为 0；稳定 geodesic 0.0°；旧 trace→arccos 读数 comp0 0.0°、comp1 **1.708e-6°**（矩阵完全相同，纯浮点 arccos 量化伪影）。
   - 直接 S4 终态（相对初值 root R）：comp0/comp1 root 中心 max abs=0、gauge 坐标误差=0；root 旋转矩阵 max abs 差 **5.26e-16 / 4.44e-16**；稳定 geodesic **1.96e-14° / 2.20e-14°**（≤1e-9° 通过）；旧 trace 公式读 **1.207e-6° / 1.708e-6°**（若沿用会被误判 `gauge_ok=False`）。按预注册，稳定几何检查决定 gate（`gauge_ok_stable=True`），旧 flag 记录为 `gauge_ok_legacy_trace=False`（两分量均因 trace 伪影为 False）。
   - 因此本次两分量 `ok_ba_converged_stable=True`、`strict_converged_all_stages_stable=True`；继承的 `ok_ba_converged_legacy=False` 仅为 trace 伪影，如实披露。

3. **初值参数映射 / 深度 / 边界 / FD 全通过**：
   - sqc 映射 `s=f/f0, q=s*k, s_col=s+q*r0_sq, q_col=q` 往返误差 ≤1.39e-17；x0 有限且在既有 bounds 内（s_col∈[0.55,1.45]、q_col∈[-0.4,0.4]；comp0 margin 0.3992/0.3883，comp1 0.2642/0.4898）；两分量初值深度全正（minDepth 0.6602 / 1.0037，非正 0）；comp1 按冻结阈值触发 DLT fallback（`median_gt_3.0`，全观测 DLT 1982 条 + 2-view pair 修复 18 条，仍不合法 0）。
   - 初值解析 Jacobian FD：未加权 max_rel **4.89e-9 / 3.79e-9**，加权（初始 SBW 权重）**4.11e-9 / 3.79e-9**，均 ≤5e-8 全过；直接 S4 阶段 FD **4.11e-9 / 3.79e-9**。

4. **初始化状态固定权重（GT-free，优化前一次计算）**：
   - 初值残差：comp0 obs median 1.5267 px / RMS 2.3795 px / p90 2.5211 / max 66.75 px，>4px 187、>8px 44（0.436%）、>16px 24；comp1 median 0.4707 / RMS 4.6604 / p90 1.6076 / max 198.79 px，>4px 234、>8px 84（0.967%）、>16px 32。
   - V2 基础权重（8px / scale4 / floor .02 / 每图≥0.80 / 每 track≥2 active）：comp0 loss 0.2684%、>8px 44、w<0.5 28、w<0.1 18、floor 4、**base guard 绑定 0、track floor 0、min base frac 0.99443、base track active min 2**；comp1 loss 0.5083%、>8px 84、w<0.5 45、w<0.1 23、floor 16、**base guard 绑定 0、track floor 1、min base frac 0.98853、base track active min 2**。
   - SBW α：comp0 raw [0.8722, 2.7309] → clip [0.8722, 2.0000]（mean 1.2344；5 升 5 降；上限 clip 2 次 `an009/an010`，下限 0），n_ref 1200.73，W 10069.9→10333.0；comp1 raw/clip [0.9366, 1.4077]（mean 1.0789；4 升 4 降 1 平；0 clip），n_ref 1068.16，W 8646.8→9054.1。
   - 缩放权重范围 [0.0174, 2.0000] / [0.0187, 1.4077]（有限正，∈[0.01,2]）；min scaled frac 0.86852 / 0.93178（≥0.40）；base track active min 2/2；scaled 正权重每 track min 4/3；**缩放后 `w'≥0.5` active 最小值 comp0=2（0 条 track<2）、comp1=1（1 条 track<2）**，与 EXP-048 已披露的 α<1 降权副作用一致，不影响预注册覆盖判据。
   - **权重与 SBW_det S3 权重几乎相同**：α 相对 SBW_det（S3 残差计算）max |Δα| 仅 **0.0003 / 0.0018**、mean 0.0001/0.0010；W_base 10069.9 vs 10070.2、8646.8 vs 8635.6；即本次直接 S4 与 SBW_det S4 的权重向量几乎等价，差异主要来自**初始化/优化路径**而非权重。

5. **直接加权 S4（跳过 S1–S3）收敛/覆盖/门控全过**：
   - 两分量单阶段直接 S4：comp0 **nfev 280/4800、status=2、success=True、非 cap**；comp1 **449/4800、status=2、success=True、非 cap**。加权目标 cost 16161.19→6323.14（comp0）、7365.41→6748.94（comp1）；加权 obs RMS 1.8769→1.2003 px / 1.5048→1.4503 px，加权 track RMS 1.8734→1.1905 / 1.4718→1.4078 px；未加权 obs median 1.5267→0.6098 / 0.4707→0.4235 px，未加权 obs RMS 2.3795→1.9200 / 4.6604→4.0069 px，track RMS 2.3755→1.9244 / 4.9018→4.0295 px；终态 max 残差 65.94 / 155.33 px（comp1 继承 DLT 重尾）。
   - 终态 minDepth **0.6594 / 1.0064**（全正）；k∈[−0.01523,+0.01809] / [−0.13094,−0.10688]，f/f0∈[0.99558,1.00648] / [0.94697,0.96538]，无碰界（k/f bound hits 0）；稳定 gauge 全过；FD 全过（max 4.11e-9 / 3.79e-9）；`M48.gate_sbw_048.run_gate_ok=True`（稳定 gauge override）、pair_cov passed=True、CSV 格式通过、clusterness=100%。
   - 覆盖：每分量 **2000/2000 tracks、10097/10097 obs（comp0）、8691/8691 obs（comp1）全保留**；零观测相机 0；min obs/相机 161 / 539；pair 覆盖 **45/45 & 36/36**（不降、与基线相同）；每图 obs 与基线完全相等；所有 camera/track 未增删。
   - 位姿移动：相对初值 comp0 中心位移 max 4.405 mm、非 root 旋转变化 median 0.0296°；comp1 中心位移 max 5.318 mm、旋转 median 0.0812°。

6. **主结果：metric 与 SBW_det 完全持平，连续中心 relRMS 改善，但旋转仍略差；相对 EXP-056 全阶段 BA 则 metric +1 hit、中心明显改善**：
   - **Consensus_Direct_SBW 最终**：**score 57.5342% / mAA 40.3846% / clusterness 100% / A=21/52**；absMed **25.060 mm**、absRMS **34.975 mm**、relMed **0.5686%**、relRMS **0.8446%**、rotMed **0.3483°**（rotRMS 0.3501°）；低支持6 均值 **32.176 mm**、全体19 均值 **30.024 mm**；最差中心 `et004` **66.61 mm**、最差旋转 `et008` **0.6500°**；提交 CSV sha256 `001600bd…`。
   - **相对 SBW_det 存档（57.5342/40.3846/100、A=21、relRMS 0.8610%、rotMed 0.3282°）**：Δscore **0.0000 pp**、ΔmAA **0.0000 pp**（ΔA=0）、ΔrelRMS **−0.0164 pp（改善，0.8446 vs 0.8610%）**、ΔabsRMS **−0.699 mm（改善）**、ΔrelMed **−0.0201 pp（改善）**、ΔabsMed **+0.107 mm（略差）**、ΔrotMed **+0.0202°（略差，0.3483 vs 0.3282°）**；低支持6 ratio **0.9439**（−1.913 mm，5/6 相机改善，仅 `an008` 8.05 vs 6.51 mm 变差）、全体19 ratio **0.9841**（−0.485 mm）；最差中心 `et004` 69.78→66.61 mm（改善）、最差旋转 `et008` 0.6673→0.6500°（改善）；逐相机中心 8/19 改善、旋转 12/19 改善。
   - **相对共识初值 preBA（relRMS 0.7685%、rotMed 0.3782°、low6 26.795 mm、all19 27.692 mm）**：relRMS **0.7685→0.8446%（+0.0761 pp，未保留全部初值中心优势）**，但仍优于 SBW_det 0.8610%；absMed 23.246→25.060 mm、absRMS 31.565→34.975 mm；rotMed **0.3782→0.3483°（−0.0299°，16/19 相机改善）**，但仍差于 SBW_det 0.3282°；低支持6 **26.795→32.176 mm（+5.381 mm，仍优于 SBW_det 34.089 mm）**；全体19 27.692→30.024 mm（仍优于 SBW_det 30.510 mm）。**跳过 S1–S3 只保留了 preBA 相对 SBW_det 约 18% 的 relRMS 优势（0.0164/0.0926 pp）**。
   - **相对 EXP-056 全阶段 BA（55.5556/38.4615/100、A=20、relRMS 0.8896%、rotMed 0.3376°、low6 32.647 mm）**：Δscore **+1.9787 pp**、ΔmAA **+1.9231 pp（+1 hit）**、ΔrelRMS **−0.0450 pp**、ΔabsRMS **−1.718 mm**、ΔrelMed −0.0008 pp、ΔabsMed −0.036 mm、**ΔrotMed +0.0107°（略差）**；低支持6 32.176 vs 32.647 mm（−0.471 mm）、全体19 30.024 vs 31.118 mm（−1.094 mm）；最差中心 et004 66.61 vs 68.28 mm（改善），最差旋转 et008 0.6500 vs 0.6171°（略差）。**“跳过 S1–S3”效应 = direct − EXP-056：metric +1 hit、中心 relRMS −0.045 pp、旋转略差 +0.011°**；说明 S1–S3 未加权阶段确为 EXP-056 中心优势流失的重要来源，但不是唯一来源（直接加权 S4 仍从初值损失 0.0761 pp relRMS、旋转仅部分恢复）。
   - **相对 COLMAP simple-radial**：距历史 61.94/44.87 差 4.41/4.49 pp；距 EXP-051 3-attempt 均值 60.62/43.59 差 3.09/3.21 pp；rotMed 0.3483° vs 0.1508°（2.31×）。

7. **Horn 诊断（EXP-047 口径）**：
   - **Direct vs SBW_det：净 ΔA=0**，ET/another_ET 所有 beyond 阈值（0.008/0.01/0.02/0.04 m）hits 完全相同，**beyond 阈值交叉相机 0 个**；仅 non-beyond `another_ET` 0.002 m hits 1→3，以及 ET 0.005、another_ET 0.002/0.01/0.02/0.04 的最佳三元组切换（如 another_ET 0.04：B `an006/an002/an010` → A `an004/an008/an001`），但阈值内相机集合净不变。metric 持平与连续 relRMS 改善、rotMed 略差的混合方向一致，不把三元组切换过度解释为几何改善。
   - **Direct vs EXP-056 全阶段 BA：净 ΔA=+1**，全部来自 `another_ET` 0.04 m 阈值 hits **7→8**（ET 不变）；三元组 B `an002/an008/an005` → A `an004/an008/an001`；交叉相机 `an001` out(B)→in(A)：Horn 残差 59.09→37.65 mm，GT abs 65.85→55.80 mm（改善）、GT rot 0.3547→0.2811°（改善）。连续指标同向支持：another_ET relRMS 0.9499→0.8766%、ET 0.8174→0.8076% 均改善；+1 hit 与连续中心改善一致，但仍是单 hit（1.9231 pp）边界/三元组事件，不作为独立强证据。
   - **preBA vs SBW_det：净 ΔA=−3**（ET 0.008/0.02 等阈值、another_ET 0.002/0.005/0.008/0.02 等多阈值变化；beyond hits 合计 ET 12→9、another_ET 9→10 净 −3），而 preBA relRMS 0.7685% 显著优于 SBW_det 0.8610%，再次印证 Horn 离散命中与连续中心误差可不一致。

8. **预注册判定：`overall_verdict = partial_positive`（部分正）**。`sanity_alignment_init_ok=True`、`run_gate_main=True`（稳定 gauge、收敛、FD、覆盖、pair、CSV、clusterness 全过）；`strong_a=False`（score/mAA 未严格 > 基线）、`strong_b=False`（rotMed 0.3483° 未 < 0.3282°，尽管 relRMS 0.8446% < 0.8610%）；`negative=False`（无 gate/sanity 失败；无 1-hit 下降；relRMS 未明显变差；rotMed 未明显变差且 metric 不劣）；`partial_positive=True`（metric 不劣且 relRMS 严格改善）。按冻结规则，**推荐确定性主候选仍为 EXP-048/049 SBW-2000**（57.5342/40.3846/100、relRMS 0.8610%、rotMed 0.3282°）；Consensus-Direct-SBW 为 partial-positive 变体：**relRMS/absRMS/relMed、低支持6、最差中心/旋转改善，但 absMed/rotMed 略差，metric 与 SBW_det 持平**。

---

## 1. 假设、预测与预注册设计

预注册在真实 EXP-057 BA / metric 计算前写入 `EXP-057_preregistration.json`（sha256 `53a7ce44…`，运行起止一致），完整内容存入 `results.json.meta.pre_registration`。固定单变体、无阈值/权重/α/阶段网格、无 GT 调参。

| 假设 | 预注册预测 | 结果 |
|---|---|---|
| **H0 基线/存档/初值复现** | 静态 sanity、RA/TA/pools、选择 12/12、11 存档 CSV、6 解恢复、fresh SBW_det 复现、EXP-056 共识初值几何/fallback/preBA 指标/CSV sha 全部精确复现；稳定 gauge/映射/FD/深度/bounds 通过 | **全部通过**（差 0；fresh dedup CSV sha 相同；preBA CSV sha 相同 `d144bb8f…`；初值映射/深度/FD 全过） |
| **H1 直接 S4 保留中心优势** | 跳过 S1–S3、直接从共识初值进入加权 S4，可避免未加权阶段对中心优势的破坏，relRMS 保持接近 0.7685%，rotMed 改善或不恶化，metric 不劣于 SBW_det | **部分支持**：relRMS 0.8446% 优于 SBW_det 0.8610% 与 EXP-056 0.8896%，但未保留初值 0.7685% 优势（退化 +0.0761 pp）；rotMed 0.3483° 优于初值 0.3782° 但仍差于 SBW_det 0.3282°；metric 持平 57.53/40.38/A=21（优于 EXP-056 +1 hit） |
| **H2 跳过 S1–S3 的效应** | 对比 direct vs EXP-056（同初值）分离“跳过 S1–S3”的效应 | **支持**：direct − EXP-056 = score +1.9787 pp / mAA +1.9231 pp（+1 hit）、relRMS −0.0450 pp、low6 −0.471 mm、all19 −1.094 mm、rotMed +0.0107°（略差）；跳过 S1–S3 明确改善中心与 metric，旋转略退 |
| **H3 权重/α 与 gate** | 初始 V2/SBW 权重 guard 0、α∈[0.5,2]、覆盖全保留；两分量直接 S4 严格 status=2 非 cap、FD/深度/稳定 gauge 全过、clusterness 100% | **支持**：guard 0/0、track floor 0/1、α/权重/covers 全过；comp0/comp1 nfev 280/449 status 2/2 非 cap；稳定 gauge/FD/深度/pair 45/45 & 36/36/CSV 全过；macro 旧 gauge flag 伪影已记录并修复 |
| **H4 Horn 离散解释** | ±1 hit 需按 EXP-047 口径拆解到场景/阈值/三元组/交叉相机，以连续误差为主 | **支持**：direct vs SBW_det 净 0 hit（仅三元组/non-beyond 0.002 变化）；direct vs EXP-056 +1 hit 来自 another_ET 0.04 m，交叉 an001 且连续中心改善；preBA vs SBW_det −3 hit 但 relRMS 更优 |

**固定设计摘要**：
- 复用 EXP-056 只读模块（其加载 EXP-048/046/045/044/041/040/039/038/037/035/034/033）；`PRIMARY_CFG`=`staged_fk_scaled_centered`（sqc per-image f+k），`trf + soft_l1 f_scale=4px + x_scale='jac' + xtol=ftol=gtol=1e-7`，bounds/gauge 不变。
- 共识初值：与 EXP-056 完全相同的 5 个 SBW-2000 seeds（101/202/303/404/505）对齐到参考 SBW_det（逐分量 Umeyama Sim(3)，det(Q)=+1）；中心=5 对齐中心逐坐标中位；旋转=SO(3) chordal mean；f,k=5 seed 中位；gauge 归一化沿用 `normalize_gauge_056`；初值点 X_det 来自 fresh SBW_det 复现，comp1 按冻结规则触发 DLT fallback；r0_sq 由初值经未改 `compute_r0_exp037_code` 重算。
- **唯一算法变化**：不做 S1/S2/S3；在共识初值上计算未加权 obs 残差 `err_init`，按 EXP-040 V2 规则计算并冻结基础权重 `w_ij`，再按 EXP-048 SBW 公式 `W_i=Σ_j w_ij, n_ref=median_i W_i, α_i=clip(sqrt(n_ref/W_i),0.5,2.0), w'_ij=α_i w_ij` 冻结；从共识初值直接运行一次加权 S4（all 参数联合：free centers + 3D points + non-root rotations + per-image f/k sqc；`M40.build_model_040` WeightedRadialModel；`cap=4800`；stage=`S4_joint_all_sbw_weighted`）。
- 稳定 gauge：相对旋转 Δ=R1^T R2，`θ=degrees(atan2(0.5*||vee(Δ−Δ^T)||, (trΔ−1)/2))`；门控要求 root center<1e-9、gauge coord err<1e-7、root rotation stable geodesic<1e-9°；旧 trace→arccos 读数另记为 legacy flag，不参与门控放宽/失败。
- 无后验网格/无 LOO BA；无按 metric 选择初值/权重；所有阈值/步数/α/clip/bounds/优化器与 SBW-2000 一致。

---

## 2. 基线核对、EXP-056 初值复现与稳定 gauge / 参数映射

| 检查项 | 本次结果 | 判定 |
|---|---|---|
| 静态 sanity | orientation True；pycolmap SIMPLE_RADIAL max diff 5.68e-14 px；合成 radial BA True；pinhole 等价 True | ✅ |
| RA/TA/tracks pools | RA 中位 1.4810°、keep_edges=57、pools_ok | ✅ |
| 选择复现 det+5 seeds | 12/12 分量 tracks=2000、obs 与 sha16 全匹配（det 10097/8691） | ✅ |
| 11 存档 CSV 核对 | sha/格式/metric/hits/中心旋转全过；含 SBW_det/C1_det/5 seeds/EXP-056 preBA/ConsensusInit/LOO×2 | ✅ |
| 6 解恢复 | SBW_det + 5 seeds 位姿/内参完整合法；ortho ≤9.99e-16、det_min=1.0 | ✅ |
| 共识构造 | det(Q)=+1 全部；rotation ortho 1.11e-15、det err 8.88e-16；与 EXP-056 几何差 0 | ✅ |
| fresh SBW_det 复现 | nfev 150/1475、status 2/2、score 57.5342/mAA 40.3846/A=21、relRMS 0.8610%、rotMed 0.3282°、CSV sha 同存档；S3/V2 repro passed | ✅ |
| 共识初值复现 vs EXP-056 | 初值几何 max diff **0.0**；shift/s_g diff 0；fallback 字段一致；preBA 指标 max diff 0；preBA CSV sha `d144bb8f…` 相同 | ✅ |

### 2.1 共识初值几何（与 EXP-056 完全一致）

| 项 | comp0 | comp1 |
|---|---|---|
| gauge 归一化 shift (mm) | [0.076, −0.507, 1.146] | [−0.066, −0.060, 0.558] |
| 均匀尺度 s_g | 0.999689 | 1.000375 |
| root 中心 max abs / gauge 坐标误差 | 0.0 / 0.0 | 0.0 / 0.0 |
| 初始点来源 | `det_SBW_final_X` | `dlt_fallback_consensus_cameras_intrinsics` |
| fallback 触发 | 否（[]） | 是（`median_gt_3.0`） |
| fallback 细节 | — | 全观测 DLT 1982 + 2-view pair 修复 18 + 仍不合法 0；max track err 198.79 px |
| 初值 obs median / p90 / RMS / max (px) | 1.5267 / 2.5211 / 2.3795 / 66.75 | 0.4707 / 1.6076 / 4.6604 / 198.79 |
| 初值 >4px / >8px / >16px obs | 187 / 44 (0.436%) / 24 | 234 / 84 (0.967%) / 32 |
| 初值 track RMS median / RMS (px) | 1.6624 / 2.3755 | 0.5331 / 4.9018 |
| 非正深度 / minDepth | 0 / 0.6602 | 0 / 1.0037 |
| r0_sq / true_mean_r2 | 0.111132 / 0.111817 | 0.082485 / 0.102838 |
| x0 bounds margin（下 / 上） | 0.3992 / 0.3883 | 0.2642 / 0.4898 |
| 初值 k 范围 / s=f/f0 范围 | [−0.00077,+0.01168] / [0.99792,1.00303] | [−0.13987,−0.10663] / [0.95180,0.97066] |
| 初值 s_col / q_col 范围 | [0.99828,1.00333] / [−0.00077,+0.01166] | [0.94220,0.96019] / [−0.13575,−0.10238] |

### 2.2 稳定 gauge 与旧 trace→arccos 伪影对照

| 状态 / 分量 | root center max abs | gauge coord err | root R 矩阵 max abs 差 | 稳定 geodesic (°) | 旧 trace→arccos (°) | 稳定判定 / 旧 flag |
|---|---:|---:|---:|---:|---:|---|
| 初值 comp0（vs raw 共识 R） | 0.0 | 0.0 | 0.00e+00 | 0.000e+00 | 0.000e+00 | True / True |
| 初值 comp1（vs raw 共识 R） | 0.0 | 0.0 | 0.00e+00 | 0.000e+00 | **1.708e-06** | True / **False（伪影）** |
| Direct S4 comp0（vs 初值 root R） | 0.0 | 0.0 | 5.26e-16 | **1.956e-14** | **1.207e-06** | **True** / **False（伪影）** |
| Direct S4 comp1（vs 初值 root R） | 0.0 | 0.0 | 4.44e-16 | **2.200e-14** | **1.708e-06** | **True** / **False（伪影）** |

- 两个终态稳定 geodesic 均 ≤1e-9°（约 1e-14°），旧 trace 公式因 `arccos` 在 1 附近量化下限读出 ~1.2–1.7e-6°，实际 root 旋转矩阵未变（≤5.3e-16）。若沿用继承的 trace 检查，两分量均会被误判 `ok_ba_converged=False`（EXP-056 comp1 亦同）；本次按预注册以稳定几何检查决定 gate，旧 flag 透明保留在 `gauge_ok_legacy_trace=False` / `ok_ba_converged_legacy=False`。

### 2.3 参数映射、bounds 与 FD

| 项 | comp0 | comp1 |
|---|---|---|
| 映射往返误差 C / X / R / k / f | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1.39e-17 / 0 |
| x0 有限 / 在 bounds 内 / bounds 与既有定义一致 | True / True / True | True / True / True |
| FD 未加权 max_rel（28 / 26 方向） | 4.89e-9 | 3.79e-9 |
| FD 加权（初始 SBW 权重）max_rel | 4.11e-9 | 3.79e-9 |
| 直接 S4 阶段 FD max_rel | 4.11e-9 | 3.79e-9 |

---

## 3. 直接 S4 前冻结的 V2 基础权重与 SBW α（GT-free）

### 3.1 汇总

| 项 | comp0 | comp1 |
|---|---|---|
| 初值残差 obs median / RMS / p90 / max (px) | 1.5267 / 2.3795 / 2.5211 / 66.75 | 0.4707 / 4.6604 / 1.6076 / 198.79 |
| >8px / >16px obs | 44 (0.436%) / 24 | 84 (0.967%) / 32 |
| V2 base loss（1−mean w） | 0.2684% | 0.5083% |
| V2 >8px / w<0.5 / w<0.1 / floor(.02) | 44 / 28 / 18 / 4 | 84 / 45 / 23 / 16 |
| base V2 guard 绑定 images | 0（[]） | 0（[]） |
| base track floor applied tracks | 0 | 1 |
| base 权重范围 | [0.02, 1]（有限） | [0.02, 1]（有限） |
| min base 每图平均权重 | 0.99443 | 0.98853 |
| base 每 track 活跃 w≥0.5 最小值 | 2 | 2 |
| raw α 范围 | [0.8722, 2.7309] | [0.9366, 1.4077] |
| clipped α min / max / mean | **0.8722 / 2.0000 / 1.2344** | **0.9366 / 1.4077 / 1.0789** |
| α>1 / <1 / =1 | 5 / 5 / 0 | 4 / 4 / 1 |
| clip lo / hi | 0 / 2（an009/an010 触上限 2.0） | 0 / 0 |
| n_ref（median W_base） | 1200.73 | 1068.16 |
| W_base_total → W_scaled_total | 10069.9 → 10333.0 | 8646.8 → 9054.1 |
| scaled w 范围 | [0.01744, 2.0000] | [0.01873, 1.4077] |
| min scaled 每图平均权重 | 0.86852 | 0.93178 |
| scaled 正权重每 track 最小 | 4 | 3 |
| scaled `w'≥0.5` active 最小值 / <2 track 数 | 2 / 0 | **1 / 1**（已知 α<1 降权副作用，已披露） |
| α vs SBW_det S3 α：max / mean abs diff | 0.0003 / 0.0001 | 0.0018 / 0.0010 |

- 结论：初始残差分布与 S3 残差分布相近，因此直接 S4 的 V2/SBW 权重和 α 几乎等同于 SBW_det 的 S4 权重；guard 0、track floor 仅 comp1 触发 1 条、覆盖完好。缩放后未再施加 guard；comp1 有 1 条 track 的 `w'≥0.5` 活跃数降为 1（基础 V2 active≥2、缩放正权重≥3 满足预注册覆盖判据），如实披露。

### 3.2 逐相机初始 α、α_SBW_det(S3)、W_base→W_scaled

| 相机 | c | obs | α_init | α_SBW_det(S3) | W_base | W_scaled |
|---|---:|---:|---:|---:|---:|---:|
| another_et001 | 0 | 1405 | 0.9258 | 0.9257 | 1400.8 | 1296.9 |
| another_et002 | 0 | 1585 | 0.8722 | 0.8721 | 1578.2 | 1376.6 |
| another_et003 | 0 | 1215 | 0.9949 | 0.9949 | 1213.1 | 1206.9 |
| another_et004 | 0 | 1467 | 0.9051 | 0.9051 | 1465.7 | 1326.6 |
| another_et005 | 0 | 1448 | 0.9113 | 0.9112 | 1445.7 | 1317.6 |
| another_et006 | 0 | 1195 | 1.0052 | 1.0052 | 1188.3 | 1194.5 |
| another_et007 | 0 | 876 | 1.1724 | 1.1724 | 873.6 | 1024.2 |
| another_et008 | 0 | 496 | 1.5574 | 1.5577 | 495.0 | 771.0 |
| another_et009 | 0 | 249 | 2.0000 | 2.0000 | 248.4 | 496.7 |
| another_et010 | 0 | 161 | 2.0000 | 2.0000 | 161.0 | 322.0 |
| et000 | 1 | 832 | 1.1342 | 1.1328 | 830.3 | 941.8 |
| et001 | 1 | 1095 | 0.9894 | 0.9886 | 1091.2 | 1079.6 |
| et002 | 1 | 1072 | 1.0000 | 1.0000 | 1068.2 | 1068.2 |
| et003 | 1 | 539 | 1.4077 | 1.4059 | 539.0 | 758.8 |
| et004 | 1 | 709 | 1.2308 | 1.2325 | 705.2 | 867.9 |
| et005 | 1 | 1089 | 0.9930 | 0.9928 | 1083.3 | 1075.7 |
| et006 | 1 | 1224 | 0.9366 | 0.9360 | 1217.7 | 1140.5 |
| et007 | 1 | 1164 | 0.9612 | 0.9600 | 1156.1 | 1111.2 |
| et008 | 1 | 967 | 1.0571 | 1.0555 | 955.9 | 1010.5 |

---

## 4. 直接加权 S4（跳过 S1–S3）：收敛、轨迹、重投影、参数与门控

### 4.1 逐分量收敛与 cost 轨迹

| 分量 | 阶段 | cap | status / success | nfev | 加权 cost 前→后 | 未加权 fs4 cost 前→后 | 时间 s |
|---|---|---:|---|---:|---:|---:|---:|
| comp0 | S4_joint_all_sbw_weighted（唯一阶段） | 4800 | 2 / True（非 cap） | **280** | 16161.1909 → **6323.1358** | 18568.47 → 8778.29 | 6.38 |
| comp1 | S4_joint_all_sbw_weighted（唯一阶段） | 4800 | 2 / True（非 cap） | **449** | 7365.4093 → **6748.9407** | 14700.15 → 13414.04 | 8.89 |

**S4 加权 cost 采样（g=20 梯度采样 stride；iter=Jacobian 调用序号，cost 来自 accepted step）**：

| 分量 | 0 | 1 | 2 | 20 | 100 | 200 | 400 | 最终 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| comp0 | 16161.19 | 6562.92 | 6325.23 | 6323.89 | 6323.55 | 6323.23 | — | 6323.14（nfev 280） |
| comp1 | 7365.41 | 7270.40 | 6933.44 | 6759.33 | 6756.99 | 6755.41 | 6753.67 | 6748.94（nfev 449） |

- 最后已知相邻采样相对降幅：comp0（iter 240→260）ΔF=0.0210、relΔF=3.33e-6（33×ftol），comp1（420→440）ΔF=0.0161、relΔF=2.38e-6（24×ftol），随后在 280/449 满足 ftol 停止（status=2）；无 cap、无发散、无碰界。cost 绝对值与 EXP-056/SBW_det S4 不可直接跨权重比较（初始权重略有差异），关键为同一目标严格收敛且终态 cost 明显下降。

### 4.2 重投影 / 深度 / 参数 / FD / gauge

| 分量 | 加权 obs RMS 前→后 (px) | 加权 track RMS 前→后 (px) | 未加权 obs median 前→后 (px) | 未加权 obs RMS 前→后 (px) | 未加权 track RMS 前→后 (px) | 终态 max 残差 (px) | minDepth | k 范围 | f/f0 范围 | FD max |
|---|---|---:|---|---|---|---:|---:|---|---|---:|
| comp0 | 1.8769→**1.2003** | 1.8734→**1.1905** | 1.5267→0.6098 | 2.3795→1.9200 | 2.3755→1.9244 | 65.94 | 0.6594 | [−0.01523,+0.01809] | [0.99558,1.00648] | 4.11e-9 |
| comp1 | 1.5048→**1.4503** | 1.4718→**1.4078** | 0.4707→0.4235 | 4.6604→4.0069 | 4.9018→4.0295 | 155.33 | 1.0064 | [−0.13094,−0.10688] | [0.94697,0.96538] | 3.79e-9 |

- 终态残差分布（诊断）：comp0 median 0.6098 / RMS 1.9200 / p90 1.5973 / max 65.94 px，>8px 41（0.406%）；comp1 median 0.4235 / RMS 4.0069 / p90 1.5294 / max 155.33 px，>8px 77（0.886%）。comp1 继承共识初值 DLT 重尾（初值 max 198.79、>8px 84），S4 加权后中位/加权 RMS 改善但未加权 RMS 仍较高；权重在初值固定，未按 S4 后残差重算。
- 深度全正、k/f 未碰界（k/f bound hits 0）、有限、约束通过、FD 全过、稳定 gauge 全过。

### 4.3 覆盖 / 权重 guard / 门控

| 分量 | tracks/obs 保留 | 每图 obs min/med/max | zero-obs | pair 覆盖（基线→后，lt5） | base guard | base min frac | alpha 范围 | scaled w 范围 | min scaled frac | scaled track pos min | scaled `w'≥0.5` active min（<2 tracks） | 门控 |
|---|---|---|---:|---|---:|---:|---|---|---:|---:|---|---|
| comp0 | 2000/10097 全保留 | 161 / 1205 / 1585 | 0 | 45/45→45/45（3→3） | 0 | 0.99443 | [0.8722,2.0000] | [0.01744,2.0000] | 0.86852 | 4 | 2（0） | ✅ |
| comp1 | 2000/8691 全保留 | 539 / 1072 / 1224 | 0 | 36/36→36/36（0→0） | 0 | 0.98853 | [0.9366,1.4077] | [0.01873,1.4077] | 0.93178 | 3 | **1（1）** | ✅ |

- `M48.gate_sbw_048.run_gate_ok=True`（用稳定 gauge override 后）、`pair_cov_check.passed=True`、`pair_exact_ok=True`、CSV 格式 `passed=True`、clusterness=100%、FD 全过；所有 2000 tracks/全部 obs 保留、零观测相机 0、pair 45/45 & 36/36 不降。缩放后 `w'≥0.5` active 降为 1 的 1 条 comp1 track 已如实披露（不影响预注册 gate：基础 V2 active≥2、缩放正权重≥3 均满足）。

### 4.4 直接 S4 后的权重/残差诊断（仅诊断，未参与求解或调参）

| 分量 | 初值→终态残差 median / RMS (px) | 初值→终态 >8px | 假设在终态残差重算 V2+SBW vs 冻结权重 | 冻结权重终态残差指标 |
|---|---|---|---|---|
| comp0 | 1.5267→0.6098 / 2.3795→1.9200 | 44→41 | max\|Δw\|=0.3444；变化>1e-4 7727 obs、>1e-2 21 obs、>0.1 7 obs；max\|Δα\|=0.0002；假设 n_ref 1200.34、α [0.8721,2.0]；假设终态残差重算 V2 base loss 0.2778% | 冻结 scaled 权重均值 loss（1−mean w'）恒为初值 **−2.3370%**（负号=总权重净增，权重未更新）；guard 0；weight_diag_final 见 JSON |
| comp1 | 0.4707→0.4235 / 4.6604→4.0069 | 84→77 | max\|Δw\|=0.6422；变化>1e-4 6533 obs、>1e-2 60 obs、>0.1 35 obs；max\|Δα\|=0.0006；假设 n_ref 1067.21、α [0.9360,1.4071]；假设终态残差重算 V2 base loss 0.5593% | 冻结 scaled 权重均值 loss（1−mean w'）恒为初值 **−4.1782%**（负号=总权重净增，权重未更新）；guard 0；weight_diag_final 见 JSON |

- 诊断解读：虽然终态残差相对初值整体下降，但由于残差排序/权重曲线在 8px 附近移动，假设重算会使大量观测权重有微小变化（>1e-4），但 α 几乎不变（max Δα 0.0006），说明相机级均衡系数对残差变化不敏感；更激进的权重变化仅 21/60 obs >1e-2、7/35 obs >0.1。此诊断未再次求解，冻结权重仍是本次 S4 的唯一目标权重，无 IRLS 调参。

---

## 5. 初值 vs 直接 S4 vs EXP-056 vs SBW / COLMAP 对比（GT eval-only）

### 5.1 总表

| 方法 / 状态 | score % | mAA % | cluster % | A/52 | absMed mm | absRMS mm | relMed % | relRMS % | rotMed ° | rotRMS ° | 低支持6均值 mm | 全体19均值 mm | 最差中心 | 最差旋转 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **共识初值 preBA（EXP-056 复现）** | 51.4286 | 34.6154 | 100 | 18 | **23.246** | 31.565 | 0.5923 | 0.7685 | 0.3782 | 0.4005 | **26.795** | 27.692 | an006 57.79 mm | et008 0.7729° |
| **Consensus_Direct_SBW（本次主变体）** | **57.5342** | **40.3846** | 100 | **21** | 25.060 | **34.975** | **0.5686** | **0.8446** | 0.3483 | 0.3501 | 32.176 | 30.024 | et004 66.61 mm | et008 0.6500° |
| EXP-056 共识初值→全阶段 S1–S4 BA | 55.5556 | 38.4615 | 100 | 20 | 25.096 | 36.693 | 0.5694 | 0.8896 | 0.3376 | 0.3601 | 32.647 | 31.118 | et004 68.28 mm | et008 0.6171° |
| **SBW_det 存档 / fresh 复现（主候选）** | **57.5342** | **40.3846** | 100 | **21** | **24.953** | 35.674 | 0.5887 | 0.8610 | **0.3282** | 0.3529 | 34.089 | 30.510 | et004 69.78 mm | et008 0.6673° |
| SBW 5-seed 均值±std（存档，参考） | 55.0482±3.8904 | 38.0769±3.7290 | 100 | 19.8±1.94 | 23.823±1.820 | 32.675±1.996 | 0.5555±0.0555 | 0.7938±0.0441 | 0.3554±0.0608 | — | 28.53 | 28.55 | — | — |
| COLMAP simple-radial 3-attempt 均值（EXP-051） | 60.6238±3.5838 | 43.5897±3.6262 | 100 | 22.67 | 22.060±2.021 | 34.675±5.361 | 0.5252 | 0.8416 | **0.1508±0.1797** | 0.1797 | 30.30 | — | — | — |
| COLMAP simple-radial 历史固定 DB | 61.94 | 44.87 | 100 | — | — | — | — | — | — | — | — | — | — | — |

### 5.2 分解：初始化 / 跳过 S1–S3 / 最终落点

| 对比 | Δscore (pp) | ΔmAA (pp) | ΔA | ΔabsMed (mm) | ΔabsRMS (mm) | ΔrelMed (pp) | ΔrelRMS (pp) | ΔrotMed (°) | Δlow6 (mm) | Δall19 (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| direct − SBW_det | 0.0000 | 0.0000 | 0 | +0.107 | **−0.699** | −0.0201 | **−0.0164** | **+0.0202** | −1.913 | −0.485 |
| direct − preBA | +6.1057 | +5.7692 | +3 | +1.814 | +3.410 | −0.0237 | **+0.0761** | **−0.0299** | +5.381 | +2.333 |
| direct − EXP-056 全阶段 BA | **+1.9787** | **+1.9231** | **+1** | −0.036 | −1.718 | −0.0008 | **−0.0450** | +0.0107 | −0.471 | −1.094 |
| preBA → EXP-056 全阶段 BA | +4.1270 | +3.8462 | +2 | +1.849 | +5.128 | −0.0229 | +0.1211 | −0.0406 | +5.852 | +3.427 |
| preBA → Direct S4 | +6.1057 | +5.7692 | +3 | +1.814 | +3.410 | −0.0237 | +0.0761 | −0.0299 | +5.381 | +2.333 |

- **初始化本身效应**（preBA vs 原 pinhole 初值/EXP-056 已记录）：共识初值中心极好、旋转差；本次重点为**跳过 S1–S3 效应**：同样从共识初值出发，Direct S4 相比 EXP-056 全阶段 BA 保留/回收了 relRMS −0.0450 pp、absRMS −1.718 mm、low6 −0.471 mm、all19 −1.094 mm 与 metric +1 hit，但旋转 rotMed 略差 +0.0107°。这说明 EXP-056 中 S1–S3 未加权阶段确实是中心优势流失的主因之一（贡献约 0.045 pp / 0.121 pp 的 37% relRMS 退化，以及全部 −1 hit 退化），但 Direct S4 仍从 preBA 0.7685% 退化至 0.8446%（+0.0761 pp），即**加权 S4 联合优化本身也会把共识初值拉离其中心最优点**；仅保留 preBA 相对 SBW_det 约 18% 的 relRMS 优势。
- **旋转权衡**：preBA rotMed 0.3782° → Direct 0.3483°（改善 0.0299°）仍不及 SBW_det 0.3282°；EXP-056 全阶段 BA rotMed 0.3376° 是三者中最好但中心最差（relRMS 0.8896%）。三者在“中心—旋转”之间呈不同折中：Direct 位于 preBA 与 SBW_det/EXP-056 之间，整体 relRMS/absRMS/low6/worst 中心/最差旋转优于 SBW_det，但 rotMed/absMed 略差。
- **逐场景（Direct / EXP-056 / SBW_det）**：
  - `another_ET`：Direct relRMS **0.8766%**（absRMS 34.405 mm、absMed 26.766 mm、relMed 0.6820%）；EXP-056 0.9499%；SBW_det 0.8901%。Direct Horn hits `[3,4,4,4,5,8]`（beyond 9，mAA 32.14%）；rotation median Direct 0.2154° vs EXP-056 0.2703° vs SBW_det 0.2179°。
  - `ET`：Direct relRMS **0.8076%**（absRMS 35.599 mm、absMed 25.060 mm、relMed 0.5686%）；EXP-056 0.8174%；SBW_det 0.8276%。Direct Horn hits `[3,4,5,5,6,8]`（beyond 12，mAA 50.00%）；rotation median Direct 0.3908° vs EXP-056 0.3737° vs SBW_det 0.3977°。
  - 两个场景 Direct 的 relRMS 均优于 SBW_det 与 EXP-056；总体 rotMed 0.3483° 仍高于 SBW_det 0.3282°，系跨场景边界相机（an005/an010 vs et001 附近）个别值抬高中位数；逐相机旋转 12/19 改善。
- **与 COLMAP 差距**：Direct 57.53/40.38 距历史 61.94/44.87 为 4.41/4.49 pp、距 EXP-051 均值 60.62/43.59 为 3.09/3.21 pp；rotMed 0.3483° vs 0.1508° 为 2.31×；旋转仍是主要短板。

---

## 6. 逐相机结果（19 有效相机；GT eval-only）

`abs` 单位 mm；`rel` 为相对场景 GT RMS 半径的百分比；`rot` 单位度；`T` = 低支持固定 6 相机（an008/an009/an010/et000/et003/et004）。

| 相机 | c | obs | T | α_init | preBA abs/rel/rot | **Direct abs/rel/rot** | EXP-056 abs/rel/rot | SBW_det abs/rel/rot | ΔDirect−SBW_det abs (mm) | Δrot (°) |
|---|---:|---:|:---:|---:|---|---|---|---|---:|---:|
| another_et001 | 0 | 1405 |  | 0.9258 | 51.58 / 1.314 / 0.3255 | **55.80 / 1.422 / 0.2811** | 65.85 / 1.678 / 0.3547 | 55.70 / 1.419 / 0.2803 | +0.10 | +0.0008 |
| another_et002 | 0 | 1585 |  | 0.8722 | 15.82 / 0.403 / 0.2051 | **10.84 / 0.276 / 0.1603** | 10.71 / 0.273 / 0.2039 | 10.58 / 0.270 / 0.1580 | +0.26 | +0.0023 |
| another_et003 | 0 | 1215 |  | 0.9949 | 46.94 / 1.196 / 0.2316 | **48.68 / 1.240 / 0.2394** | 56.09 / 1.429 / 0.3016 | 47.62 / 1.213 / 0.2391 | +1.06 | +0.0003 |
| another_et004 | 0 | 1467 |  | 0.9051 | 14.65 / 0.373 / 0.2069 | **13.35 / 0.340 / 0.1693** | 17.02 / 0.434 / 0.2018 | 12.28 / 0.313 / 0.1700 | +1.07 | −0.0007 |
| another_et005 | 0 | 1448 |  | 0.9113 | 8.48 / 0.216 / 0.3872 | **10.01 / 0.255 / 0.3483** | 9.60 / 0.245 / 0.4323 | 10.50 / 0.268 / 0.3477 | −0.49 | +0.0006 |
| another_et006 | 0 | 1195 |  | 1.0052 | 57.79 / 1.472 / 0.1947 | **56.03 / 1.428 / 0.1914** | 52.29 / 1.332 / 0.1814 | 57.01 / 1.453 / 0.1827 | −0.98 | +0.0087 |
| another_et007 | 0 | 876 |  | 1.1724 | 23.25 / 0.592 / 0.1547 | **32.59 / 0.830 / 0.1565** | 35.34 / 0.901 / 0.1925 | 32.16 / 0.819 / 0.1656 | +0.43 | −0.0091 |
| **another_et008** | 0 | 496 | **T** | 1.5574 | 6.20 / 0.158 / 0.1832 | **8.05 / 0.205 / 0.1905** | 5.01 / 0.128 / 0.2390 | 6.51 / 0.166 / 0.1968 | **+1.54** | −0.0063 |
| **another_et009** | 0 | 249 | **T** | 2.0000 | 36.02 / 0.918 / 0.3470 | **35.41 / 0.902 / 0.2639** | 38.91 / 0.991 / 0.3307 | 39.39 / 1.003 / 0.2549 | **−3.98** | +0.0090 |
| **another_et010** | 0 | 161 | **T** | 2.0000 | 19.18 / 0.489 / 0.4898 | **20.95 / 0.534 / 0.3566** | 19.95 / 0.508 / 0.4544 | 24.15 / 0.615 / 0.3282 | **−3.20** | +0.0284 |
| **et000** | 1 | 832 | **T** | 1.1342 | 19.47 / 0.442 / 0.6440 | **25.13 / 0.570 / 0.5476** | 25.19 / 0.571 / 0.5161 | 25.95 / 0.589 / 0.5551 | **−0.82** | −0.0074 |
| et001 | 1 | 1095 |  | 0.9894 | 11.50 / 0.261 / 0.4066 | **8.52 / 0.193 / 0.3536** | 7.98 / 0.181 / 0.3321 | 8.42 / 0.191 / 0.3587 | +0.10 | −0.0051 |
| et002 | 1 | 1072 |  | 1.0000 | 28.80 / 0.653 / 0.2388 | **20.57 / 0.467 / 0.2383** | 20.77 / 0.471 / 0.2255 | 21.21 / 0.481 / 0.2403 | −0.65 | −0.0019 |
| **et003** | 1 | 539 | **T** | 1.4077 | 33.80 / 0.767 / 0.4612 | **36.92 / 0.838 / 0.4016** | 38.55 / 0.874 / 0.3752 | 38.76 / 0.879 / 0.4123 | **−1.85** | −0.0107 |
| **et004** | 1 | 709 | **T** | 1.2308 | 46.09 / 1.046 / 0.4191 | **66.61 / 1.511 / 0.3894** | 68.28 / 1.549 / 0.3737 | 69.78 / 1.583 / 0.3962 | **−3.17** | −0.0069 |
| et005 | 1 | 1089 |  | 0.9930 | 16.68 / 0.379 / 0.4003 | **22.74 / 0.516 / 0.3908** | 22.58 / 0.512 / 0.3707 | 22.45 / 0.509 / 0.3977 | +0.30 | −0.0070 |
| et006 | 1 | 1224 |  | 0.9366 | 17.61 / 0.400 / 0.3782 | **18.54 / 0.421 / 0.3644** | 17.71 / 0.402 / 0.3376 | 17.79 / 0.404 / 0.3665 | +0.75 | −0.0021 |
| et007 | 1 | 1164 |  | 0.9612 | 27.83 / 0.631 / 0.5211 | **25.06 / 0.569 / 0.4684** | 25.10 / 0.569 / 0.4407 | 24.95 / 0.566 / 0.4742 | +0.11 | −0.0058 |
| et008 | 1 | 967 |  | 1.0571 | 44.44 / 1.008 / 0.7729 | **54.68 / 1.241 / 0.6500** | 54.32 / 1.232 / 0.6171 | 54.47 / 1.236 / 0.6673 | +0.21 | −0.0173 |

- 逐相机改善计数：Direct vs SBW_det 中心 **8/19** 改善、旋转 **12/19** 改善；Direct vs preBA 中心 7/19 改善、旋转 **16/19** 改善（rotation 普遍从初值较差拉回）。
- 低支持 6 相机（固定组）：Direct 32.176 mm vs SBW_det 34.089（ratio **0.9439**，5/6 改善：an009 −3.98、an010 −3.20、et000 −0.82、et003 −1.85、et004 −3.17 mm；仅 an008 +1.54 mm 变差）；vs preBA 26.795（ratio 1.2008，中心从初值优势退化 +5.381 mm，但仍优于 SBW_det/EXP-056）；vs EXP-056 32.647（ratio 0.9856）。低支持 6 相机 Direct 旋转相对 preBA **5/6 改善**（an009 0.2639 vs 0.3470、an010 0.3566 vs 0.4898、et000 0.5476 vs 0.6440、et003 0.4016 vs 0.4612、et004 0.3894 vs 0.4191；仅 an008 0.1905 vs 0.1832 略差）；相对 SBW_det 旋转 **4/6 改善**（an008 0.1905 vs 0.1968、et000 0.5476 vs 0.5551、et003 0.4016 vs 0.4123、et004 0.3894 vs 0.3962；an009 0.2639 vs 0.2549 +0.0090°、an010 0.3566 vs 0.3282 +0.0284° 变差）。
- 全体 19 相机均值：Direct 30.024 vs SBW_det 30.510（ratio 0.9841）、EXP-056 31.118（ratio 0.9648）、preBA 27.692（+2.333 mm）。最差中心 `et004` 66.61 mm（SBW_det 69.78、EXP-056 68.28、preBA 最差 an006 57.79）；最差旋转 `et008` 0.6500°（SBW_det 0.6673、EXP-056 0.6171、preBA 0.7729）。

---

## 7. Horn 命中诊断（EXP-047 口径；GT eval-only）

### 7.1 Direct vs SBW_det（净 ΔA = 0）

| 场景 | Direct hits [0.002,0.005,0.008,0.01,0.02,0.04] | SBW_det hits | beyond（0.008+ 各减3） | 三元组切换阈值 | beyond 交叉相机 |
|---|---|---|---|---:|---:|
| ET | [3,4,5,5,6,8] | [3,4,5,5,6,8] | 12 / 12 | 0.005（其余同） | 0 |
| another_ET | [3,4,4,4,5,8] | [1,4,4,4,5,8] | 9 / 9 | 0.002 / 0.01 / 0.02 / 0.04 | 0 |

- `another_ET` 0.002 m（non-beyond）hits 1→3、三元组 B `an002/an008/an005` → A `an002/an004/an005`；`ET` 0.005 三元组 B `et007/et001/et000` → A `et007/et002/et000`；`another_ET` 0.01：B `an002/an010/an008` → A `an002/an010/an004`；0.02：B `an004/an007/an008` → A `an006/an010/an001`；0.04：B `an006/an002/an010` → A `an004/an008/an001`。但所有 beyond 阈值的命中相机集合无交叉，净 hits 完全持平，与 metric 完全持平一致；三元组切换是 flow 下连续位姿变化引起的离散现象，不应当作几何变化。

### 7.2 Direct vs EXP-056 全阶段 BA（净 ΔA = +1）

| 场景 | Direct hits | EXP-056 hits | 变化 |
|---|---|---|---|
| ET | [3,4,5,5,6,8] | [3,4,5,5,6,8] | 不变 |
| another_ET | [3,4,4,4,5,8] | [3,3,4,4,5,7] | **0.04 m：7→8（+1 beyond hit）**；0.005: 3→4；0.002/0.008/0.01/0.02 beyond 不变 |

- `another_ET` 0.04 m 三元组：EXP-056 B `[an002, an008, an005]` → Direct A `[an004, an008, an001]`；交叉相机 `an001` in_A/out_B：Horn 残差 B 59.09 mm → A 37.65 mm；GT abs 65.85 → 55.80 mm（改善），GT rot 0.3547→0.2811°（改善）。其他 beyond 阈值（0.008/0.01/0.02）三元组亦切换但无净 hit 变化。
- 连续指标同向支持：another_ET relRMS 0.9499→0.8766%、ET 0.8174→0.8076%；整体 relRMS 0.8896→0.8446%。因此 +1 hit 伴随真实连续中心改善（非纯伪影），但按 EXP-047 仍只作单 hit 边界事件报告，不单独放大。

### 7.3 preBA vs SBW_det（净 ΔA = −3）

- ET：hits B `[3,4,5,5,6,8]` → A `[3,3,3,5,5,8]`，beyond 12→9（0.008: 5→3、0.02: 6→5 等）；another_ET：B `[1,4,4,4,5,8]` → A `[3,3,3,4,6,8]`，beyond 9→10（0.002 1→3、0.005 4→3、0.008 4→3、0.02 5→6）；净 −3 hit。对应 preBA relRMS 0.7685% 优于 SBW_det 0.8610%——再次说明离散 Horn 命中可因三元组/阈值边界大幅偏离连续中心优劣。

---

## 8. 预注册判据核对与结论

| 判据 | 预注册要求 | 本次结果 | 判定 |
|---|---|---|---|
| `sanity_alignment_init_ok` | 静态 sanity/RA-TA-pools/选择 12/12/11 存档 CSV/6 解恢复/共识 legal/初值复现 EXP-056/稳定 gauge/映射/深度/bounds/FD 全过 | 全 True，差 0；preBA CSV sha 相同；初值映射往返 0；FD 未加权+加权 ≤4.89e-9 | ✅ |
| `run_gate_main` | 两分量单阶段直接 S4 success/status=2/nfev<4800 非 cap；全 tracks/obs/零观测0/pair 45/45 &36/36；V2/SBW guard/α/权重/覆盖全过；深度/gauge 稳定/kf/FD 全过；clusterness=100%；M48 gate/pair_cov/CSV 通过 | 280/449 status 2/2 非 cap；2000 tracks/10097 & 8691 obs 全保留；pair 45/45 &36/36；base guard 0、track floor 0/1；α/权重/深度/稳定 gauge/FD/pair/CSV/clusterness 全过；scaled active<2 的 comp1 1 条 track 如实披露 | ✅ |
| `strong_positive` | gate 全过且 (a) score>57.5342 & mAA>40.3846 & relRMS≤0.8610% & rotMed≤0.3282° 或 (b) score≥57.5342 & mAA≥40.3846 & relRMS<0.8610% & rotMed<0.3282° | strong_a=False（score/mAA 持平未严格 >、rotMed 未 ≤）；strong_b=False（relRMS 0.8446%<0.8610% 但 rotMed 0.3483° 未 <0.3282°） | ❌ |
| `negative` | gate 失败或 metric 降 ≥1 hit 且无连续收益，或 relRMS/rotMed 明显变差等 | gate/sanity 全过；metric 不劣（Δ0）；continuous_gain_any=True（relRMS/absRMS/relMed 改善）；rel 0.8446%≤0.8610%+0.020pp；rot 0.3483°≤0.3282°+0.05° 且 metric 不劣 → 所有 negative 子项 False | ❌ 不成立 |
| `partial_positive` | gate 全过且非强正非负，且 metric 不劣且 (relRMS≤基线 或 rotMed≤基线) | gate 过；metric 不劣；relRMS 0.8446% < 0.8610%（严格改善）→ True | ✅ |
| **总判定** | strong→positive；否则 negative→negative；否则 partial→partial_positive；否则 negative | strong_positive=False、negative=False、partial_positive=True → **`overall_verdict = partial_positive`** | — |

- 未调阈值/权重/α/clip/阶段/bounds/预算，未删观测/track，未按 metric 选初值/共识成员，未加 LOO BA；预注册文件运行起止 sha 一致。
- **最佳配置**：按冻结规则 strong_positive 未达，**推荐主候选仍为 EXP-048/049 SBW-2000 确定性**（57.5342/40.3846/100、relRMS 0.8610%、rotMed 0.3282°；5-seed 均值 55.0482/38.0769/0.7938%）；**Consensus-Direct-SBW 是 partial-positive 变体**：与 SBW_det 指标持平但 relRMS/absRMS/relMed、低支持6、全体19、最差中心/最差旋转改善，absMed/rotMed 略差；若看绝对中心精度，preBA 仍是本次 relRMS 最优（0.7685%），但 Direct 保留部分优势并换来 metric 与旋转改善。

---

## 9. 讨论、机理与局限

1. **跳过 S1–S3 确实有效，但不是全部**：EXP-056 的结论是“共享 S1–S3 未加权阶段破坏共识中心优势”。本实验显示，跳过 S1–S3 后相对 EXP-056 全阶段 BA 收回 relRMS −0.0450 pp、metric +1 hit、low6 −0.471 mm、all19 −1.094 mm；但直接加权 S4 仍使 relRMS 从 preBA 0.7685% 退化到 0.8446%（+0.0761 pp），只保留约 18% 的 preBA 相对 SBW_det relRMS 优势。因此**未加权 S1–S3 是中心流失的重要来源（约 37% 的退化幅度），但加权 S4 联合优化本身也会把解拉向残差最优点而偏离共识初值中心**。
2. **权重几乎相同，差异来自优化路径/初值吸引域**：Direct S4 的初始 V2/SBW 权重与 SBW_det S3 权重几乎一致（α max 差 0.0003/0.0018，W 总量接近；guard 0），且 comp0/comp1 S4 在 280/449 次即 ftol 收敛（SBW_det 150/1475，EXP-056 S4 297/460）；说明主要差异不是权重公式/阈值，而是从共识初值出发的加权 S4 轨迹落入了更靠近共识初值的局部最优：成本目标值（comp0 6323.14/comp1 6748.94）与 SBW_det（6471.65/6480.40）不是同一权重下的直接可比量，但均从很高初始 cost 下降并严格收敛。Direct 位姿相对初值中心位移 max 4.4/5.3 mm、旋转 median 0.030/0.081°，其主变体全流程仅 15.52 s（EXP-056 全阶段主变体全流程 23.80 s），但同样没有保留全部中心信息。
3. **Heavy-tail comp1 的遗留影响**：comp1 初值使用 DLT fallback（max 198.79 px，>8px 84 obs）；Direct S4 后未加权 max 155.33 px、>8px 77 obs、未加权 RMS 4.0069 px（SBW_det 2.6498 px），加权 obs/track RMS 1.4503/1.4078 也差于 SBW_det 1.3768/1.3117；尽管加权目标下降且中位/加权 RMS 改善，comp1 的重尾使整体未加权统计较差，且 Direct 在 comp1 的中心/旋转收益（et004 66.61 vs 69.78、et000 25.13 vs 25.95、et003 36.92 vs 38.76）与 comp0 的混合表现共同导致整体 relRMS 改善但 rotMed 略差。权重在初值冻结、不按 S4 后残差重算（诊断显示假设重算会改变 6533–7727 obs 的权重但 α 几乎不变），是本次固定设计的一部分；迭代重加权/重三角化超出单变量范围。
4. **稳定 gauge 修复的重要性**：旧 trace→arccos 在近单位旋转上量化到 ~1e-6°，本次两分量终态实际 root 旋转变化仅 ~5e-16（稳定 2e-14°），若沿用旧检查会把两个正确收敛的解误判失败（EXP-056 已遇到）。本次按预注册采用稳定 geodesic 并同时保留旧 flag，证明 `ok_ba_converged` 的失败仅来自数值伪影而非几何/gauge 错误；同时不修改继承核心代码，保持其他实验只读可复现。
5. **局限**：仅 ETs 单数据集、19 有效相机、2 分量；仅一次确定性直接 S4（未对 Direct 做 5-seed 复跑；EXP-056 LOO 仅覆盖全阶段 BA，不能直接替代 Direct 多 seed 稳健性）；共识初值仍为 EXP-056 固定的 5 seeds 与 X_det/comp1 DLT fallback；comp1 重尾明显；Direct S4 权重冻结于初值，未迭代重估；无重三角化/正则化/软先验；Horn metric 离散（1 hit=1.9231 pp），rotMed 与 relRMS 呈现中心–旋转折中，强正门槛要求 rotation 同时优于 SBW_det 未满足。

---

## 10. 资源、清理、完整性与异常披露

- **耗时**：总 wall **67.18 s（1.12 min）**（UTC 09:50:42Z→09:51:49Z）。分项：static sanity 0.182 s；setup/RA/TA/pools 1.931 s；selection repro 0.112 s；archive verify + recovery 1.321 s；consensus construction 0.009 s；det prepare S1–S3 13.243 s；det SBW S4 + eval flow 46.746 s；consensus init（gauge/DLT fallback/mapping/FD/init 权重/preBA eval）0.504 s；main direct S4 + eval flow 15.524 s（其中 comp0 S4 6.38 s、comp1 S4 8.89 s）；analysis 0.330 s；cleanup 0.001 s。
- **CPU/RSS**：进程 CPU 均值 99.50% / 峰值 129.0%（4 线程约束内）；系统 CPU 均值 10.58% / 峰值 26.8%；RSS 均值 162.66 MB / 峰值 177.18 MB（Peak WSet 177.87 MB）；CPU user 61.42 s + sys 5.55 s；纯 CPU、无 GPU。
- **清理**：脚本清理 `work/experiments/EXP-057_tmp/inner_tmp/{gt_ETs.csv,th_ETs.csv}` 共 2 文件 5,559 B，删除 `EXP-057_tmp`；本报告生成后已人工确认无 `EXP-057_tmp` 残留，无 `__pycache__` 新写入。
- **完整性**：受保护目标（`work/featureout`、`data`、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/INITIAL_REVIEW.md`、`EXPERIMENT_SESSION.md`、`EXPERIMENT_LOG.md`）+ 只读 EXP-033–056 全部产物 + EXP-057 prereg/script 共 **441 文件** 运行前后 size/mtime_ns/sha256 全部一致（`all_unchanged=True`，added/removed/changed 均为空）；脚本运行期间 `EXPERIMENT_LOG.md` 未改（脚本后由本会话仅追加 EXP-057 一行）。未提交 Kaggle，未改核心代码/源数据/受保护文件。
- **异常与失败尝试披露**：
  1. 首次运行于 UTC 09:49:34Z 启动，在 fresh SBW_det 复现、共识初值构造/权重计算/preBA CSV 写出后，调用 `M56.summarize_eval_056(ev_pre, nodes_by_comp)` 时因该函数只接受 1 个参数抛 `TypeError` 中止（尚未运行直接 S4、未写结果 JSON）。修正为 `M56.summarize_ev_056(ev_pre, nodes_by_comp)` 后重跑；预注册文件未修改（sha 起止一致 `53a7ce44…`）；最终干净运行 09:50:42Z→09:51:49Z，所有结果仅来自最终干净运行。失败尝试产生的临时目录与文件已被下次运行清理；preBA CSV sha 与存档相同。
  2. 稳定 gauge 旧 trace 公式在 comp1 初值（1.708e-6°）与两分量终态（1.207e-6° / 1.708e-6°）出现量化伪影；实际矩阵差 0 / ≤5.26e-16，稳定 geodesic 0 / ≤2.20e-14°。已按预注册以稳定几何检查判决，旧 flag 完整保留。
  3. 脚本中 `res["direct_s4"]["per_scene"]` 因复用了 `M56.summarize_eval_056` 输出（不含 `per_gt_scene` 字段）而写为空 `{}`；逐场景完整指标/连续误差已保存在 `runs.Consensus_Direct_SBW.{centers_summary,metric_summary,rotation_eval}` 中，本报告 §5 的逐场景数据即从该记录读取，不影响任何计算/判据/CSV。此为分析输出字段的小缺陷，未事后修改结果 JSON。

---

## 11. 产出文件与复现命令

`work/experiments/` 下 EXP-057 产物：
- `EXP-057_consensus_direct_sbw.py`（123,960 B；sha256 `7d5a581c7e09d2c1384d5f5beb9bdf17332a27ea61575011a386cce973c2abc0`）
- `EXP-057_preregistration.json`（20,038 B；sha256 `53a7ce4457b4467585a98933ef2531abf04c4fc262b8721fd513a64efdcbf1d0`）
- `EXP-057_results.json`（1,099,107 B；sha256 `473dc27ed2dd7ddbf9d3831a96bd2615cfe1b851e06fac8b39e5ce4f50644de8`）
- `EXP-057_analysis.log`（15,768 B；sha256 `c88e691566d30ff3f4e234be49dbbc453c408082bec419a2a2ae3f957e5ec1a6`）
- `EXP-057_runs_summary.csv`（3,924 B；2 行；sha256 `6e2e1607e209962391029e5e0604d613d01498f0cc958c17a6bd2c5ec9090407`；行：SBW_det_repro、Consensus_Direct_SBW）
- 提交 CSV（均 22 行 = 19 有效位姿 + 3 NaN outliers，GT-free cluster0/1）：
  - `EXP-057_submission_SBW_det_repro.csv`（3,794 B；sha256 `81271fd4a5b0bb8fa3ce8eb3bda5b97fa109f95d92f44d0bd01bb07fb6efbd33`，与 EXP-048 SBW_det 相同）
  - `EXP-057_submission_ConsensusInit_preBA.csv`（3,797 B；sha256 `d144bb8f9e30f6b35dbcb473c43bf65b08578c7e20ef9f03ee20a402279e0dbc`，与 EXP-056 preBA 相同）
  - `EXP-057_submission_Consensus_Direct_SBW.csv`（3,797 B；sha256 `001600bdd52757d3bbd6fb8f4728001e8d3771e93c76814c7f3f0d09103f6679`；主变体）
- `EXP-057_report.md`（本报告）
- `learning/experiments/EXPERIMENT_LOG.md`（追加 EXP-057 一行，状态“已完成，结果待讲解”）

复现命令（项目根目录 PowerShell）：
```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'; $env:OPENBLAS_NUM_THREADS='4'; $env:NUMEXPR_NUM_THREADS='4'
.\tools\run_env.ps1 work\experiments\EXP-057_consensus_direct_sbw.py
```
（要求 `EXP-057_preregistration.json` 存在；脚本自动清理/重建 `EXP-057_tmp`。）

---

## 12. 一句话结论

从 EXP-056 精确复现的 5-seed 共识初值跳过 S1–S3、直接进入固定初始 V2+SBW 权重的单阶段加权 S4（两分量 280/449 次 status=2 收敛、稳定 gauge/FD/覆盖/pair 全过）得到 **57.5342/40.3846/100（A=21）、relRMS 0.8446%、rotMed 0.3483°、低支持6 32.176 mm、全体19 30.024 mm**：metric 与 SBW-2000 持平，relRMS/absRMS/relMed、低支持6、最差中心/旋转改善，但未保留初值 0.7685% 的全部中心优势且 rotMed 仍差于 SBW_det 0.3282°；相对 EXP-056 全阶段 BA 则 +1 hit、relRMS −0.0450 pp、旋转略差；按预注册判据为 **partial_positive**，推荐主候选仍为 **EXP-048/049 SBW-2000**。
