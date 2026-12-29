# EXP-056 报告：Consensus-Init SBW —— 5-seed GT-free 共识初始化 + SBW-2000 BA 精修（ETs）

- 状态：**已完成，结果待讲解**
- 日期：2026-12-25（最终干净运行 UTC `2026-12-25T09:25:00Z` → `2026-12-25T09:27:05Z`）
- 数据：ETs（22 图；2 个 GT-free 分量：comp0 `another_ET` 10 图、comp1 `ET` 9 图；3 张离群图无位姿；19 有效相机）
- 运行环境：纯 CPU 4 线程（`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`、`cv2.setNumThreads(4)`）；无 GPU、无外部权重、无 Kaggle 提交
- 预注册：`work/experiments/EXP-056_preregistration.json`（14,867 B；sha256 `6033209fcc216b6c9084ab6d626f1a8d625acafb01b3316f7de6067fed0fd351`；在加载数据/任何 EXP-056 BA 或 metric 计算前写入并冻结，运行起止一致；脚本内未改判据）
- 脚本：`work/experiments/EXP-056_consensus_init_sbw_ba.py`（115,483 B；sha256 `5c99df85556bc89687c2e1b1997e9ccc04b19a08c0b35b9432b3c8f745915f0e`，运行起止一致）
- 产物：`EXP-056_results.json`（1,266,488 B；sha256 `24f81496d5ea3aa549494080152e2f894d5e3b465a4acb65d31654e5be62df60`）、`EXP-056_analysis.log`（16,688 B；sha256 `f8678105902f18409a495d3b92cf5f2581e1324a78e7f84718083f36ac7f2bec`）、`EXP-056_runs_summary.csv`（6,267 B；4 行；sha256 `dbe2f11cc528f0a778cd99ab312406ad4ab9b998c5af8903a663b15850041ef1`）、`EXP-056_submission_*.csv`（5 个）、本报告
- 总 wall：**125.29 s（2.09 min，优于 6–10 min 目标）**；进程 CPU 均值 99.82% / 峰值 129.0%；系统 CPU 均值 11.48% / 峰值 25.0%；RSS 均值 162.50 MB / 峰值 177.84 MB（Peak WSet 179.40 MB）；CPU user 112.22 s + sys 13.00 s
- GT 使用：GT labels/thresholds 仅用于官方 `third_party/metric.py` 评分、连续中心/旋转评估、逐相机/低支持/spread 评估和 Horn 诊断；**5-seed 对齐、共识中心/旋转/内参、gauge 归一化、初值点选择/fallback 触发、BA、权重/停止全部 GT-free**，GT 未参与任何选解/选初始化/调参。

---

## 0. 核心结论

1. **基线、存档核对与解恢复全部通过（差 0）**：
   - 静态 sanity（orientation / pycolmap SIMPLE_RADIAL 公式 max diff 5.68e-14 px / 合成 radial BA / pinhole 等价）全过；RA/TA/pools 复现通过（RA 中位 1.4810°、keep_edges=57）。
   - fresh 选择复现 det + 5 seeds（101/202/303/404/505）共 12/12 分量与存档 obs/sha16 完全一致（det 10097/8691；101 8376/7410；202 8338/7471；303 8392/7474；404 8311/7444；505 8266/7422）。
   - 7 个存档提交 CSV（EXP-041 C1 det；EXP-048 SBW det + 101/202/303；EXP-049 SBW 404/505）sha256、格式、官方 metric 重算（score/mAA/clusterness/A/逐阈值 hits）、连续中心/旋转重算与存档差 0（<1e-6/1e-8）全部通过。
   - 6 个解档案（参考 SBW_det + 5 个 SBW seeds）位姿/内参恢复全部完整合法：位姿来自 results JSON `poses_final` 并与 CSV 交叉核对（差 <1e-6）；`k_per_node` 与 `f_ratio_per_node × base.Kinfo.f` 恢复的 f_final 与存档 `f_final_stats` 差 0.0；旋转正交误差 ≤9.99e-16、det_min=1.000000；5 seeds k 范围 comp0 [−0.0069,+0.0166]、comp1 [−0.1460,−0.1018]，f/f0 范围 comp0 [0.9964,1.0061]、comp1 [0.9495,0.9753]。
   - **fresh 确定性 SBW_det 复现与存档逐项一致**：S1–S4 nfev comp0 `[4,5,94,150]`、comp1 `[4,21,474,1475]`，status 全 2 非 cap；score/mAA/A/cluster/absMed/absRMS/relMed/relRMS/rotMed 差 **0.0**；S4 cost 差 0.0；提交 CSV sha256 `81271fd4…` 与存档相同；`det_repro.passed=True`、gate=True。

2. **5-seed GT-free 共识构造（对齐合法、GT-free）**：
   - 成员 = 5 个 EXP-049 SBW-2000 seed 解（101/202/303/404/505）；参考帧 = 确定性 SBW-2000 存档位姿（参考本身不参与共识，仅作 Umeyama 对齐目标）。
   - 逐分量 Umeyama Sim(3)（强制 det(Q)=+1）：5 个 seed 对齐尺度 s∈[0.99766,1.00535]；对齐残差 RMS comp0 1.63–2.21 mm、comp1 1.96–3.93 mm（相对参考场景 RMS 半径 0.19–0.51%）；所有 `det(Q)=+1.000000`。
   - 逐相机共识（中心=5 对齐中心中位数；旋转=SO(3) chordal mean `project_so3(ΣR)`；内参=5 seed f/k 中位数、cx/cy 固定先验中心）：旋转正交误差 1.11e-15、det 误差 8.88e-16；chordal 与 Markley 四元数均值差 max 1.71e-6°、mean 4.60e-7°。理想平均合法。
   - 共识 vs SBW_det：comp0 中心差 median/max **1.398/2.066 mm**、旋转差 **0.1303/0.1459°**；comp1 中心差 **2.016/4.245 mm**、旋转差 **0.2741/0.3116°**。5-seed 相对共识的 scatter（RMS）comp0 中心 1.038 mm（max 2.094）/旋转 0.0771°（max 0.1678），comp1 中心 1.635 mm（max 3.345）/旋转 0.2570°（max 0.2790）。
   - 共识内参（中位数）comp0 k∈[−0.0069,+0.0166]（mean 0.004）、4 个正 k、6 个近零/负；comp1 k∈[−0.1460,−0.1018]；f/f0 comp0 [0.9964,1.0061]、comp1 [0.9495,0.9753]；与 det 差 |Δk|≤0.020、|Δf/f0|≤0.0074。逐相机表见 §3/附录。

3. **共识初值检查与预注册 fallback**：
   - gauge 归一化（root 中心=0、gauge 坐标=gval、root 旋转固定为共识 root 旋转）：comp0 shift=[0.076,−0.507,1.146] mm、s_g=0.999689；comp1 shift=[−0.066,−0.060,0.558] mm、s_g=1.000375；两分量 root 残差 0.0、gauge 坐标误差 0.0、旋转正交/det 合法。
   - 初始 3D 点优先使用 fresh SBW_det 最终点 `X_det`（每分量 2000 tracks，同 obs 顺序）：
     * **comp0 未触发 fallback**：X_det 在共识相机/内参下 obs median **1.5267 px**、RMS 2.3795 px、p90 2.5211 px、max 66.75 px（>8px 0.436%）；track RMS median 1.6624 px；minDepth 0.6602、非正深度 0；r0_sq=0.111132；x0 在 bounds 内（下/上 margin 0.399/0.388）；source=`det_SBW_final_X`。
     * **comp1 触发预注册 fallback（reason=`median_gt_3.0`，X_det 下 obs 中位重投影 >3.0 px）**：按预注册固定规则改用共识相机/内参 DLT 重三角化全部 2000 tracks（radial 10 次不动点反畸变 + EXP-035 `dlt_solve_normalized`；1982 条全观测 DLT 通过，18 条由 2-view pair 候选修复，0 条仍不合法）；重三角化后 obs median **0.4707 px**、p90 1.6076 px、RMS 4.6604 px（含极少数重尾，max 198.79 px，>8px 0.967%）、track RMS median 0.5331 px；minDepth 1.0037、非正深度 0；r0_sq=0.082485；x0 在 bounds 内（margin 0.264/0.490）；fallback 后不再触发；source=`dlt_fallback_consensus_cameras_intrinsics`。**未按 metric 选择，完全按预注册阈值触发。**
   - 共识初值（pre-BA，仅报告，不用于选择）GT 评估：**score 51.4286% / mAA 34.6154% / cluster 100% / A=18/52**；absMed **23.246 mm**、absRMS **31.565 mm**、relMed 0.5923%、**relRMS 0.7685%**、rotMed **0.3782°**；低支持 6 相机均值 **26.795 mm**、全体 19 相机均值 27.692 mm；最差中心 `an006` 57.79 mm、最差旋转 `et008` 0.7729°。
   - 解读：共识初值本身**中心精度很好**（relRMS 0.7685% 优于 SBW_det 0.8610% 与 EXP-043 M2 0.7844%，absMed 23.246 mm），但**旋转较差**（0.3782° vs SBW_det 0.3282°）、Horn 离散命中少（A=18 vs 21，−3 hits，全部来自 ET 场景 0.008/0.02 m 阈值）。

4. **主变体 ConsensusInit_SBW_det（确定性，唯一改变=S1 初值）**：
   - **收敛/阶段**：两分量全部 4 阶段 `success=True, status=2`、非 cap；S4 nfev comp0 **297/4800**、comp1 **460/4800**（S1–S3 nfev：comp0 `[4,8,233]`、comp1 `[3,36,70]`）。与 SBW_det 的 `[4,5,94,150]/[4,21,474,1475]` 相比路径明显改变（comp0 S3 更多、comp1 S3 更少且 S4 更少）。
   - **Jacobian/FD、深度、bounds、gauge 物理残差**：全阶段解析 Jacobian FD 最大相对误差 **4.89e-9 / 4.36e-9**（≤5e-8 全过）；深度全正（minDepth 0.6588 / 1.0079）；|k|≤0.1307、f/f0∈[0.9471,1.0036] 未碰界；加权 obs RMS 1.2266 / 1.3780 px、未加权 obs RMS 1.8977 / 2.6486 px、track RMS 1.8970 / 2.5658 px；S4 最终 cost **6478.8030 / 6486.0280**（SBW_det 6471.6538 / 6480.3970，均略高 +7.15/+5.63，即落在略差的邻近局部最优）。
   - **覆盖/权重/SBW**：全部 2000 tracks/分量与全部 obs（10097/8691）保留；零观测相机 0；min obs/相机 161/539；pair 覆盖 45/45 & 36/36 不降；基础 V2 guard 0、base min frac 0.99445/0.98906；α comp0 [0.8721,2.0000]（mean 1.2344，5 升 5 降，2 次上限 clip）、comp1 [0.9360,1.4060]（mean 1.0782，4 升 4 降，0 clip）；缩放权重有限正、scaled frac min 0.86857/0.92995、scaled 每 track 正权重 ≥4/3；clusterness 100%；CSV 格式校验通过。
   - **⚠ 继承的 gauge_ok 数值伪影导致 M48 gate 失败**：comp1 继承的 `finalize_info_044` gauge_ok 检查用 trace 形式 `arccos((trace(R)−1)/2)` 比较最终 root 旋转与 init root 旋转，因浮点 arccos 在 1 附近量化下限，读出 `root_rotation_change_deg = 1.7075e-6° > 1e-9°` 而判 `gauge_ok=False`；但实际最终 root 旋转与 init root 旋转矩阵 max abs 差仅 **1.11e-15**（稳定公式 geodesic **5.59e-14°**），root 中心=0、gauge 坐标误差=0。comp0 该读数恰为 0.0（实际 max abs 差 2.22e-16、稳定 geodesic 1.30e-14°）。因此 `ok_ba_converged=False`（其余条件 conv_final/finite/cost_decreased/reproj_improved/depth/constraints 全为 True）、`strict_converged_all_stages=False`、`M48.gate_sbw_048.run_gate_ok=False`、`run_gate_main=False`。覆盖/配对/CSV/clusterness 均通过。按预注册冻结规则如实记为 gate 未通过（未修改继承代码/阈值救结果）。
   - **主变体 GT 评估**：**score 55.5556% / mAA 38.4615% / cluster 100% / A=20/52**；absMed **25.096 mm**、absRMS **36.693 mm**、relMed 0.5694%、**relRMS 0.8896%**、rotMed **0.3376°**；提交 CSV sha256 `03a5af6b…`。
   - **相对 SBW_det 存档（57.5342/40.3846/100、relRMS 0.8610%、rotMed 0.3282°）**：Δscore **−1.9787 pp**、ΔmAA **−1.9231 pp**（ΔA **−1 hit**）、ΔabsMed **+0.143 mm**、ΔabsRMS **+1.019 mm**、ΔrelRMS **+0.0285 pp**（变差）、ΔrotMed **+0.0094°**（变差）；低支持 6 相机均值 **32.647 vs 34.089 mm（ratio 0.9577，6/6 改善）**、最差中心 `et004` 68.28 vs 69.78 mm（改善）、最差旋转 `et008` 0.6171° vs 0.6673°（改善）、逐相机中心 12/19 改善、旋转 10/19 改善；但全体 19 相机均值 31.118 vs 30.510 mm（ratio 1.0200 变差），非低支持 comp0 高观测相机（an001–an004、an007）明显变差拉低总体。
   - **跨解 spread（7 解 = det+5 seeds+共识 BA final vs 6 解 = det+5 seeds，参考 SBW_det）**：低支持 6 相机 rel spread ratio **0.9850**、rot ratio **0.9325**；全体 19 相机 rel ratio **1.0151（略增）**、rot ratio **0.9460（降）**；非低支持 13 相机 rel ratio 1.0438。

5. **初值 vs BA 精修分解（GT eval-only；4 个状态）**：

   | 状态 | score % | mAA % | A/52 | absMed mm | absRMS mm | relMed % | relRMS % | rotMed ° | 低支持6均值 mm | 全体19均值 mm | 最差中心 mm | 最差旋转 ° |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
   | 原 pinhole jointR 初值（pre-BA） | 34.9206 | 21.1538 | 11 | 30.639 | 49.113 | 0.781 | 1.1604 | **0.3038** | 42.551 | 41.831 | et007 98.12 | et008 0.8086 |
   | **SBW_det 存档/fresh 最终** | **57.5342** | **40.3846** | **21** | **24.953** | **35.674** | 0.5887 | **0.8610** | 0.3282 | 34.089 | 30.510 | et004 69.78 | et008 0.6673 |
   | 5-seed 共识初值（pre-BA） | 51.4286 | 34.6154 | 18 | **23.246** | **31.565** | 0.5923 | **0.7685** | 0.3782 | **26.795** | **27.692** | an006 57.79 | et008 0.7729 |
   | **ConsensusInit BA 最终** | 55.5556 | 38.4615 | 20 | 25.096 | 36.693 | **0.5694** | 0.8896 | 0.3376 | 32.647 | 31.118 | et004 68.28 | et008 0.6171 |

   - **初始化本身效应**：共识初值 vs 原 pinhole 初值：score +16.51 pp、relRMS −0.3919 pp、absRMS −17.5 mm、rotMed +0.0744°（旋转更差）；共识初值 vs SBW_det 最终：score −6.11 pp、relRMS **−0.0926 pp（中心更优）**、rotMed **+0.0500°（旋转更差）**。
   - **BA 精修效应**：原初值 → SBW_det：score **+22.61 pp**、relRMS **−0.2993 pp**（中心大幅改善）、rotMed +0.0244°（略差）；共识初值 → 共识 BA：score +4.13 pp、A +2 hits、rotMed **−0.0406°（旋转改善）**、但 relRMS **+0.1211 pp（中心变差，0.7685→0.8896%）**、absMed +1.85 mm。**共识初值的中心优势在共享 S1–S3 + V2/SBW S4 精修中被拉走（向确定性 SBW 的 S3/S4 吸引域移动），旋转虽有改善但不足以超过确定性 SBW；最终落在略差的目标值局部最优（最终 cost 更高）。**

6. **LOO 稳健性（不替代主结果）**：
   - 5 个 leave-one-seed-out 共识几何差异（vs 5-seed 全共识）：comp0 dC median 0.329–0.433 mm（max 0.572–0.796）、dR median 0.008–0.027°（max 0.020–0.072°）、|Δk|max 0.0013–0.0017；comp1 dC median 0.551–0.810 mm（max 1.558–2.051）、dR median 0.022–0.110°（max 0.035–0.118°）、|Δk|max 0.0013–0.0031。共识对删去单个 seed 稳定（成员差异小）。
   - 预固定 2 个 LOO BA fold（elapsed<300s 条件满足）：
     * `LOO_drop404`：S1–S4 nfev comp0 `[4,8,221,274]`、comp1 `[3,21,137,521]`，status 全 2；gate **True**；score **55.5556% / mAA 38.4615% / A=20**，relRMS **0.8889%**，rotMed **0.3355°**，absMed 24.944 mm，低支持 6 均值 32.342 mm；最差中心/旋转 et004/et008。
     * `LOO_drop505`：nfev comp0 `[4,8,203,295]`、comp1 `[4,19,127,489]`，status 全 2；gate **False**（与主变体相同的 comp1 继承 gauge_ok 数值伪影：flag 1.2074e-6°）；score **55.5556% / mAA 38.4615% / A=20**，relRMS **0.8912%**，rotMed **0.3357°**，absMed 24.720 mm，低支持 6 均值 32.349 mm。
     * 两个 LOO fold 结果与主变体几乎相同（score/mAA/A 完全一致，relRMS 0.889–0.891%、rotMed 0.3355–0.3357°），均未超过 SBW_det（57.53/40.38、0.8610%、0.3282°）→ **Consensus-Init 的负效应在删去任一 holdout seed 后稳定**。两个 LOO 的 comp1 均再次触发 `median_gt_3.0` fallback（drop303 几何 fold 的 comp1 init median 2.658 px 未触发，但未跑该 fold 的 BA）。

7. **Horn 命中诊断（EXP-047 口径，GT eval-only）**：
   - 主变体 vs SBW_det：**ΔA = −1**，仅 `another_ET` 的 0.04 m 阈值 hits **8→7**；`ET` 所有阈值 hits 完全不变（0.04=8；beyond 合计 12→12）；`another_ET` beyond 合计 9→8。另一场景另一阈值无变化。
   - `another_ET` 0.04 m 最佳三元组切换：SBW_det `[an006, an002, an010]` → main `[an002, an008, an005]`。0.04 m 阈值交叉相机 3 个：
     * `an006` out→in（Horn 残差 36.560 → 57.852 mm），GT abs 57.01 → **52.29 mm（改善）**，GT rot 0.1827→0.1814°；
     * `an007` in→out（46.984 → 34.691 mm），GT abs 32.16 → 35.34 mm（变差），rot 0.1656→0.1925°；
     * `an003` out→in（29.246 → 65.924 mm），GT abs 47.62 → 56.09 mm（变差），rot 0.2391→0.3016°。
   - 连续指标同向支持 `another_ET` 变差：main vs SBW_det 场景 relRMS `another_ET` **0.9499% vs 0.8901%**（absRMS 37.283 vs 34.935 mm 变差）；`ET` **0.8174% vs 0.8276%**（absRMS 36.027 vs 36.478 mm 略好）。因此 −1 hit 与 `another_ET` 连续中心退化一致，单 hit=1.9231 pp 且交叉相机有改善/恶化混合，按 EXP-047 口径不把单 hit 过度解读为纯几何变化，但整体方向明确为退化。
   - 共识初值 pre-BA vs SBW_det：ΔA=−3（ET 0.008 m 5→3、0.02 m 6→5；another_ET beyond 净 0），说明共识初值的离散低分主要来自 Horn 阈值边界而连续中心更好。

8. **预注册判定：`overall_verdict = negative`**。`sanity_alignment_init_ok=True`；`run_gate_main=False`（comp1 继承 gauge_ok 数值伪影；物理 gauge/深度/FD/覆盖均通过）；`strong_a=False, strong_b=False → strong_positive=False`、`partial_positive=False`；`negative=True`（gate 未过 + metric 严格更差且 relRMS 变差 +0.0285 pp 超 0.020 pp 显著阈值）。**即使忽略该 gauge 数值伪影，主变体仍因 metric 与连续中心变差而判 negative**。按预注册规则，**保留 EXP-048/049 SBW-2000 为推荐确定性主候选**（57.5342/40.3846/100、relRMS 0.8610%、rotMed 0.3282°；5-seed 均值 55.0482/38.0769/0.7938%）；Consensus-Init SBW 不建议作为主配置。

---

## 1. 假设、预测与预注册设计

预注册在真实 EXP-056 BA / metric 计算前写入 `EXP-056_preregistration.json`（sha256 `6033209f…`，运行起止一致），完整内容存入 `EXP-056_results.json.meta.pre_registration`。规则冻结、无网格、无 GT 调参。

| 假设 | 预注册预测 | 结果 |
|---|---|---|
| **H0 基线/存档/解恢复** | 静态 sanity、RA/TA/pools、选择 12/12、7 个存档 CSV（sha/格式/metric/中心旋转）通过；fresh SBW_det 与存档逐项一致（nfev/cost/CSV sha/metrics）；5 seeds 位姿/内参完整合法 | **全部通过**（差 0；FD max 4.89e-9；CSV sha 相同） |
| **H1 共识初值进入更优盆地** | 5-seed 共识初值（中心中位、旋转 chordal mean、f/k 中位）经 gauge 归一化后作为 S1 初值，同一 S1–S4 SBW 精修应保持/改善中心并提升旋转，使 metric/连续误差优于 SBW_det | **不支持**：共识初值本身中心好（relRMS 0.7685%）但旋转差（0.3782°）；BA 后 relRMS 变差到 0.8896%、rotMed 0.3376° 仍差于 0.3282°，metric 55.56/38.46（−1 hit），最终 cost 更高 |
| **H2 初始化效应可解释** | 分解“初始化本身效应”与“BA 精修效应”，看改善/退化落点 | **支持**：原初值→SBW 精修大幅改善中心；共识初值→BA 改善旋转（−0.0406°）与 Horn 命中（+2 hits）但损失中心（relRMS +0.1211 pp）；最终成为邻近但更差的局部最优 |
| **H3 Horn 离散解释** | ±1 hit 由 Horn 三元组/阈值边界与连续误差共同决定 | **支持**：−1 hit 来自 another_ET 0.04 m，三元组切换，3 个交叉相机（GT abs 有改善也有恶化），与 another_ET 连续 relRMS 退化方向一致 |
| **H4 LOO 稳健性** | 删去任一 seed 共识几何稳定；LOO BA 结果应接近主变体，不替代主结果 | **支持**：几何差异小；LOO drop404/drop505 均 55.56/38.46/A=20、relRMS 0.889/0.891%、rotMed 0.3355/0.3357° |

**固定设计摘要**：
- 复用 EXP-048 只读模块（加载 EXP-046/045/044/041/040/039/038/037/035/034/033）；`PRIMARY_CFG`=`staged_fk_scaled_centered`（sqc per-image f+k），`trf + soft_l1 f_scale=4px + x_scale='jac' + xtol=ftol=gtol=1e-7`，bounds 不变。
- 解恢复：5 个 SBW-2000 seeds：101/202/303（EXP-048）、404/505（EXP-049）；参考 = EXP-048 SBW_det。位姿取档案 `poses_final` 并核对 CSV；内参取档案 `k_per_node`、`f_ratio_per_node × f0`（f0=base.Kinfo f）。
- 共识：逐分量 Umeyama Sim(3)（with_scale=True，det(Q)=+1）对齐至参考；center=5 对齐中心逐坐标中位；rotation=`project_so3(Σ R_k')`（chordal mean）；f,k=5 seed 中位（cx/cy 固定先验）。
- gauge 归一化：`shift=C_cons[root]`，`C_init=s_g*(C_cons−shift)`，`s_g=gval/C_shifted[g,a]`；`R_init=project_so3(R_cons)`；gauge_fixed=(g,a,gval) 与 pinhole 基线完全相同；root 旋转为旋转 gauge。
- 初始点：fresh SBW_det 最终点 `X_det`；几何检查后按固定 fallback 阈值（任一深度 ≤1e-6 或非有限，或 obs 中位重投影 >3.0 px，或 >5% obs 误差 >8 px）决定是否 DLT 重三角化（全观测 DLT；失败则全 2-view pair 正深度候选中位误差最小）。
- 主变体：unweighted S1 cap60（intr only）/ S2 cap150（pose+points）/ S3 cap1500（joint all）→ S3 后 V2 权重（EXP-040/041 代码）→ SBW α（M48 `make_sbw_weights_048`）→ weighted S4 cap4800；仅 S1 初值替换为共识初值（r0_sq 由共识初值经未改公式重算）。
- LOO：几何 5 折全算；BA 预固定 drop404/drop505，若主流程后 elapsed<300 s 则运行；不参与主判定。

---

## 2. 基线核对、存档验证与解恢复

| 检查项 | 本次结果 | 判定 |
|---|---|---|
| 静态 sanity（orientation / SIMPLE_RADIAL 公式 / 合成 radial BA / pinhole 等价） | 全通过（公式 max diff 5.68e-14 px） | ✅ |
| RA/TA/tracks pool | RA 中位 1.4810°、keep_edges=57、pools_ok | ✅ |
| 选择复现（det + 5 seeds） | 12/12 分量 obs/sha16 一致 | ✅ |
| 7 存档 CSV 校验 | sha/格式/官方 metric/中心旋转/逐阈值 hits 差 0，7/7 通过 | ✅ |
| 5+1 解恢复（位姿/内参/合法性） | 6/6 通过；f_final_stats 差 0.0；ortho ≤9.99e-16；det_min 1.0 | ✅ |
| Fresh SBW_det 复现 | S4 nfev 150/1475、status 2/2、cost 6471.6538/6480.3970（差 0）、score 57.5342/mAA 40.3846/A=21、relRMS 0.8610%、rotMed 0.3282°、CSV sha 相同 | ✅ |
| Fresh S1–S3/V2 vs 存档 C1 det | passed=True（nfev `[4,5,94]`/`[4,21,474]`） | ✅ |

**存档核对汇总（GT eval-only 重算与存档一致）**：

| Run | score % | mAA % | A/52 | absMed mm | relRMS % | rotMed ° | CSV sha16 |
|---|---:|---:|---:|---:|---:|---:|---|
| C1_det（EXP-041） | 57.5342 | 40.3846 | 21 | 25.166 | 0.8717 | 0.2996 | `4087ba46…` |
| SBW_det（EXP-048） | 57.5342 | 40.3846 | 21 | 24.953 | 0.8610 | 0.3282 | `81271fd4…` |
| SBW_seed101 | 61.3333 | 44.2308 | 23 | 20.745 | 0.7337 | 0.3182 | `63730a19…` |
| SBW_seed202 | 53.5211 | 36.5385 | 19 | 26.025 | 0.7660 | 0.3511 | `e0b894dd…` |
| SBW_seed303 | 55.5556 | 38.4615 | 20 | 22.978 | 0.8107 | 0.2645 | `1474d785…` |
| SBW_seed404 | 49.2754 | 32.6923 | 17 | 24.518 | 0.8649 | 0.4147 | `080f13fc…` |
| SBW_seed505 | 55.5556 | 38.4615 | 20 | 24.848 | 0.7935 | 0.4283 | `b2e6fc67…` |

**解恢复来源**：位姿 = 各 run 的 `poses_final`（与 CSV 交叉校验：center/rotation max abs diff <1e-6）；内参 = `runs.<tag>.ba.<comp>.k_per_node` 与 `f_ratio_per_node × base.Kinfo[node].f`；每相机 cx/cy 保持 `base.Kinfo` 先验中心；每个 seed 19 相机完整、k∈[−0.146,0.0166]、f/f0∈[0.9478,1.0061]。存档 JSON 不含 3D 点坐标，故按预注册用 fresh SBW_det 重跑得到 `X_det`（2000 tracks/分量）作为首选初值点，未修改任何存档。

---

## 3. GT-free 5-seed 共识构造

### 3.1 对齐（各 seed → 参考 SBW_det，逐分量 Umeyama Sim(3)，det(Q)=+1）

| 成员 | comp | s | det(Q) | 对齐残差 RMS mm | max mm | 相对残差 % |
|---|---|---:|---:|---:|---:|---:|
| SBW_seed101 | 0 | 1.003108 | +1.000000 | 2.21 | 4.21 | 0.2591 |
| SBW_seed202 | 0 | 1.000689 | +1.000000 | 1.63 | 2.94 | 0.1912 |
| SBW_seed303 | 0 | 1.000704 | +1.000000 | 1.72 | 2.79 | 0.2021 |
| SBW_seed404 | 0 | 0.999282 | +1.000000 | 1.88 | 2.81 | 0.2204 |
| SBW_seed505 | 0 | 1.001412 | +1.000000 | 1.64 | 2.18 | 0.1925 |
| SBW_seed101 | 1 | 0.997659 | +1.000000 | 3.80 | 7.92 | 0.4929 |
| SBW_seed202 | 1 | 0.998870 | +1.000000 | 2.97 | 5.55 | 0.3856 |
| SBW_seed303 | 1 | 1.000388 | +1.000000 | 3.93 | 8.80 | 0.5094 |
| SBW_seed404 | 1 | 1.003814 | +1.000000 | 2.39 | 4.45 | 0.3104 |
| SBW_seed505 | 1 | 1.005345 | +1.000000 | 1.96 | 3.00 | 0.2535 |

参考场景 RMS 半径（SBW_det）：comp0/comp1 见 `results.consensus.reference_scene_scales_m`。所有 Q 为 proper rotation（det=+1）；对齐残差 comp0 1.6–2.2 mm、comp1 2.0–3.9 mm，远小于场景尺度。

### 3.2 共识聚合与差异

- 旋转 chordal mean vs Markley 四元数均值：max 1.708e-6°、mean 4.603e-7°；正交误差 1.11e-15、det 误差 8.88e-16。
- 共识 vs SBW_det：comp0 中心差 median/max 1.398/2.066 mm、旋转 geodesic median/max 0.1303/0.1459°；comp1 中心差 2.016/4.245 mm、旋转差 0.2741/0.3116°。
- 5-seed 相对共识的 scatter（逐相机 5 对齐解 RMS）：comp0 中心 median 1.038 mm（max 2.094）、旋转 median 0.0771°（max 0.1678）；comp1 中心 median 1.635 mm（max 3.345）、旋转 median 0.2570°（max 0.2790）。
- 内参共识范围：comp0 k∈[−0.0069,+0.0166]（均值为正小量）、s=f/f0∈[0.9964,1.0061]；comp1 k∈[−0.1460,−0.1018]、s∈[0.9495,0.9753]；全部合法并按 sqc 映射（s_col=s+q·r0_sq、q_col=s·k，r0_sq 由共识初值重算）放入 bounds 内。

### 3.3 共识逐相机相机参数（19 相机）

| 相机 | c | 中心差 vs det mm | 旋转差 vs det ° | k_cons | k_det | Δk | f/f0 cons | f/f0 det | 5-seed k 范围 | 5-seed f/f0 范围 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| another_et001 | 0 | 1.54 | 0.1354 | +0.0085 | +0.0167 | −0.0082 | 0.9990 | 0.9981 | [+0.0072,+0.0101] | [0.9978,1.0006] |
| another_et002 | 0 | 1.26 | 0.1459 | +0.0063 | +0.0069 | −0.0006 | 0.9999 | 1.0001 | [+0.0028,+0.0084] | [0.9984,1.0008] |
| another_et003 | 0 | 0.96 | 0.1163 | +0.0117 | +0.0181 | −0.0064 | 0.9979 | 0.9958 | [+0.0069,+0.0132] | [0.9964,1.0002] |
| another_et004 | 0 | 0.61 | 0.1347 | −0.0008 | −0.0050 | +0.0043 | 1.0001 | 1.0005 | [−0.0069,−0.0004] | [0.9989,1.0016] |
| another_et005 | 0 | 0.42 | 0.1423 | +0.0050 | +0.0100 | −0.0051 | 0.9993 | 0.9990 | [+0.0032,+0.0068] | [0.9979,1.0011] |
| another_et006 | 0 | 0.94 | 0.1251 | +0.0030 | +0.0046 | −0.0016 | 0.9979 | 0.9982 | [−0.0017,+0.0071] | [0.9971,1.0010] |
| another_et007 | 0 | 2.07 | 0.1159 | +0.0060 | +0.0046 | +0.0014 | 1.0002 | 0.9982 | [−0.0015,+0.0146] | [0.9979,1.0019] |
| another_et008 | 0 | 1.68 | 0.1260 | +0.0097 | +0.0091 | +0.0006 | 1.0002 | 1.0022 | [+0.0061,+0.0166] | [0.9995,1.0040] |
| another_et009 | 0 | 1.76 | 0.1190 | −0.0007 | −0.0054 | +0.0048 | 1.0002 | 1.0009 | [−0.0069,+0.0029] | [0.9964,1.0018] |
| another_et010 | 0 | 1.69 | 0.1454 | +0.0027 | −0.0174 | +0.0200 | 1.0030 | 1.0055 | [−0.0016,+0.0151] | [1.0015,1.0061] |
| et000 | 1 | 3.92 | 0.3073 | −0.1162 | −0.1114 | −0.0049 | 0.9614 | 0.9540 | [−0.1181,−0.1116] | [0.9588,0.9631] |
| et001 | 1 | 0.56 | 0.2741 | −0.1306 | −0.1313 | +0.0007 | 0.9548 | 0.9504 | [−0.1308,−0.1264] | [0.9518,0.9577] |
| et002 | 1 | 2.78 | 0.2684 | −0.1223 | −0.1184 | −0.0039 | 0.9518 | 0.9478 | [−0.1239,−0.1188] | [0.9495,0.9537] |
| et003 | 1 | 1.73 | 0.3116 | −0.1066 | −0.1063 | −0.0003 | 0.9602 | 0.9555 | [−0.1086,−0.1018] | [0.9590,0.9646] |
| et004 | 1 | 4.24 | 0.2223 | −0.1218 | −0.1199 | −0.0020 | 0.9636 | 0.9619 | [−0.1350,−0.1162] | [0.9620,0.9677] |
| et005 | 1 | 2.19 | 0.2594 | −0.1307 | −0.1284 | −0.0023 | 0.9707 | 0.9664 | [−0.1323,−0.1304] | [0.9675,0.9727] |
| et006 | 1 | 0.41 | 0.2813 | −0.1144 | −0.1113 | −0.0030 | 0.9639 | 0.9588 | [−0.1151,−0.1120] | [0.9611,0.9663] |
| et007 | 1 | 0.81 | 0.2707 | −0.1159 | −0.1129 | −0.0029 | 0.9572 | 0.9520 | [−0.1168,−0.1151] | [0.9550,0.9606] |
| et008 | 1 | 2.02 | 0.3096 | −0.1399 | −0.1284 | −0.0115 | 0.9705 | 0.9650 | [−0.1460,−0.1331] | [0.9682,0.9753] |

（完整逐相机 5-seed 列表、成员到共识/参考的逐相机差、对齐 Q/t 见 `results.consensus`。）

---

## 4. 初值检查、gauge 归一化与 fallback

| 项 | comp0 | comp1 |
|---|---|---|
| gauge 归一化 shift (mm) | [0.076, −0.507, 1.146] | [−0.066, −0.060, 0.558] |
| 均匀尺度 s_g | 0.999689 | 1.000375 |
| root 中心 max abs / gauge 坐标误差 | 0.0 / 0.0 | 0.0 / 0.0 |
| 初始点来源 | `det_SBW_final_X`（X_det） | `dlt_fallback_consensus_cameras_intrinsics`（DLT） |
| fallback 触发（预注册规则） | **否**（[]） | **是**（`median_gt_3.0`） |
| fallback 细节 | — | 全观测 DLT 通过 1982/2000；2-view pair 修复 18；仍不合法 0；max track err 198.79 px |
| 初值 obs median / p90 / RMS / max (px) | 1.5267 / 2.5211 / 2.3795 / 66.75 | 0.4707 / 1.6076 / 4.6604 / 198.79 |
| 初值 >8px obs 比例 | 0.436% | 0.967% |
| 初值 track RMS median / RMS (px) | 1.6624 / 2.3755 | 0.5331 / 4.9018 |
| 非正深度 obs / minDepth | 0 / 0.6602 | 0 / 1.0037 |
| r0_sq（由初值经未改公式重算）/ true_mean_r2 | 0.111132 / 0.111817 | 0.082485 / 0.102838 |
| x0 在 bounds 内（下/上 margin） | True（0.399 / 0.388） | True（0.264 / 0.490） |
| 初值 k 范围 / s=f/f0 范围 | [−0.00077,+0.01168] / [0.99792,1.00303] | [−0.13987,−0.10663] / [0.95180,0.97066] |
| 初值 gauge_ok / x0 bounds / 有限 | True / True / True | True / True / True |

- 原 pinhole jointR 初值（eval-only，用于分解）：comp0 obs median 0.6122 px/RMS 1.7718 px、comp1 median 0.5322 px/RMS 2.5183 px；minDepth 0.6634/1.0097、非正深度 0、gauge/bounds 通过。其 GT 评估 34.9206/21.1538/100 A=11、relRMS 1.1604%、absMed 30.639 mm、rotMed 0.3038°。
- 共识初值 pre-BA GT 评估（报告用，不用于选择）：51.4286/34.6154/100 A=18、absMed 23.246 mm、absRMS 31.565 mm、relMed 0.5923%、relRMS 0.7685%、rotMed 0.3782°；低支持 6 均值 26.795 mm、全体 19 均值 27.692 mm；逐相机表见 §6。
- fallback 是**预注册规则唯一触发**（X_det 在共识内参/旋转下 comp1 的 obs 中位重投影 >3.0 px），未看 metric、未调阈值；comp0 未触发；两分量均保持原 2000 tracks/obs、未增删任何观测。

---

## 5. 主变体 ConsensusInit_SBW_det：收敛、残差、权重、覆盖与评估

### 5.1 各阶段收敛、cost、重投影与 Jacobian FD

| 分量 | 阶段 | active | cap | status / success | nfev | cost 前→后 | obs median 前→后 (px) | obs RMS 前→后 (px) | w_obs RMS 前→后 (px) | k 范围 | f/f0 范围 | minDepth | FD max | 用时 s |
|---|---|---|---:|---|---:|---:|---|---|---|---|---|---|---:|---:|
| comp0 | S1_intrinsics_only | intr | 60 | 2 / True | 4 | 18568.47→17261.78 | 1.5267→1.4375 | 2.3795→2.3091 | 同 obs | [−0.04621,+0.03111] | [0.99408,1.00714] | 0.6602 | 4.89e-9 | 0.06 |
| comp0 | S2_pose_points_fixed_intrinsics | pose+pts | 150 | 2 / True | 8 | 17261.78→8826.78 | 1.4375→0.6495 | 2.3091→1.7781 | 同 obs | [−0.04621,+0.03111] | [0.99408,1.00714] | 0.6625 | 4.37e-9 | 0.23 |
| comp0 | S3_joint_all | all | 1500 | 2 / True | 233 | 8826.78→8572.24 | 0.6495→0.6131 | 1.7781→1.7695 | 同 obs | [−0.02048,+0.01725] | [0.99220,1.00241] | 0.6607 | 4.04e-9 | 4.70 |
| comp0 | S4_joint_all_sbw_weighted | all | 4800 | 2 / True | **297** | 6682.54→6478.80 | 0.6131→0.6110 | 1.7695→1.8977 | **1.2398→1.2266** | [−0.01595,+0.01697] | [0.99245,1.00364] | 0.6588 | 4.29e-9 | 6.85 |
| comp1 | S1_intrinsics_only | intr | 60 | 2 / True | 3 | 14700.15→14679.85 | 0.4707→0.4691 | 4.6604→4.6602 | 同 obs | [−0.13442,−0.11056] | [0.95184,0.97033] | 1.0037 | 3.79e-9 | 0.04 |
| comp1 | S2_pose_points_fixed_intrinsics | pose+pts | 150 | 2 / True | 36 | 14679.85→10822.11 | 0.4691→0.4310 | 4.6602→2.4707 | 同 obs | [−0.13442,−0.11056] | [0.95184,0.97033] | 1.0084 | 4.36e-9 | 0.69 |
| comp1 | S3_joint_all | all | 1500 | 2 / True | 70 | 10822.11→10808.59 | 0.4310→0.4286 | 2.4707→2.4694 | 同 obs | [−0.12965,−0.10551] | [0.95062,0.97037] | 1.0092 | 4.26e-9 | 1.16 |
| comp1 | S4_joint_all_sbw_weighted | all | 4800 | 2 / True | **460** | 6791.37→6486.03 | 0.4286→0.4220 | 2.4694→2.6486 | **1.4054→1.3780** | [−0.13072,−0.10558] | [0.94710,0.96596] | 1.0079 | 3.82e-9 | 9.40 |

- 所有 8 个阶段 `success=True, status=2, nfev<cap`，`any_stage_cap_hit=False`；FD 全部通过（最大 4.89e-9 ≤5e-8）；finish cost 高于 SBW_det（6478.80 vs 6471.65；6486.03 vs 6480.40），加权/未加权 RMS 均略差于 SBW_det（SBW_det 1.2259/1.3768、1.8966/2.6498）。未加权 obs RMS 从 S3 到 S4 上升（如 comp0 1.7695→1.8977）与所有 SBW 加权阶段现象一致（权重降低尾部主导）。
- 与共识初值相比最终位姿变化：comp0 center disp max 5.267 mm、nonroot rot change median 0.0530°；comp1 center disp max 5.571 mm、rot median 0.1162°。

### 5.2 V2/SBW 权重与覆盖（全部通过覆盖/权重要求）

| 分量 | n_ref | α min/max/mean | α>1 / <1 / =1 | clip lo/hi | W_base→W_scaled | 缩放权重范围 | 基础 V2 guard | base min frac | scaled min frac | track active≥0.5 base/scaled min | scaled 正权重/track min |
|---|---:|---|---|---|---:|---|---:|---:|---:|---|---:|
| comp0 | 1200.65 | 0.8721 / 2.0000 / 1.2344 | 5 / 5 / 0 | 0 / 2 | 10070.3→10332.8 | [0.0178,2.0000] | 0 | 0.99445 | 0.86857 | 2 / 1（1 条 <2） | 4 |
| comp1 | 1065.44 | 0.9360 / 1.4060 / 1.0782 | 4 / 4 / 1 | 0 / 0 | 8635.6→9036.6 | [0.0187,1.4060] | 0 | 0.98906 | 0.92995 | 2 / 1（2 条 <2） | 3 |

- 覆盖：tracks 2000/2000 保留、obs 10097/8691 全保留；zero-obs 相机 0；min obs/相机 161/539；pair 覆盖 45/45 & 36/36（基线相同、不降）；所有相机 obs 不降；权重有限正、α∈[0.5,2]、scaled w∈[0.01,2]、clusterness=100%；提交 CSV 格式通过。轨迹活跃度：基础 V2 每 track≥2 obs w≥0.5；缩放后 `w'≥0.5` 活跃数在 comp0 1 条、comp1 2 条 track 降为 1（与 EXP-048 同类 α<1 降权副作用，如实记录；正权重每 track≥4/3）。
- 继承的 V2/SBW 权重与 SBW_det 几乎相同（α 范围一致到 4 位小数），gauge_fixed 与 pinhole 基线完全一致，未修改模型/loss/优化器/预算/边界。

### 5.3 Gate 与继承 gauge_ok 数值伪影（关键诊断）

- `M48.gate_sbw_048.run_gate_ok=False`：comp0 `convergence_ok=True, coverage_ok=True`；comp1 `coverage_ok=True`，但 `convergence_ok=False`，根因 `gauge_ok=False`。`pair_cov.passed=True`、CSV verify=True、clusterness 100%。
- 继承 `finalize_info_044` 的 gauge_ok 条件：`|C_f[g,a]−gval|<1e-7`（本次 0.0 ✓）、`max|C_f[root]|<1e-9`（0.0 ✓）、`geodesic_deg(R_f[root].T @ R_init[root]) < 1e-9`。其中 `E33.geodesic_deg` 用 trace 反余弦，在 1 附近量化步长约 1e-6°（`arccos(1−4.44e-16)=1.7075e-6°`）。comp1 最终 root 旋转与共识 init root 旋转矩阵 max abs 差 **1.110e-15**，用稳定公式 `2·arcsin(‖R_f−R_i‖_F/(2√2))` 得 geodesic **5.588e-14°**（实际未变）；但 trace 公式恰读出 `1.7075e-6° > 1e-9°` 被判 False。comp0 实际 max abs 差 2.22e-16 / 稳定 geodesic 1.30e-14°，flag 恰为 0.0 → True。
- 因此 comp1 `ok_ba_converged=False`（其余条件 conv_final=True、finite_ok=True、final_stage_cost_decreased=True、cost_decreased_fs4_from_init=True、reproj_improved=True（加权 obs/track RMS 均下降）、depth_ok=True、constraints_ok=True 全部为 True）、`strict_converged_all_stages=False`。**这是继承数值检查在近单位旋转上的精度伪影，不是真实 gauge/收敛失败**；但预注册 `run_gate_main` 明确要求 `M48.gate_sbw_048.run_gate_ok=True`，故冻结判据下 `run_gate_main=False`，如实披露、不修改继承代码/阈值。
- 未加权/加权 reproj：初值→最终加权 obs RMS 1.4054→1.3780（comp1，虽未加权 RMS 上升），各项物理检查通过。

### 5.4 主变体评估与与 SBW_det 对比（GT eval-only）

| 指标 | SBW_det 存档/fresh | **ConsensusInit_SBW_det** | Δ（main − SBW_det） |
|---|---:|---:|---:|
| score % | 57.5342 | 55.5556 | **−1.9787 pp** |
| mAA % | 40.3846 | 38.4615 | **−1.9231 pp** |
| clusterness % | 100.0 | 100.0 | 0 |
| A/52 | 21 | **20** | **−1 hit** |
| absMed mm | 24.953 | 25.096 | +0.143 |
| absRMS mm | 35.674 | 36.693 | +1.019 |
| relMed % | 0.5887 | **0.5694** | −0.0193 pp |
| relRMS % | **0.8610** | 0.8896 | **+0.0285 pp（变差）** |
| rotMed ° | **0.3282** | 0.3376 | **+0.0094°（变差）** |
| 最差中心相机 | et004 69.775 mm | et004 **68.283 mm** | −1.493 mm（改善） |
| 最差旋转相机 | et008 0.6673° | et008 **0.6171°** | −0.0501°（改善） |
| 低支持 6 相机均值 mm | 34.089 | **32.647** | ratio 0.9577（6/6 改善） |
| 全体 19 相机均值 mm | **30.510** | 31.118 | ratio 1.0200（变差） |
| 低支持 6 相机平均 rel % | 0.806 | **0.770** | 改善（6/6 相机 rel 均改善） |
| 逐相机 abs 改善数 | — | 12/19 | — |
| 逐相机 rot 改善数 | — | 10/19 | — |
| 提交 CSV sha256 | `81271fd4…` | `03a5af6b…` | — |

- 场景分解：ET 场景 main relRMS 0.8174% vs det 0.8276%（absRMS 36.027 vs 36.478 mm，略好）、absMed 25.096 vs 24.953 mm（几乎同）；another_ET main relRMS **0.9499% vs 0.8901%**（absRMS 37.283 vs 34.935 mm，明显变差、absMed 27.648 vs 28.154 mm 略好）。**总体退化主要来自 another_ET（comp0）的高观测相机 an001/003/004/007 中心变差 +3~+10 mm 且旋转变差 +0.03~+0.07°（comp0 全部相机旋转差 +0.027~+0.126°）**；comp1（ET）多数相机中心/旋转略微改善（et001/002/003/004/006/007/008 旋转均改善 0.015–0.050°）。
- 低支持 6 相机（EXP-049 固定组：an008/an009/an010/et000/et003/et004）：main 32.647 vs det 34.089 vs C1 34.651 mm（6/6 相机均优于 SBW_det：an008 5.01 vs 6.51、an009 38.91 vs 39.39、an010 19.95 vs 24.15、et000 25.19 vs 25.95、et003 38.55 vs 38.76、et004 68.28 vs 69.78）；低支持组对 SBW_det 的 ratio 0.9577 与 EXP-049 5-seed 均值 ratio 0.9395 同量级但样本仅一次确定性 run。
- 7 解 spread（加入 consensus BA final；参考 SBW_det）：target6 6sol→7sol rel spread 0.2896→0.2852%（ratio 0.9850）、rot 0.2562→0.2389°（ratio 0.9325）；non-target13 rel 0.1399→0.1460%（ratio 1.0438）；all19 rel 0.1871→0.1900%（ratio 1.0151 略增）、rot 0.2378→0.2249°（ratio 0.9460 改善）。→ 新解在旋转离散度与低支持组上更集中，但拉大了非低支持 comp0 的中心离散。

---

## 6. 逐相机表（19 有效相机；GT eval-only）

| 相机 | c | obs | α | main abs mm | main rel % | main rot ° | SBW_det abs mm | SBW_det rot ° | Δabs mm | Δrot ° | 共识初值 preBA abs mm | 共识初值 rot ° | C1 det abs mm | T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| another_et001 | 0 | 1405 | 0.926 | 65.85 | 1.678 | 0.3547 | 55.70 | 0.2803 | +10.16 | +0.0744 | 51.58 | 0.3255 | 56.78 |  |
| another_et002 | 0 | 1585 | 0.872 | 10.71 | 0.273 | 0.2039 | 10.58 | 0.1580 | +0.13 | +0.0460 | 15.82 | 0.2051 | 11.29 |  |
| another_et003 | 0 | 1215 | 0.995 | 56.09 | 1.429 | 0.3016 | 47.62 | 0.2391 | +8.47 | +0.0626 | 46.94 | 0.2316 | 47.55 |  |
| another_et004 | 0 | 1467 | 0.905 | 17.02 | 0.434 | 0.2018 | 12.28 | 0.1700 | +4.74 | +0.0318 | 14.65 | 0.2069 | 12.03 |  |
| another_et005 | 0 | 1448 | 0.911 | 9.60 | 0.245 | 0.4323 | 10.50 | 0.3477 | −0.90 | +0.0846 | 8.48 | 0.3872 | 10.78 |  |
| another_et006 | 0 | 1195 | 1.005 | 52.29 | 1.332 | 0.1814 | 57.01 | 0.1827 | −4.73 | −0.0012 | 57.79 | 0.1947 | 57.44 |  |
| another_et007 | 0 | 876 | 1.172 | 35.34 | 0.901 | 0.1925 | 32.16 | 0.1656 | +3.18 | +0.0269 | 23.25 | 0.1547 | 31.11 |  |
| another_et008 | 0 | 496 | 1.558 | 5.01 | 0.128 | 0.2390 | 6.51 | 0.1968 | −1.51 | +0.0422 | 6.20 | 0.1832 | 5.25 | T |
| another_et009 | 0 | 249 | 2.000 | 38.91 | 0.991 | 0.3307 | 39.39 | 0.2549 | −0.47 | +0.0758 | 36.02 | 0.3470 | 42.04 | T |
| another_et010 | 0 | 161 | 2.000 | 19.95 | 0.508 | 0.4544 | 24.15 | 0.3282 | −4.20 | +0.1263 | 19.18 | 0.4898 | 26.69 | T |
| et000 | 1 | 832 | 1.133 | 25.19 | 0.571 | 0.5161 | 25.95 | 0.5551 | −0.76 | −0.0390 | 19.47 | 0.6440 | 23.35 | T |
| et001 | 1 | 1095 | 0.989 | 7.98 | 0.181 | 0.3321 | 8.42 | 0.3587 | −0.44 | −0.0266 | 11.50 | 0.4066 | 8.50 |  |
| et002 | 1 | 1072 | 1.000 | 20.77 | 0.471 | 0.2255 | 21.21 | 0.2403 | −0.45 | −0.0148 | 28.80 | 0.2388 | 21.28 |  |
| et003 | 1 | 539 | 1.406 | 38.55 | 0.874 | 0.3752 | 38.76 | 0.4123 | −0.22 | −0.0371 | 33.80 | 0.4612 | 41.16 | T |
| et004 | 1 | 709 | 1.233 | 68.28 | 1.549 | 0.3737 | 69.78 | 0.3962 | −1.49 | −0.0226 | 46.09 | 0.4191 | 69.41 | T |
| et005 | 1 | 1089 | 0.993 | 22.58 | 0.512 | 0.3707 | 22.45 | 0.3977 | +0.13 | −0.0270 | 16.68 | 0.4003 | 22.89 |  |
| et006 | 1 | 1224 | 0.936 | 17.71 | 0.402 | 0.3376 | 17.79 | 0.3665 | −0.08 | −0.0289 | 17.61 | 0.3782 | 18.00 |  |
| et007 | 1 | 1164 | 0.960 | 25.10 | 0.569 | 0.4407 | 24.95 | 0.4742 | +0.14 | −0.0335 | 27.83 | 0.5211 | 25.17 |  |
| et008 | 1 | 967 | 1.055 | 54.32 | 1.232 | 0.6171 | 54.47 | 0.6673 | −0.15 | −0.0501 | 44.44 | 0.7729 | 55.10 |  |

（T = 低支持固定 6 相机；α 为本次 SBW 权重，与 SBW_det 几乎一致。）

---

## 7. Horn 诊断（EXP-047 口径；GT eval-only）

- `third_party/metric.py.register_by_Horn`（inl_cf=0, strict_cf=-1）对 main 与 SBW_det 逐场景复算 6 阈值 hits，与官方 metric 的 hits_by_threshold 一致。
- **main vs SBW_det：ΔA = −1 hit**（1 hit = 1/52 = 1.9231 pp）。
  - ET 场景：所有阈值 hits 不变（0.008=5, 0.01=5, 0.02=6, 0.04=8；beyond 合计 12→12）。
  - another_ET 场景：0.008/0.01/0.02 hits 不变（4/4/5），**0.04 m hits 8→7**（beyond 合计 9→8）；非 beyond 阈值 0.002 1→3、0.005 4→3。
  - 0.04 m 最佳三元组：SBW_det `[an006, an002, an010]` → main `[an002, an008, an005]`（切换）。
  - 0.04 m 交叉相机（3 个）：
    * `an006` out→in：Horn 残差 36.560 → 57.852 mm；GT abs 57.01 → **52.29 mm（改善）**；GT rot 0.1827 → 0.1814°。
    * `an007` in→out：Horn 残差 46.984 → 34.691 mm；GT abs 32.16 → 35.34 mm（变差）；GT rot 0.1656 → 0.1925°。
    * `an003` out→in：Horn 残差 29.246 → 65.924 mm；GT abs 47.62 → 56.09 mm（变差）；GT rot 0.2391 → 0.3016°。
- 连续指标：another_ET relRMS main 0.9499% vs det 0.8901%（变差，与 −1 hit 同向）；ET relRMS 0.8174% vs 0.8276%（略好）。按 EXP-047，±1 hit 与 Horn 三元组/阈值边界漂移、相机级连续误差混合变化一致，不能把 −1 hit 视作超出连续误差的独立几何变化；本次整体退化方向明确（metric −1 hit、整体 relRMS +0.0285 pp）。
- 共识初值 pre-BA vs SBW_det：ΔA=−3（ET 0.008 hits 5→3、0.02 hits 6→5；another_ET beyond 净 0），而 pre-BA relRMS 0.7685% 优于 det 0.8610% → 再次印证 Horn 离散命中与连续中心误差可不一致（EXP-043/047/051 结论）。

---

## 8. 与历史实验 / COLMAP 对比（GT eval-only）

| 方法 / 实验 | 配置 | score % | mAA % | cluster % | A/52 | absMed mm | relRMS % | rotMed ° | 备注 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| EXP-037 主方案 | top2000 sqc | 51.4286 | 34.6154 | 100 | 18 | — | 0.9416 | — | 历史基线 |
| EXP-041 C1 确定性 | V2 软权 + S4 cap4800 | 57.5342 | 40.3846 | 100 | 21 | 25.166 | 0.8717 | 0.2996 | 可复现基线 |
| EXP-048/049 SBW 确定性 | 固定 α 公式 | **57.5342** | **40.3846** | 100 | **21** | **24.953** | **0.8610** | **0.3282** | **推荐主候选** |
| EXP-049 SBW 5 seeds 均值±std | 101/202/303/404/505 | 55.0482±3.8904 | 38.0769±3.7290 | 100 | 19.8±1.94 | 23.823 | 0.7938±0.0441 | 0.3554±0.0608 | 强正 |
| EXP-043 M2 S4 共识（仅直接评估） | 4 个 C1 解（det+101/202/303） | 55.5556 | 38.4615 | 100 | 20 | 23.866 | 0.7844 | 0.3470 | 未作为 BA 初值 |
| **EXP-056 共识初值（pre-BA，仅评估）** | 5-seed SBW 共识 | 51.4286 | 34.6154 | 100 | 18 | 23.246 | 0.7685 | 0.3782 | 中心好/旋转差/Horn 低 |
| **EXP-056 ConsensusInit_SBW_det（主变体）** | 共识初值→S1–S4 SBW | 55.5556 | 38.4615 | 100 | 20 | 25.096 | 0.8896 | 0.3376 | **negative；gate 失败（gauge 伪影）+ 连续/离散退化** |
| EXP-056 LOO_drop404 | 4-seed 共识初值→BA | 55.5556 | 38.4615 | 100 | 20 | 24.944 | 0.8889 | 0.3355 | 稳健性（gate True） |
| EXP-056 LOO_drop505 | 4-seed 共识初值→BA | 55.5556 | 38.4615 | 100 | 20 | 24.720 | 0.8912 | 0.3357 | 稳健性（gate False，同伪影） |
| COLMAP simple-radial（历史固定 DB） | 参考 | 61.94 | 44.87 | 100 | — | — | — | — | 旧参照 |
| COLMAP simple-radial（EXP-051 3 fresh attempts 均值） | 参考 | 60.6238±3.5838 | 43.5897±3.6262 | 100 | 22.67 | 22.060 | 0.8416 | **0.1508** | 旋转优势真实（~2.2×） |

- 主变体相对 SBW_det：score −1.98 pp / mAA −1.92 pp（−1 hit）、relRMS +0.0285 pp、rotMed +0.0094°；相对 COLMAP EXP-051 3-attempt 均值：score −5.07 pp、mAA −5.13 pp、rotMed 2.24×（0.3376 vs 0.1508°）。相对 C1 det：score −1.98 pp、relRMS +0.0179 pp（0.8896 vs 0.8717%）、rotMed +0.0380°（0.3376 vs 0.2996°）。
- 共识初值 pre-BA 的 relRMS 0.7685% 是本次全部确定性/单解中最优中心相对误差（略优于 EXP-043 M2 0.7844%、SBW 5-seed 均值 0.7938%、SBW_det 0.8610%），absMed 23.246 mm 与 EXP-043 M2 23.866、SBW 5-seed 均值 23.823 相当；但其 rotMed 0.3782° 与 Horn A=18 是短板。BA 从该初值出发把 relRMS 拉回 0.8896%，同时 rotMed 改善到 0.3376° 仍不及 SBW_det 0.3282° 与 COLMAP 0.1508°。

---

## 9. 预注册判据核对与结论

| 判据 | 预注册要求 | 本次结果 | 判定 |
|---|---|---|---|
| `sanity_alignment_init_ok` | 静态/RA-TA-pools/选择 12/12/7 存档 CSV/6 解恢复/对齐 legal/共识旋转 legal/gauge 归一化/初值有限 bounds/fallback 记录/fresh SBW_det 复现 | 全部 True；差 0；7/7 存档通过；6/6 恢复通过；detQ=+1；旋转 ortho 1.11e-15；gauge err 0；fallback 已触发并记录；fresh SBW_det 精确复现 | ✅ |
| `run_gate_main` | 两分量全阶段 success/status=2 非 cap；全 tracks/obs 保留；zero-obs=0；pair 不降；V2/SBW 权重有限正/α∈[0.5,2]；深度全正；gauge_ok；bounds/finite/FD；clusterness=100%；M48.gate_sbw_048 run_gate_ok=True；pair cov passed；CSV valid | 阶段/深度/bounds/FD/覆盖/权重/CSV/clusterness 全过；但 comp1 继承 gauge_ok flag=False（trace 反余弦精度伪影；物理 root R 未变 1.1e-15）→ M48 gate run_gate_ok=False | ❌（数值伪影） |
| `strong_positive` | gate 全过且 (a) score >57.5342 & mAA >40.3846 & relRMS ≤0.8610% & rotMed ≤0.3282° 或 (b) score≥57.5342 & mAA≥40.3846 & relRMS<0.8610% & rotMed<0.3282° | strong_a=False（score/mAA/relRMS/rotMed 均未达）、strong_b=False；score 55.5556 < 57.5342、mAA 38.4615 < 40.3846、relRMS 0.8896% > 0.8610%、rotMed 0.3376° > 0.3282° | ❌ |
| `negative` | gate 失败或 metric/连续中心/旋转明显变差 | gate 失败；且 relRMS >0.8610%+0.020pp（0.8896%>0.8810%）且 non-metric_strict_better；metric_strict_worse 且 relRMS/rotMed 均不优于基线 | ✅ |
| `partial_positive` | gate 过且非强正非负 | gate 未过且 negative=True | ❌ |
| **总判定** | strong→强正；否则 negative→负；否则 partial→部分正；否则负 | strong_positive=False, partial_positive=False, negative=True → **`overall_verdict = negative`** | — |

- 未调整任何阈值/步数/权重/α/成员，未删观测/seed，未按 metric 选共识/初值/点，未把 LOO 结果替换主结果，未修改继承核心代码或预注册。
- **最佳配置**：继续保留 **EXP-048/049 SBW-2000 确定性**为 ETs 推荐主候选（57.5342/40.3846/100、relRMS 0.8610%、rotMed 0.3282%；5-seed 均值 55.0482/38.0769/0.7938%）；Consensus-Init SBW 判 negative，不替代 SBW-2000。实验上仍有描述价值的观察：共识初值本身是本次最准确的中心估计（relRMS 0.7685% / absMed 23.246 mm / 低支持 26.795 mm），但当前共享 S1–S4 精修目标不能保持该优势。

---

## 10. 讨论、机理与局限

1. **初始化确实改变了 BA 轨迹与落点，但方向不是提升**：共识初值使 comp0 S1–S3 nfev 从 `[4,5,94]` 变为 `[4,8,233]`、comp1 从 `[4,21,474]` 变为 `[3,36,70]`，S4 nfev 从 `[150,1475]` 变为 `[297,460]`；两分量最终都收敛到 status=2（FTOL）但最终加权 cost 分别比 SBW_det 高 7.15/5.63（+0.11%/+0.09%），最终加权/未加权残差均略差。说明从共识初值出发经未加权 S1–S3 + S3 后 V2/SBW 加权的 S4，落入一个**邻近但略差的目标局部最优**，而不是更优盆地。
2. **为什么中心优势丢失**：共识初值中心非常好（relRMS 0.7685%），但它与确定性 SBW 的差异集中在 AD 相机旋转（0.13–0.31°）和内参（f/k 中位）；S1 仅优化内参（固定共识位姿/点），S2 用固定内参做无权重 pose+points，S3 无权重 joint all——未加权 soft_l1 目标以所有观测残差为主，会优先把位姿/点拉回与确定性解相同的残差结构。结果 relRMS 从 0.7685% 退化到 0.8896%（+0.1211 pp），absMed 23.25→25.10 mm，基本回到确定性 SBW 邻域（relRMS 0.8610%，absMed 24.95 mm）但略差。换言之，**S1–S3 的无权重点估计与后续加权 S4 的组合并没有保留共识初值所携带的多 seed 平均中心信息**；要利用共识中心，需要直接以共识为中心目标/约束（而非只换 S1 初值）或改变 S1–S3 流程，这不是本实验的单变量范围。
3. **旋转/中心权衡**：原 pinhole jointR 初值旋转中位 0.3038° 较好但中心极差（relRMS 1.1604%）；BA 从它出发大幅修正中心（relRMS −0.2993 pp）同时旋转略退（0.3038→0.3282°）。共识初值相反：中心好旋转差（0.3782°）；BA 后旋转改善（→0.3376°）中心退化。两条路径的 BA 都在两者之间做权衡，确定性 SBW 最终点（relRMS 0.8610%、rotMed 0.3282°）在整体上优于共识初值路径（0.8896%、0.3376°）。COLMAP simple-radial 的 rotMed 0.1508° 仍大幅领先（2.24×），说明共识初始化没有解决旋转落后问题。
4. **逐相机/低支持组亮点与代价**：共识初值在低支持 6 相机（an008/009/010/et000/003/004）显著优于 SBW_det（pre-BA 26.795 mm；BA 后仍 32.647 vs 34.089 mm，ratio 0.9577，6/6 改善），最差中心 et004（68.28 vs 69.78 mm）与最差旋转 et008（0.6171° vs 0.6673°）均改善，且加入 7-sol 后低支持组与全体旋转 spread 下降（0.985/0.9325；0.946）。但 comp0 高观测相机 an001/003/004/007 中心退化 +3~+10 mm、旋转 +0.03~+0.07° 主导全体均值变差（all19 ratio 1.020）和 another_ET 场景 relRMS 0.9499% vs 0.8901%，并导致 Horn −1 hit。说明共识初值效应并非均匀——对低支持/comp1 略有益，对 comp0 高观测相机有害；不能以单组改善掩盖整体退化。
5. **Horn 离散与连续一致**：−1 hit 来自 another_ET 0.04 m 阈值 8→7，三元组切换与 3 个交叉相机；其中 an006 GT abs 改善但 Horn 残差变大、an007 GT abs 变差但进入 Horn 内点，按 EXP-047 口径说明单 hit 不宜过度解读；连续指标 another_ET relRMS 变差与净 −1 hit 方向一致，整体结论稳健。
6. **gauge_ok 数值伪影的启示**：继承的 gauge 检查对近单位旋转使用 trace→arccos，在 1 附近精度只有 ~1e-6°，导致实际 root R 未变（1.1e-15）的 comp1 被标 False；这是继承代码的数值边界缺陷（非本实验引入，但首次在共识初值路径触发）。本报告严格按预注册 gate（要求继承 `gauge_ok=True`）判 gate 失败，同时完整披露物理检查通过与伪影证据；即使豁免该伪影，主变体仍因 metric/relRMS 变差判 negative。若未来继续使用该继承模块，建议单独预注册数值稳定 geodesic（`2·arcsin(‖ΔR‖_F/(2√2))`）或相对容差，但本实验未改核心代码。
7. **局限**：仅 ETs 数据集（19 有效相机、2 分量）；仅一个预注册共识方法（median center + chordal rotation + median f/k；参考 = SBW_det；成员仅 5 个 SBW seeds，不含 det/C1）；初始点首选来自 fresh SBW_det 最终点，comp1 因预注册阈值触发 DLT fallback；共识内参中位数与 det 差异小（可能限制 S1 探索）；单次确定性 BA（无多 seed 重跑 BA，LOO 2 折提供稳健性）；Horn metric 离散（1 hit=1.9231 pp）；α/权重几乎与 SBW_det 相同，故对比差异可主要归因于初值路径；comp1 继承 gauge_ok 伪影使 gate 判定偏严；未探索“保留共识相机作为软先验/正则”或“共识多次启动选择”等新变体（超出单变量范围）。

---

## 11. 资源、清理、完整性与异常披露

- **耗时**：总 wall **125.29 s（2.09 min）**（UTC 09:25:00Z→09:27:05Z）。分项：static sanity 0.186 s；setup/RA/TA/pools 1.930 s；selection repro 0.110 s；archive verify + recovery 0.830 s；consensus construction 0.010 s；det prepare S3 13.481 s；det SBW S4 + eval flow 47.928 s；consensus init (gauge+DLT fallback+preBA eval) 0.238 s；main variant S1–S4 + eval 23.798 s（其中 comp0 S4 6.85 s、comp1 S4 9.40 s）；analysis 0.230 s；LOO geometry + 2 BA folds 49.420 s；cleanup 0.0005 s。
- **CPU/RSS**：进程 CPU 均值 99.82% / 峰值 129.0%（4 线程约束内）；系统 CPU 均值 11.48% / 峰值 25.0%；RSS 均值 162.50 MB / 峰值 177.84 MB（Peak WSet 179.40 MB）；CPU user 112.22 s + sys 13.00 s；纯 CPU、无 GPU。
- **清理**：`work/experiments/EXP-056_tmp` 已删除（`tmp_dir_removed=True`；清理 `inner_tmp/EXP-056_orig_pinhole_init_tmp.csv`、`gt_ETs.csv`、`th_ETs.csv` 共 3 文件 9,354 B）；无 `__pycache__` 残留；`work/experiments` 下无任何 `*_tmp` 残留。
- **完整性**：受保护目标（`work/featureout`、`data`、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION,EXPERIMENT_LOG}.md`）+ 只读 EXP-033–055 全部产物 + EXP-056_pre_registration/script 共 **430 个文件**运行前后 size/mtime_ns/sha256 全部一致（`all_unchanged=True`，added/removed/changed 均为空）；脚本结束时 `EXPERIMENT_LOG.md` 未改（由本会话随后仅追加 EXP-056 一行）。核心代码、源数据/特征、受保护文件未改；未提交 Kaggle。
- **异常与失败尝试披露**：
  1. 预研阶段一次只读探针（验证对齐/共识差异，未跑 BA/metric）意外在 `work/experiments/EXP-048_tmp/inner_tmp/` 写入了 `gt_ETs.csv`、`th_ETs.csv`（2 文件 5,559 B，因未先重定向模块 TMP_DIR）；发现后立即删除 `EXP-048_tmp`，未触碰任何存档/正式产物；正式干净运行 integrity 430 文件前后一致。
  2. 最终干净运行前有 4 次脚本失败尝试（均未写出最终结果 JSON；修正后确定性重跑）：① `KeyError: 'poses_final'`（EXP-041 C1 存档 run 记录无 poses_final 字段，已改为有则比对、无则跳过但保留 sha/metric/中心旋转校验）；② `KeyError: 'SBW_det'`（脚本 solutions 字典 key 写为 `det` 与 REF_KEY 不一致，改为 `SBW_det`）；③ `KeyError: 'n_gt_8px'`（E35.reproj_stats 使用 `n_lt_8px`，已换算 frac_gt_8px）；④ 分析段 `KeyError: 'low_support'`/`'per_camera'`（decomposition 状态字典剥离 per_camera 后未重算 low_support，已在剥离前计算）。另有一次直接探针修正 `fallback_trigger_056` 返回值解包与 shift 打印（list×1000 误用）。所有修改均仅涉及分析/日志代码，未改预注册文件、共识/BA 规则、指标或判据；最终干净运行主变体/LOO 与失败前已算出的 BA/stage/eval 数值逐位一致（nfev/cost/metrics/sha 相同）。
  3. **gauge_ok 数值伪影**：见 §5.3；comp1 继承 `gauge_ok=False`（实际 root R 变化 1.11e-15，trace 公式读出 1.7075e-6°）；LOO_drop505 同样出现（1.2074e-6°）；LOO_drop404 该读数恰为 0.0。未修改继承代码；按预注册 gate 严格判定并披露物理检查结果。
  4. **fallback 触发**：comp1 预注册 fallback 触发（`median_gt_3.0`），comp0 未触发；LOO BA 两个 fold 的 comp1 均触发；完全按预注册规则执行并记录，未看 GT/metric。

---

## 12. 产出文件、复现命令

`work/experiments/` 下 EXP-056 产物：
- `EXP-056_consensus_init_sbw_ba.py`（115,483 B；sha256 `5c99df85556bc89687c2e1b1997e9ccc04b19a08c0b35b9432b3c8f745915f0e`）
- `EXP-056_preregistration.json`（14,867 B；sha256 `6033209fcc216b6c9084ab6d626f1a8d625acafb01b3316f7de6067fed0fd351`）
- `EXP-056_results.json`（1,266,488 B；sha256 `24f81496d5ea3aa549494080152e2f894d5e3b465a4acb65d31654e5be62df60`）
- `EXP-056_analysis.log`（16,688 B；sha256 `f8678105902f18409a495d3b92cf5f2581e1324a78e7f84718083f36ac7f2bec`）
- `EXP-056_runs_summary.csv`（6,267 B；4 行；sha256 `dbe2f11cc528f0a778cd99ab312406ad4ab9b998c5af8903a663b15850041ef1`；行：SBW_det_repro、ConsensusInit_SBW_det、LOO_drop404、LOO_drop505）
- 提交 CSV（均 22 行 = 19 有效位姿 + 3 NaN outliers，GT-free cluster0/1）：
  - `EXP-056_submission_SBW_det_repro.csv`（3,794 B；sha256 `81271fd4a5b0bb8fa3ce8eb3bda5b97fa109f95d92f44d0bd01bb07fb6efbd33`，与存档 SBW_det 相同）
  - `EXP-056_submission_ConsensusInit_preBA.csv`（3,797 B；sha256 `d144bb8f9e30f6b35dbcb473c43bf65b08578c7e20ef9f03ee20a402279e0dbc`；共识初值仅评估）
  - `EXP-056_submission_ConsensusInit_SBW_det.csv`（3,797 B；sha256 `03a5af6b4897b007f1f06a05512a08009abcaf4a02571e4d3246dfb36b59841a`；主变体）
  - `EXP-056_submission_LOO_drop404.csv`（3,797 B；sha256 `8e13a902b6820b406cdd1ae5e1ce0730b8c9f5af354cabf81d774e15b141877f`）
  - `EXP-056_submission_LOO_drop505.csv`（3,797 B；sha256 `b41ce6d966585cae24c13ea2735d07dc880297a6bdcd0b0b1ba6555b40bba696`）
- `EXP-056_report.md`（本报告）
- `learning/experiments/EXPERIMENT_LOG.md`（追加 EXP-056 一行，状态“已完成，结果待讲解”）

复现命令（项目根目录）：
```
.\tools\run_env.ps1 work\experiments\EXP-056_consensus_init_sbw_ba.py
```
（要求 `EXP-056_preregistration.json` 已存在；脚本删除/重建并清理 `EXP-056_tmp`；需 psutil 用于资源采样。）
