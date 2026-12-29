# EXP-039 报告：轨迹质量筛选 + 鲁棒 outlier 剔除 / 两阶段鲁棒调度（ETs，EXP-037 主方案 sqc radial BA 之上）

- 状态：**已完成，结果待讲解**
- 预注册：`work/experiments/EXP-039_preregistration.json`（真实数据计算前落盘；sha256 `fb4e39eb2c7a132d8ff7263e438c983dba1c2af7e8d66b0b41581dccb2b08da3`）
- 最终干净运行（UTC）：2026-12-22T12:58:06Z → 2026-12-22T13:02:22Z；主脚本 wall **256.61 s**（约 4.28 min，在 4–6 min 目标内；含基线复现、5 个主变体与 2-seed 稳健性检查）
- 脚本：`work/experiments/EXP-039_robust_track_ba.py`（sha256 `1ddc790c69cb1aa94cc61ebfcde5bea17548036ad046a0bb5b4755e428481bbf`，运行前后一致）
- 事后诊断（非预注册，不替换主 verdict）：`EXP-039_posthoc_b1_budget.py`（B1 的 S4 上限 800→2000，wall 59.11 s）、`EXP-039_coverage_diag.json`（GT-free 轨迹覆盖诊断）
- 约束遵守：纯 CPU 4 线程（`OMP/MKL=4`、`cv2.setNumThreads(4)`）；复用已有 ETs 特征/匹配与 EXP-033–038 代码（只读内存导入，未写回）；无 GPU、无 Kaggle 提交、无外部权重；GT 仅用于评估；未改核心代码/源数据/受保护文件

---

## 0. 核心结论

1. **基线复现完全通过（逐位一致）**：确定性 EXP-035/037 top-2000 轨迹 + EXP-037 主方案 `staged_fk_scaled_centered`（per-image f+k sqc，S1 60/S2 150/S3 800，soft_l1 f_scale=4px，pinhole jointR 热启动）复现 EXP-037 存档：RA/TA/轨迹池校验通过；BA comp0/comp1 nfev **94/474**、status **2/2**、cost **8563.931007/10864.001410**（差 0.0）、k/f 差 0.0；整体中心 absMed **0.026474 m**、absRMS **0.039124 m**、relMed **0.6503%**、relRMS **0.9416%**（差 0.0）；metric **51.4286% / 34.6154% / 100%**（A=18/52，差 0.0）；提交 CSV sha256 与 EXP-037 主方案完全相同（`f2a96b7daa869975…`）。
2. **A. 轨迹质量筛选（A1 质量门控 top-2000、A2 全质量合格池 2228/2017、C1=A1+B1）——明确负结果，且原因清晰**：
   - 无 GT 质量门控 `len>=3 & 三角化RMS<=5px & 视差>=5°` 在 comp0/comp1 分别保留 2228/2017 条（够 2000 上限），A1/A2 在干净观测上的重投影误差大幅下降（comp0 obs RMS 1.77→0.97/0.96 px，comp1 2.47→0.79/0.79 px）、cost 大降（8564→3687/3928；10864→1896/1907），但**中心误差灾难性变差**：A1/A2/C1 整体 relRMS **7.73% / 7.73% / 7.80%**（baseline 0.9416%，变差约 8×）、absMed **0.1985/0.1985/0.1999 m**（baseline 0.02647 m）、metric 退至 **34.9206%/21.1538%/100%**（A=11/52，−16.51pp score/−13.46pp mAA）。
   - **根因（GT-free 覆盖诊断）**：质量门控严重偏置了相机/图像对覆盖。comp1 中 `et_et003.png` 被选中观测数 **0**（baseline 539），单相机观测数 min/median/max 从 539/1072/1224 变为 **0/472/1564**（且 3 台相机 >1500 obs），有轨迹覆盖的图像对 36/36→**24/36**；comp0 图像对 45/45→**33/45**。未观测相机中心不受约束（et003 中心误差 0.0527→0.5452 m、rel 1.20%→12.37%；comp0 多相机误差 0.33–0.56 m），重投影虽低但中心错误。**结论：仅按初始三角化 RMS/视差筛轨迹而不管覆盖会破坏可观测性；质量筛选必须带覆盖/连通性约束（后续）**。
   - A1/A2 comp0 S3 虽 status=2 收敛（793/763 次，贴近 800 上限），comp1 均 800/800 触上限（status=0）；C1 comp0 S4 亦 800/800 触上限。耗时长（A1 33.2 s、A2 32.8 s、C1 50.9 s）。
   - **实现注记（见 §10.6）**：A1/A2/C1 的 comp0 上出现 E35 pinhole jointR 内部 gauge 轴（node 9, axis 2）与 rF/径向 BA 固定 gauge（node 9, axis 0）不一致，导致 `make_init_state` 直接取 jointR 状态后径向初态被强制重置了一个 gauge 坐标（初值残差显示 4.83px，而非 jointR 的 0.98px），S1/S2 将该不一致修复后在有效 gauge 下收敛；comp1 无此问题（gauge 一致）仍因覆盖偏置崩坏，最终中心/metric 在有效 gauge 下评估，覆盖偏置负结论成立，但 A1/A2/C1 的 comp0 初值路径/初值残差需结合该瑕疵解读。
3. **B. 鲁棒 outlier 剔除 / 收紧 f_scale 调度**：
   - **B1（S3 后剔除 >8px=2×f_scale 观测及剩余 <2 观测的坏 track，保留 3D 点/位姿，再跑 S4 joint sqc BA，soft_l1 f_scale=4，cap 800）——主变体最佳，精度/metric 明确提升但 comp1 的 S4 触 800 上限**：
     - 剔除量：comp0 观测 10097→10051（−46：44 条 >8px + 2 条来自 <2 obs track；track 2000→1998，−2；29 个 track 含 >8px obs），被剔观测残差 med/mean/max **13.80/17.81/46.91 px**；comp1 观测 8691→8585（−106：98 条 >8px + 8 条短轨残余；track 2000→1990，−10；56 个 track 含 >8px obs），被剔残差 med/mean/max **13.10/16.87/58.94 px**。
     - 收敛：comp0 S1/S2/S3/S4 nfev **4/5/94/227**，S4 status=2、非上限、`ok_ba_converged=True`；**comp1 S1/S2/S3/S4 nfev 4/21/474/800，S4 800/800 status=0 cap hit**（cost 仍从 4602.6705 降到 4122.3315），`ok_ba_converged=False`。
     - 干净观测重投影：comp0 obs med 0.6100→0.6011、RMS 1.1042→1.0709 px、track RMS 1.1151→1.0668；comp1 obs med 0.5259→0.4120、RMS 1.1714→1.0408 px、track RMS 1.1595→1.0050（相对剔除后数据集初值）。被剔观测在原始全量数据集上仍保留大残差（见 §4.3）。
     - **中心误差**：整体 absMed **0.027418 m（+3.57%，略变差）**、absRMS **0.036477 m（−6.77%）**、relMed **0.6260%（−3.75%）**、relRMS **0.8791%（−6.63%）**；逐场景 rel/abs median 两场景均改善（another_ET relMed ratio 0.843、ET 0.958）；全局旋转误差中位 **0.292°**（baseline 0.363°）；19 图中 8 张 abs 误差改善（最大改善 et000 −17.1mm、another_et007 −13.3mm、et003 −11.5mm），ET 场景 et005/006/008 变差 +6.6/+8.2/+12.2mm。
     - **metric**：**55.5556% / 38.4615% / 100%**（A=**20/52**），相对 EXP-037 主方案 **+4.1270pp score / +3.8462pp mAA**，相对 COLMAP pinhole（42.42/26.92）+13.14/+11.54pp，距 COLMAP simple-radial（61.94/44.87）仍差 **6.38pp score / 6.41pp mAA**；两场景 beyond 命中均 9→10（ET Horn mAA 37.5→41.67%，another_ET 32.14→35.71%）。
     - 预注册判据：`ba_converged=False`（comp1 S4 cap hit）→ **positive=False，verdict=negative**（不调判据）。
   - **B2（两阶段鲁棒调度：S3 soft_l1 f_scale=4 → S4 joint soft_l1 f_scale=2，不删观测，cap 800）——负结果**：S4 收敛很快（comp0 80 次、comp1 52 次，status=2，fs=2 目标 cost 6610.23→6570.47 / 7458.82→7408.33），中位残差下降（0.6122→0.5959 / 0.5322→0.4227 px），但**尾部/均方残差与 f_scale=4 口径代价变差**（comp0 fs4 cost 8617.35→8620.66、obs RMS 1.7718→1.8098、track RMS 1.7771→1.8159；comp1 obs RMS 2.5183→2.5359、track RMS 2.4214→2.4439），触发继承的 `ok_ba_converged=False`（两分量）；center 仅 relRMS 0.9309%（−1.13%）、absRMS −1.06%，absMed 0.028118（+6.21% 变差）；metric **49.2754%/32.6923%/100%**（A=17/52，−2.15/−1.92pp）。tighter f_scale 过度降权中等残差，不推荐。
4. **2-seed 稳健性检查（B1 形式，EXP-038 seeds 101/202 同规则随机 2000 轨迹）——metric 增益不复现，中心 relRMS 两 seed 均略改善，comp1 S4 仍触上限**：
   - seed_101_B1：score/mAA 与 EXP-038 seed_101 **完全相同 59.4595%/42.3077%**（A=22/52），relRMS 0.7603%→**0.7479%**（−0.0124pp）、absMed 0.02192→0.02161 m；comp0 因最终数据集 track RMS 下降转为 `ok=True`（S4 403/800 收敛），comp1 S4 800/800 触上限（`ok=False`）。
   - seed_202_B1：score **53.5211%→47.0588%（−6.4623pp）**、mAA **36.5385%→30.7692%（−5.7692pp）**（A 19→16）；relRMS 0.8120%→**0.8041%**（−0.0079pp）、absMed 0.02392→0.02630 m（+2.37mm 变差）；comp0 S4 201/800 收敛，comp1 S3 与 S4 均 800/800 触上限。
   - 结论：B1 在确定性基线子集上的 +4.13pp metric 增益对轨迹子集敏感，**不能声称稳定可复现**；relRMS 的轻微改善在两 seed 上方向一致但幅度很小。
5. **事后诊断（非预注册）B1 + S4 cap 2000**：comp0 S4 227/2000 收敛（同主运行），**comp1 S4 1860/2000 status=2 ftol 真正收敛**（cost 4119.4431，较 800 上限时仅再降 2.89），全阶段 success、`strict_converged_all_stages=True`；metric 与主 B1 **完全相同 55.5556%/38.4615%/100%**（A=20/52），中心略好：absMed 0.027327（+3.22%）、absRMS 0.036364（−7.06%）、relMed 0.6200%（−4.67%）、relRMS **0.8767%（−6.89%）**。按 EXP-039 同一正判据（sanity/baseline 继承主运行通过）→ **exploratory positive=True**，但明确**不替换预注册 negative verdict**；且 S4 迭代 1860 次耗时 37.3 s（comp1），说明后剔除重优化代价高、收敛接近上限。
6. **预注册总判据**：`sanity_ok=True`、`baseline_reproduction=True`；5 个候选变体在 S4=800 预注册配置下均未同时满足 `ba_converged`，`positive_variants=[]`；按预注册 best 规则（无 converged 候选时按 score/mAA/relRMS/absMed 排序）选出 **best_variant = B1_outlier_reject**（55.56/38.46，relRMS 0.879%）；B1 的 `positive=False`（comp1 S4 cap）→ **`overall_verdict = negative`**。预注册主判据未达；如实记录最佳/负结果。

---

## 1. 预注册假设、设计与 GT 边界

预注册在真实数据计算前写入 `EXP-039_preregistration.json` 并完整存入 `EXP-039_results.json.meta.pre_registration`。核心固定项：

| 项 | 预注册值 / 规则 |
|---|---|
| **H0 基线复现** | 确定性 top-2000 + EXP-037 主方案 sqc 应逐位复现 EXP-037（nfev 94/474、status 2、cost 8563.931/10864.001、metric 51.4286%/34.6154%/100%、中心 0.026474/0.039124/0.6503%/0.9416%、提交 sha 相同） |
| **H_A 轨迹质量** | 无 GT 门控 `len>=3 & 初始三角化 RMS<=5px & 视差>=5°`（comp0 2228 / comp1 2017 条合格），A1=门控后按 EXP-035/037 排序取 top-2000；A2=全部合格轨迹（2228/2017，无 2000 cap，兼测“更多高质量轨迹”）；预期降低离群观测、改善或保持中心/metric 且收敛；风险是短轨替代长轨削弱约束，负结果如实报告 |
| **H_B1 事后剔除** | S3 解处按观测像素残差范数剔除 >8px（=2×f_scale）观测、丢弃剩余 <2 观测的 track，保留当前 3D 点/位姿（不重新 DLT），在干净观测上继续 S4 joint sqc BA（soft_l1 f_scale=4，cap 800）；记录剔除数/残差；预期降低离群影响、改善 metric/中心或至少不劣化 |
| **H_B2 收紧 f_scale** | S3 后继续 S4 joint sqc BA，loss=soft_l1 f_scale=2、全观测、cap 800；强降权 >~2–4px 残差；可能改善或过度降权中等残差而变差，如实报告 |
| **H_C1 组合** | A1 质量门控 top-2000 + B1 事后剔除 + S4 joint BA，检验两机制是否叠加（预注册固定，不做后验调参） |
| 轨迹选择池 | EXP-035 冲突感知轨迹 + DLT 三角化有效轨迹，len>=3；comp0 池 3733、comp1 池 3696；baseline 排序 `(0 if len>=3 else 1, -length, -parallax_deg, rms_reproj_px, track_id)` 取前 2000 |
| BA 配置 | 与 EXP-037 主方案相同：per-image f+k sqc（`s'=f/f0+q·r0²`, `q=s·k`，r0² 按 EXP-037 `compute_r0_sq` 代码路径在各变体自身 pinhole jointR 态计算，仅预条件标量）、解析稀疏 Jacobian（每次运行首阶段 FD 检查）、`trf soft_l1`、`x_scale='jac'`、tol 1e-7、S1 cap 60 / S2 cap 150 / S3 cap 800 / S4 cap 800、pinhole jointR 热启动（pinhole fixedR+jointR 在每个变体选定轨迹上重算）、gauge 同 EXP-035/036/037 |
| 评估 | 逐 GT 场景 Umeyama 中心误差（整体 19 图 abs/rel median 与 RMS；逐场景）；`third_party/metric.py::score`（skip_top=2、to_dec=3、harmonic、inl_cf=0、strict_cf=-1），临时过滤 GT/threshold 于 `EXP-039_tmp`（已清理），GT-free 标签 cluster0/cluster1/outliers；交叉校验 breakdown |
| GT 边界 | `data/train_labels.csv`、`data/train_thresholds.csv` 仅用于评估、metric 与 eval-only 诊断；不参与质量门控/排序、三角化、pinhole/径向 BA 变量/残差/loss/bounds/初值、outlier 阈值、场景标签或提交生成 |
| 预注册判据 | ① `sanity`：静态方向/公式/合成/等价性（复用 EXP-036/037）+ RA/TA/轨迹池复现（vs EXP-033/034/035）+ 每次运行首阶段 FD 通过；② `baseline_reproduction` 上述逐位一致；③ `ba_converged`：两分量 `ok_ba_converged=True`（最终阶段 success/status∈{1..4}/nfev<cap、有限、最终阶段自身目标 cost 下降、最终数据集 soft_l1 f_scale=4 cost 相对 pinhole jointR 初值下降、最终数据集 obs RMS 与 track RMS 均下降、深度全正、gauge/root/root-rot ok、\|k\|≤1、f/f0∈[0.5,1.5]；all_stages_success 与中间 cap 另行报告）；④ `positive` = sanity ∧ baseline ∧ ba_converged ∧ clusterness==100% ∧（score>51.4286% 且 mAA>34.6154% [1e-9 tol]，或 overall relRMS<0.9416% 且 score/mAA 均不低于 baseline）；⑤ `best_variant`：在通过 ba_converged 且 clusterness 100% 的候选中按 score、mAA、relRMS、absMed 取最优，若无候选通过则对全部候选同规则排序；`overall_verdict` 由 best 的 positive 决定；不调阈值 |
| 2-seed 检查 | 时间允许（开始前 elapsed<240 s）：在 EXP-038 seeds 101/202 同规则随机 2000 轨迹上运行 best 变体的 seed 依赖形式（B1/B2→随机 2000 轨迹 + B 阶段；C1→质量门控随机 2000+B1；A1→质量门控随机 2000+基线阶段；A2→跳过）；仅描述性比较，不改主 verdict |

**开发透明说明**：阈值在干净运行前冻结，来源是同一公开 ETs 数据的 **GT-free** 探查（`EXP-039_probe.py`，已删除）：观察到底线 top-2000 含大量初始三角化 RMS 10–20px 轨迹（comp0 417/2000、comp1 868/2000）以及基线最终约 0.44%/1.13% 观测残差 >8px；据此设定 5px/5° 质量门控与 8px 剔除阈值，GT 从未参与这些统计或阈值选择。首次完整脚本运行在判据汇总处因 `f"comp{cid}"` 双前缀 `KeyError` 崩溃（5 个主变体已跑完但未写结果 JSON/未汇总），修复后重新从预注册开始干净运行；报告全部主结果来自 12:58:06–13:02:22 UTC 单次干净运行（脚本 sha 前后一致 `1ddc790c…`）。另：探查脚本曾误将 GT/threshold 过滤临时文件写入 `EXP-038_tmp`（仅 2 文件 5,559 B，已立即删除），干净运行与事后诊断仅使用 `EXP-039_tmp` 并已清理。

---

## 2. 基线复现（确定性 top-2000 + EXP-037 主方案）

| 校验项 | 本次复现 | EXP-037 存档 | 差异 | 判定 |
|---|---|---|---|---|
| RA/TA/轨迹池（一次重算，所有变体复用） | RA 中位 1.4810°；TA/场景映射一致；pool 6227/6390，len≥3 3733/3696，质量合格 2228/2017 | EXP-033/034/035 | 校验通过（`ra_ok/ta_ok/pools_ok=True`） | ✅ |
| pinhole BA（baseline 轨迹） | fixedR nfev 27/33、jointR 17/23，status=2，cost 23304.222→8617.349 / 27905.681→11506.093 | 完全一致 | 0.0 | ✅ |
| 主方案 comp0 | r0²=0.110820；S1/S2/S3 nfev **4/5/94**，status=2，cost 8617.3488→8563.9310；obs med 0.6122→0.6119、RMS 1.7718→1.7675、track RMS 1.7771→1.7732；k∈[−0.02138,+0.01747]、fr∈[0.99527,1.00372] | 完全一致 | 0.0 | ✅ |
| 主方案 comp1 | r0²=0.071832；S1/S2/S3 nfev **4/21/474**，status=2，cost 11506.0928→10864.0014；obs med 0.5322→0.4318、RMS 2.5183→2.4734、track RMS 2.4214→2.3778；k∈[−0.12497,−0.09830]、fr∈[0.96789,0.98268] | 完全一致 | 0.0 | ✅ |
| 中心/metric/提交 | absMed 0.026474、absRMS 0.039124、relMed 0.6503%、relRMS 0.9416%；metric 51.4286%/34.6154%/100%，A=18/52；提交 sha `f2a96b7daa869975…` | 完全一致 | 0.0；sha 相同 | ✅ |

静态 sanity（orientation 单测、pycolmap SIMPLE_RADIAL 公式、合成 radial BA、pinhole 等价性）与 8 次运行×2 分量的首阶段解析 Jacobian FD（最大相对误差 3.5e-9–5.2e-9，阈值 1e-4）全部通过；`sanity_ok=True`。

---

## 3. 变体设计

| 变体 | 轨迹选择 | BA 阶段/鲁棒处理 | 单独检验的变量 |
|---|---|---|---|
| `baseline_repro` | 确定性 top-2000（EXP-035/037） | S1 60 / S2 150 / S3 joint 800（soft_l1 f_scale=4） | 复现 |
| `A1_quality_top2000` | 质量门控 `len>=3, RMS<=5px, 视差>=5°` 后按基础排序 top-2000 | 同基线 | A：质量筛选（top-2000） |
| `A2_quality_all` | 全部质量合格轨迹（2228/2017，无 cap） | 同基线 | A：质量筛选 + 更多数量（≈1.1×） |
| `B1_outlier_reject` | 基线 top-2000 | S1/S2/S3 后剔 >8px 观测及剩余 <2 obs 的 track（保留 3D 点/位姿），S4 joint 800（soft_l1 f_scale=4） | B：事后硬 outlier 剔除 + 重优化 |
| `B2_tight_schedule` | 基线 top-2000 | S1/S2/S3 后 S4 joint 800（soft_l1 **f_scale=2**，全观测） | B：收紧鲁棒尺度两阶段调度 |
| `C1_quality_plus_outlier` | 同 A1 | 同 B1（S4 joint 800，f_scale=4） | C：A1+B1 组合 |
| 事后诊断 `posthoc_B1_S4cap2000`（非预注册） | 基线 top-2000 | 同 B1，仅 S4 cap 800→2000 | B1 收敛预算 |

---

## 4. 轨迹筛选、覆盖与 outlier 剔除结果

### 4.1 轨迹池与各变体选择统计

| Run / 分量 | pool len≥3 / 质量合格 | 选中 tracks / obs | 平均长度 | 长度分布 | 初始三角化 RMS med/p90/max (px) | RMS≥10 条数 | 视差 min/med (°) |
|---|---:|---:|---:|---|---:|---:|---:|
| baseline comp0 | 3733 / 2228 | 2000 / 10097 | 5.048 | {4:805,5:644,6:304,7:160,8:70,9:17} | 3.522 / 15.966 / 19.993 | 417 | 2.70 / 29.55 |
| baseline comp1 | 3696 / 2017 | 2000 / 8691 | 4.346 | {3:145,4:1412,5:204,6:124,7:77,8:37,9:1} | 6.467 / 15.858 / 19.889 | 868 | 8.91 / 23.90 |
| A1 comp0 | 3733 / 2228 | 2000 / 8338 | 4.169 | {3:767,4:525,5:401,6:217,7:90} | 2.982 / 4.067 / 4.962 | 0 | 5.01 / 27.46 |
| A1 comp1 | 3696 / 2017 | 2000 / 6848 | 3.424 | {3:1239,4:699,5:40,6:19,7:3} | 2.961 / 4.434 / 4.991 | 0 | 5.06 / 14.24 |
| A2 comp0 | 3733 / 2228 | 2228 / 9022 | 4.049 | — | med 2.966 | 0 | ≥5 |
| A2 comp1 | 3696 / 2017 | 2017 / 6899 | 3.420 | — | med 2.949 | 0 | ≥5 |
| B1 / B2 comp0 | 3733 / 2228 | 2000 / 10097（同基线；B1 剔除后 1998/10051） | 5.048 | 同基线 | 同基线 | 417 | 2.70 / 29.55 |
| B1 / B2 comp1 | 3696 / 2017 | 2000 / 8691（同基线；B1 剔除后 1990/8585） | 4.346 | 同基线 | 同基线 | 868 | 8.91 / 23.90 |
| C1 comp0 / comp1 | / | A1 同（剔除后 2000/8335；2000/6843） | 4.169 / 3.424 | 同 A1 | 同 A1 | 0 / 0 | 同 A1 |
| seed_101_B1（检查） | 3733/3696 全池 | 2000/8376；2000/7410（EXP-038 同 sha16 `71cb1d3d…` / `f7a4b8d8…`） | 4.188 / 3.705 | — | med 3.341 / 4.163；RMS≥10 337/572 | — | — |
| seed_202_B1（检查） | 全池 | 2000/8338；2000/7471（`44f5c8a6…` / `a7f80060…`） | 4.169 / 3.736 | — | med 3.286 / 4.114；RMS≥10 316/583 | — | — |

- 质量门控后 comp0/comp1 长度明显变短（comp1 平均 4.35→3.42，3 视角轨 145→1239），观测数 comp1 少 21.2%（8691→6848），且被选轨迹高度偏向部分相机（见下）。
- **覆盖诊断（`EXP-039_coverage_diag.json`，GT-free 事后诊断）**：

| 分量 / 选择 | 单相机观测 min / med / max | 零观测相机数 | 有轨迹覆盖的图像对数 / 可能对数 | <5 条轨迹的图像对数 |
|---|---:|---:|---:|---:|
| comp0 baseline_top2000 | 161 / 1205 / 1585 | 0 | 45 / 45 | 3 |
| comp0 quality_top2000 | 189 / 976 / 1352 | 0 | **33 / 45** | 6 |
| comp0 quality_all | 189 / 1033 / 1496 | 0 | **33 / 45** | 6 |
| comp1 baseline_top2000 | 539 / 1072 / 1224 | 0 | 36 / 36 | 0 |
| comp1 quality_top2000 | **0** / 472 / 1564 | **1**（`et_et003.png`） | **24 / 36** | 0 |
| comp1 quality_all | **0** / 472 / 1581 | **1**（`et_et003.png`） | **24 / 36** | 0 |

comp1 质量合格轨迹中 3 台相机（et005–008 一带）占 >1500 obs，而 et003 完全无观测、et000 仅 96 obs；这正是 A1/A2/C1 重投影低但中心崩坏（et003 中心误差 0.0527→0.5452 m，rel 1.20%→12.37%）的直接原因。comp0 虽无零观测相机，但 12 个图像对失去覆盖，多相机中心大幅漂移。

### 4.2 B1/C1 剔除详情（S3 解处，阈值 >8px、min_obs/track=2）

| 分量（B1） | 观测 before→after | 剔除总数（>8px / 短轨残余） | 占比 | track before→after（因 <2 obs 丢弃） | 含 >8px obs 的 track 数 | 被剔观测残差 med / mean / max (px) | 剔除后保留观测残差 max (px) |
|---|---:|---|---:|---|---:|---:|---:|
| comp0 | 10097→10051 | 46（44 / 2） | 0.456% | 2000→1998（−2） | 29 | 13.802 / 17.814 / 46.913 | 7.927 |
| comp1 | 8691→8585 | 106（98 / 8） | 1.220% | 2000→1990（−10） | 56 | 13.104 / 16.866 / 58.939 | 7.905 |

C1（A1 轨迹）剔除量极小：comp0 8338→8335（−3，均为 >8px；track 2000→2000），comp1 6848→6843（−5；track 2000→2000），因为 A1 拟合后 >8px 残差极少（obs max ~10.6/11.5px）。

---

## 5. 收敛、重投影、参数范围与耗时

### 5.1 各主变体逐分量收敛与代价

| 变体 / 分量 | tracks / obs（最终） | 阶段 nfev（S1/S2/S3/S4，cap 60/150/800/800） | 最终阶段 success / status / cap | 最终数据集 cost fs=4 初→末 | 最终阶段目标 cost 初→末 | obs 中位 初→末 (px) | obs RMS 初→末 (px) | track RMS 初→末 (px) | `ok_ba_converged` / strict | 径向 BA 耗时 (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline comp0 | 2000 / 10097 | 4 / 5 / **94** / — | True / 2 / 否 | 8617.349→**8563.931** | 同左 | 0.6122→0.6119 | 1.7718→1.7675 | 1.7771→1.7732 | ✅ / ✅ | 2.13 |
| baseline comp1 | 2000 / 8691 | 4 / 21 / **474** / — | True / 2 / 否 | 11506.093→**10864.001** | 同左 | 0.5322→0.4318 | 2.5183→2.4734 | 2.4214→2.3778 | ✅ / ✅ | 9.52 |
| A1 comp0 | 2000 / 8338 | 7 / 26 / **793** / — | True / 2 / 否 | 24436.567→3686.606 | 同左 | 0.5967→0.5725 | 4.8273→0.9724 | 5.5460→0.9526 | ✅ / ✅ | 16.97 |
| A1 comp1 | 2000 / 6848 | 4 / 9 / **800** / — | **False / 0 / 是** | 2353.469→1895.733 | 同左 | 0.4629→0.3426 | 0.8701→0.7873 | 0.8352→0.7501 | ❌ / ❌ | 13.96 |
| A2 comp0 | 2228 / 9022 | 7 / 25 / **763** / — | True / 2 / 否 | 24806.572→3927.507 | 同左 | 0.5857→0.5629 | 4.6683→0.9647 | 5.2864→0.9436 | ✅ / ✅ | 17.06 |
| A2 comp1 | 2017 / 6899 | 4 / 14 / **800** / — | **False / 0 / 是** | 2367.033→1907.304 | 同左 | 0.4620→0.3424 | 0.8692→0.7865 | 0.8344→0.7495 | ❌ / ❌ | 13.96 |
| **B1 comp0** | 1998 / 10051 | 4 / 5 / **94** / **227** | True / 2 / 否 | 5623.274→**5328.336** | 5572.202→5328.336 | 0.6100→0.6011 | 1.1042→1.0709 | 1.1151→1.0668 | ✅ / ✅ | 6.90 |
| **B1 comp1** | 1990 / 8585 | 4 / 21 / **474** / **800** | **False / 0 / 是（S4）** | 5210.028→**4122.332** | 4602.671→4122.332 | 0.5259→0.4120 | 1.1714→1.0408 | 1.1595→1.0050 | ❌ / ❌ | 27.15 |
| B2 comp0 | 2000 / 10097 | 4 / 5 / **94** / **80** | True / 2 / 否 | 8617.349→**8620.662（升）** | 6610.225→6570.472 (fs=2) | 0.6122→0.5959 | 1.7718→**1.8098（升）** | 1.7771→**1.8159（升）** | ❌ / ❌ | 3.56 |
| B2 comp1 | 2000 / 8691 | 4 / 21 / **474** / **52** | True / 2 / 否 | 11506.093→10937.638（S3 为 10864.001） | 7458.815→7408.330 (fs=2) | 0.5322→0.4227 | 2.5183→**2.5359（升）** | 2.4214→**2.4439（升）** | ❌ / ❌ | 10.20 |
| C1 comp0 | 2000 / 8335 | 7 / 26 / **793** / **800** | **False / 0 / 是（S4）** | 24364.527→3600.165 | 3616.266→3600.165 | 0.5966→0.5724 | 4.8250→0.9550 | 5.5428→0.9307 | ❌ / ❌ | 31.31 |
| C1 comp1 | 2000 / 6843 | 4 / 9 / **800** / **228** | True / 2 / 否（S4）；S3 cap | 2222.268→1726.924 | 1760.955→1726.924 | 0.4627→0.3386 | 0.8326→0.7360 | 0.8107→0.7076 | ✅ / ❌ | 17.31 |

注：
- A1/A2/C1 的“初值”是各自子集上的 pinhole jointR 状态在径向模型中的重投影；但 **comp0 的 A1/A2/C1 因 gauge 轴不一致（jointR 内部 axis 2 vs 径向固定 axis 0）导致初态被 gauge 重置、初值残差虚高**（A1/A2/C1 comp0 初值 obs RMS 4.827/4.668/4.825 px；真实 jointR 自身残差为 0.981/0.981/0.981 px），S1/S2 修复后 S3 在有效 gauge 下收敛；baseline 与全部 comp1 运行 gauge 一致，无此问题。其 success 指标以最终数据集相对该被重置初值的 cost/RMS 下降判定，均通过/仅受 cap 限制；最终中心/metric 在有效 gauge 下评估，不受初值 gauge 重置影响。
- B1/C1 的 cost/RMS 均在**剔除后的最终数据集**上统计，“初值”为同一最终数据集上的 pinhole jointR 状态；剔除前 S3 状态见 §4.2，不可与干净数据集数值直接混比。
- B2 的最终阶段目标为 soft_l1 f_scale=2（其 cost 下降、status=2 收敛），但继承的 f_scale=4 健康口径（`cost_fs4` 与 obs/track RMS）在 comp0 变差、comp1 的 obs/track RMS 也变差，故 `ok_ba_converged=False`（按预注册定义，不调整）。
- 所有分量所有阶段：有限值、深度全正（最小深度 baseline 0.6613/0.9976；B1 0.6602/1.0044；posthoc 0.6602/1.0054；A1 0.5983/0.9977）、gauge/root/root-rotation 误差 0、k/f 无碰界、角点径向尺度 0.95–1.01（无折叠）。

### 5.2 参数范围（主变体）

| 变体/分量 | k 范围 | f/f0 范围 | 角点尺度 `1+k r²` | 备注 |
|---|---|---|---:|---|
| baseline comp0 / comp1 | [−0.02138,+0.01747] / [−0.12497,−0.09830] | [0.99527,1.00372] / [0.96789,0.98268] | [0.9906,1.0077] / [0.9596,0.9681] | 复现 EXP-037 |
| A1 comp0 / comp1 | [−0.04520,+0.02265] / [−0.14330,0.00000] | [0.99070,1.00059] / [0.95289,1.00000] | [0.9797,1.0101] / [0.9526,1.0000] | et003 无观测 → 其 k=0、f/f0=1 不变 |
| A2 comp0 / comp1 | [−0.04463,+0.02189] / [−0.14295,0.00000] | [0.98956,1.00099] / [0.95319,1.00000] | [0.9799,1.0099] / [0.9527,1.0000] | 同上 |
| B1 comp0 / comp1 | [−0.01497,+0.01956] / [−0.13339,−0.10644] | [0.99457,1.00448] / [0.94498,0.96234] | [0.9934,1.0087] / [0.9550,0.9638] | 相对 S3 基线，comp1 k 更负、f 进一步降 2.2–2.5% |
| B2 comp0 / comp1 | [−0.01896,+0.01731] / [−0.12109,−0.09818] | [0.99558,1.00330] / [0.96763,0.98186] | [0.9917,1.0077] / [0.9607,0.9681] | 内参移动很小，主要是权重变化 |
| C1 comp0 / comp1 | [−0.03473,+0.02244] / [−0.14420,0.00000] | [0.98698,1.00003] / [0.95170,1.00000] | [0.9843,1.0100] / [0.9522,1.0000] | 同 A1 覆盖问题 |
| posthoc B1 S4cap2000 comp0 / comp1 | − / [−0.13430,−0.10682] | − / [0.94307,0.96089] | − / [0.9545,0.9636] | comp1 S4 1860 次收敛 |

### 5.3 B1 干净数据集 vs 原始全量数据集重投影

| 分量（B1） | 干净数据集（剔除后，n_tracks/n_obs）初→末 obs med / RMS / track RMS (px) | 原始全量观测最终评估（含被剔观测；被剔 track 保留 S3 时的 3D 点）obs med / RMS (px)、track RMS (px)、cost fs=4 |
|---|---|---|
| comp0 | （1998 / 10051）0.6100/1.1042/1.1151 → **0.6011/1.0709/1.0668** | n=10097：0.6033 / **1.9547**、track RMS 1.9564、cost 8887.40（baseline 8563.93；被剔的 46 条大残差观测未在 S4 重拟合，全量 RMS 自然偏高） |
| comp1 | （1990 / 8585）0.5259/1.1714/1.1595 → **0.4120/1.0408/1.0050** | n=8691：0.4185 / **2.7643**、track RMS 2.6904、cost 11757.76（baseline 10864.00；posthoc 为 2.7719 / 11807.45） |

说明：B1 的收益来自在干净观测子集上重新优化（剔除了 0.46%/1.22% 的 >8px 观测）；若把被剔观测重新计入全量重投影，RMS 会高于基线（因为不再拟合这些离群点），这是硬剔除的预期代价与口径差异，metric/中心评估基于最终位姿，不依赖被剔观测。

---

## 6. 中心误差、旋转误差与 metric

### 6.1 整体中心误差（逐 GT 场景 Umeyama 对齐，19 图）

| 方法 | absMed (m) | absRMS (m) | relMed | relRMS | 相对 EXP-037 变化（absMed/absRMS/relMed/relRMS） | 判定 |
|---|---:|---:|---:|---:|---|---|
| **EXP-037 主方案（本次复现）** | 0.026474 | 0.039124 | 0.6503% | 0.9416% | 基准 | baseline |
| A1_quality_top2000 | 0.198543 | 0.310590 | 4.5044% | 7.7285% | −649.95% / −693.85% / −592.64% / −720.81%（全部变差约 7–8×） | negative |
| A2_quality_all | 0.198503 | 0.310691 | 4.5035% | 7.7310% | −649.80% / −694.11% / −592.50% / −721.09% | negative |
| **B1_outlier_reject（best，预注册）** | 0.027418 | **0.036477** | **0.6260%** | **0.8791%** | −3.57% / **+6.77%** / +3.75% / **+6.63%** | negative（comp1 S4 cap；3/4 中心指标改善） |
| B2_tight_schedule | 0.028118 | 0.038711 | 0.6379% | 0.9309% | −6.21% / +1.06% / +1.91% / +1.13% | negative |
| C1_quality_plus_outlier | 0.199852 | 0.313442 | 4.5341% | 7.8028% | −654.90% / −701.14% / −597.20% / −728.71% | negative |
| posthoc B1 + S4cap2000（非预注册） | 0.027327 | 0.036364 | 0.6200% | **0.8767%** | −3.22% / +7.06% / +4.67% / +6.89% | 探索性 positive（不改主 verdict） |
| 参照：EXP-035 pinhole jointR | 0.030639 | 0.049113 | 0.7806% | 1.1604% | B1 相对其 +10.5%/+25.7%/+19.8%/+24.2% | — |
| 参照：EXP-036 主 50 次 | 0.032894 | 0.046413 | 0.7463% | 1.0962% | — | — |

### 6.2 逐场景中心误差（Umeyama）与 Horn 命中

| 方法 | another_ET absMed / relMed / relRMS（relMed ratio vs base） | ET absMed / relMed / relRMS（ratio） | 改善相机数（abs，/19） |
|---|---|---|---|
| baseline（EXP-037 复现） | 0.03311 / 0.8436% / 0.9514% | 0.02647 / 0.6006% / 0.9305% | — |
| A1_quality_top2000 | 0.32031 / 8.1610% / 9.6153%（**9.674**） | 0.12131 / 2.7521% / 4.8341%（**4.582**） | — |
| A2_quality_all | 0.31945 / 8.1390% / 9.6191%（9.648） | 0.12131 / 2.7522% / 4.8344%（4.582） | — |
| **B1_outlier_reject** | **0.02792 / 0.7114% / 0.8986%（0.843）** | **0.02536 / 0.5753% / 0.8570%（0.958）** | 8 / 19 |
| B2_tight_schedule | 0.03171 / 0.8078% / 0.9348%（0.958） | 0.02812 / 0.6379% / 0.9266%（1.062） | 14 / 19（幅度均 <2.2mm） |
| C1_quality_plus_outlier | 0.32447 / 8.2668% / 9.7286%（9.800） | 0.12188 / 2.7651% / 4.8343%（4.604） | — |
| posthoc B1 + S4cap2000 | 0.02792 / 0.7114% / 0.8986%（0.843） | 0.02640 / 0.5990% / 0.8517%（0.997） | 8 / 19 |

- B1 两场景 rel/abs median 均改善、relRMS 均改善；但逐图看并非全面改善：19 图中 8 张 abs 误差下降（et000 −17.1mm、another_et007 −13.3mm、et003 −11.5mm 等），ET 场景 et005/006/008 分别变差 +6.6/+8.2/+12.2mm（et004 仍是最差 0.0678 m，baseline 0.0793 m）；这解释了“relRMS/relMed 改善但整体 abs median 因跨场景分布变化略变差 3.6%”。
- A1/A2/C1 的逐图灾变（GT eval）：comp1 `et_et003.png` abs 0.0527→0.5452 m（rel 1.20%→12.37%，因 0 观测不受约束）；`et_et000.png` 0.0404→0.1985 m；comp0 `another_et010` 0.0255→0.5569 m、`another_et001` 0.0554→0.4095 m、`another_et006` 0.0636→0.3361 m。

### 6.3 ETs-only metric（`third_party/metric.py::score`，临时过滤后清理）

所有提交均 19 有效位姿 + 3 outliers NaN，GT-free 标签；`metric.score` 与 breakdown 交叉校验全部一致（diff 0.0）；`max|c−(−R^T t)|≤1.33e-15`。

| 方法 | score | mAA | clusterness | A / 52 | Δscore / ΔmAA vs EXP-037 (pp) | Δ vs COLMAP pinhole (pp) | gap to COLMAP simple-radial (score / mAA, pp) | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| EXP-037 主方案（复现） | 51.4286% | 34.6154% | 100% | 18 | 基准 | +9.01 / +7.70 | 10.51 / 10.25 | — |
| A1_quality_top2000 | 34.9206% | 21.1538% | 100% | 11 | −16.5079 / −13.4615 | −7.50 / −5.77 | 27.02 / 23.72 | negative |
| A2_quality_all | 34.9206% | 21.1538% | 100% | 11 | −16.5079 / −13.4615 | −7.50 / −5.77 | 27.02 / 23.72 | negative |
| **B1_outlier_reject（best）** | **55.5556%** | **38.4615%** | **100%** | **20** | **+4.1270 / +3.8462** | **+13.14 / +11.54** | **6.38 / 6.41** | negative（comp1 S4 cap） |
| B2_tight_schedule | 49.2754% | 32.6923% | 100% | 17 | −2.1532 / −1.9231 | +6.86 / +5.77 | 12.66 / 12.18 | negative |
| C1_quality_plus_outlier | 34.9206% | 21.1538% | 100% | 11 | −16.5079 / −13.4615 | −7.50 / −5.77 | 27.02 / 23.72 | negative |
| posthoc B1 + S4cap2000 | **55.5556%** | **38.4615%** | **100%** | **20** | +4.1270 / +3.8462 | +13.14 / +11.54 | 6.38 / 6.41 | 探索性 positive（非预注册） |
| COLMAP pinhole（EXP-001，历史参考） | 42.42% | 26.92% | 100% | — | — | 基准 | — | 未重跑 |
| COLMAP simple-radial（EXP-023 均值，历史参考） | 61.94% | 44.87% | 100% | — | — | — | 基准 | 未重跑 |

逐场景 metric（Horn 三点子集；hits 阈值顺序 0.002/0.005/0.008/0.01/0.02/0.04）：

| 方法 | ET Horn mAA；hits；beyond | another_ET Horn mAA；hits；beyond | 相对 baseline 命中变化 |
|---|---|---|---|
| baseline | 37.50%；[1,3,4,4,5,8]；9 | 32.14%；[3,4,4,4,5,8]；9 | — |
| **B1 / posthoc** | **41.67%；[3,4,4,5,6,7]；10** | **35.71%；[3,3,4,5,6,7]；10** | 两场景 beyond 均 +1：ET 在 0.002/0.005/0.01/0.02 增加（0.04 减少 1）；another_ET 在 0.01/0.02 增加（0.005/0.04 减少 1） |
| B2 | 37.50%；[2,3,4,4,5,8]；9 | 28.57%；[3,4,4,4,5,7]；8 | another_ET beyond −1 |
| A1 | 25.00%；[2,3,3,4,4,7]；6 | 17.86%；[0,1,3,3,5,6]；5 | 两场景大幅下降 |

- 单次阈值命中=1/52=1.9231pp：B1 的 +4.13pp score/+3.85pp mAA 来自 +2 个 beyond 命中（两场景各 +1），且同时 relRMS/relMed 等中心指标改善（3/4），不是单纯指标噪声；但与 COLMAP simple-radial 仍有 6.4pp 差距，未“缩小到消失”。
- A1/A2/C1 metric 与 EXP-036 主 50 次相同（34.92/21.15），显著低于 COLMAP pinhole。
- 全局旋转误差中位（GT eval）：baseline 0.363°，A1 0.569°，A2 0.563°，**B1 0.292°**，B2 0.359°，C1 0.498°，posthoc 0.292°，seed_101_B1 0.310°，seed_202_B1 0.353°。

---

## 7. 2-seed 稳健性检查（B1，描述性；不改变主 verdict）

| Seed / 方法 | 轨迹（comp0 / comp1 tracks/obs；sha16 同 EXP-038） | 收敛 comp0 / comp1（最终阶段 nfev） | 整体 absMed (m) / relRMS | metric score / mAA / cluster（A/52） | 相对 EXP-038 同 seed 基线 Δscore / ΔmAA / ΔrelRMS |
|---|---|---|---|---|---|
| seed_101（EXP-038 基线，存档） | 2000/8376；2000/7410 | S3 189 status2（健康门槛 False）；S3 521 status2 | 0.021921 / 0.7603% | 59.4595% / 42.3077% / 100%（22） | 基准 |
| **seed_101_B1** | 同（`71cb1d3d…` / `f7a4b8d8…`） | S4 403/800 status2 ✅；**S4 800/800 status0 ❌**（S3 521 ✅） | 0.021612 / **0.7479%** | **59.4595% / 42.3077% / 100%（22）** | **0.0000 / 0.0000 / −0.0124pp**；absMed −0.31mm |
| seed_202（EXP-038 基线，存档） | 2000/8338；2000/7471 | S3 133 status2 ✅；**S3 800/800 status0 ❌** | 0.023924 / 0.8120% | 53.5211% / 36.5385% / 100%（19） | 基准 |
| **seed_202_B1** | 同（`44f5c8a6…` / `a7f80060…`） | S4 201/800 status2 ✅；**S3 800/800 ❌ + S4 800/800 ❌** | 0.026297 / **0.8041%** | **47.0588% / 30.7692% / 100%（16）** | **−6.4623 / −5.7692 / −0.0079pp**；absMed +2.37mm |

- 剔除量：seed_101 comp0 34 obs（track −3）、comp1 46 obs（track −4）；seed_202 comp0 43 obs（track −3）、comp1 63 obs（track −7）。
- 两 seed 上 B1 均使 relRMS/absRMS 略降（不一致很小），但 metric 一个持平、一个明显下降（−3 个 beyond 命中），且 comp1 S4 在两 seed 的 800 预算内都未收敛（seed_202 的 S3 本身在 EXP-038 已触 800 cap）。因此**预注册配置（S4=800）下 B1 的 metric 增益不具跨 seed 可复现性**；中心 relRMS 的小幅改善方向一致。

---

## 8. 事后诊断（非预注册，不替换主 verdict）

### 8.1 B1 收敛预算扩展（S4 cap 800→2000，其余完全相同）

脚本 `EXP-039_posthoc_b1_budget.py`（sha256 `d6a1063d…`），独立 wall **59.11 s**，仅将 S4 `max_nfev` 从 800 提高到 2000；输出 `EXP-039_posthoc_results.json` / `EXP-039_posthoc_analysis.log` / `EXP-039_submission_posthoc_B1_S4cap2000.csv`。

| 项 | 主 B1（S4 cap 800，预注册） | posthoc B1（S4 cap 2000，非预注册） |
|---|---|---|
| comp0 S1/S2/S3/S4 nfev（status） | 4/5/94/227（全 status=2） | 4/5/94/227（全 status=2，相同） |
| comp1 S1/S2/S3/S4 nfev（status） | 4/21/474/**800（status=0 cap）** | 4/21/474/**1860（status=2 ftol）** |
| comp1 S4 cost fs=4 初→末 | 4602.6705→4122.3315（未收敛） | 4602.6705→**4119.4431**（仅再降 2.89） |
| comp1 S4 末 obs med/RMS、track RMS (px) | 0.4120 / 1.0408 / 1.0050 | 0.4108 / 1.0405 / 1.0047 |
| 全阶段 success / strict | comp1 False / ❌ | 两分量 True / ✅ |
| `ok_ba_converged`（两分量） | ❌（comp1 False） | ✅ |
| 整体 absMed / absRMS (m) | 0.027418 / 0.036477 | **0.027327 / 0.036364** |
| 整体 relMed / relRMS | 0.6260% / 0.8791% | **0.6200% / 0.8767%** |
| metric score / mAA / cluster（A/52） | 55.5556% / 38.4615% / 100%（20） | **55.5556% / 38.4615% / 100%（20）**（完全相同） |
| 相对 EXP-037 中心降幅（absMed/absRMS/relMed/relRMS） | −3.57% / +6.77% / +3.75% / +6.63% | −3.22% / +7.06% / +4.67% / +6.89% |
| 套用 EXP-039 正判据（sanity/baseline 继承主运行已通过） | positive=False | **exploratory positive=True** |

- 解读：S4 从 800 延长到 1860 次才达到 ftol，目标 cost 仅再降 2.89（0.07%），metric 完全不变、中心仅微小变化；说明 800 次截断时解已基本稳定，但 scipy 平坦尾段需要近 2 倍预算。B1 在“收敛充分”时确实达到预注册 positive 条件（55.56/38.46/100，relRMS 0.8767%，较 baseline −6.9%），但 comp1 的 S4 迭代量（1860）几乎是 baseline S3（474）的 4 倍，收敛效率并不优于 baseline，且未做 seed 预算扩展验证。
- posthoc comp1 参数：k∈[−0.13430,−0.10682]、f/f0∈[0.94307,0.96089]、角点尺度 [0.9545,0.9636]、minDepth 1.0054、gauge 误差 0。

### 8.2 A1 覆盖偏置诊断（GT-free，`EXP-039_coverage_diag.json`）

见 §4.1 表：质量门控与初始三角化 RMS 强相关地排除了 comp1 的 et003 全部观测与 comp0 的 12/45 图像对。即使只看几何质量指标（三角化 RMS 小、视差 >=5°），轨迹在相机/图像对上的分布仍可能高度不均；**无覆盖约束的质量筛选会制造不可观测自由度和中心漂移，哪怕重投影误差极低**。这也提醒：评价轨迹选择需同时检查每相机观测数、零观测相机与图像对覆盖。

---

## 9. 预注册判据核对

| 变体 | sanity / baseline | `ba_converged`（comp0, comp1；最终阶段） | 中心指标改善（vs EXP-037；absMed/absRMS/relMed/relRMS） | metric（score/mAA/cluster；A） | `positive` | verdict |
|---|---|---|---|---|---|---|
| baseline_repro | ✅ / ✅ | ✅（94/474，status 2） | 基准 | 51.43/34.62/100；18 | — | 复现 |
| A1_quality_top2000 | ✅ / ✅ | ❌（comp0 ✅ 793；comp1 ❌ 800 cap） | 全部大幅变差（−650%/−694%/−593%/−721%） | 34.92/21.15/100；11 | ❌ | negative |
| A2_quality_all | ✅ / ✅ | ❌（comp0 ✅ 763；comp1 ❌ 800 cap） | 全部大幅变差（−650%/−694%/−593%/−721%） | 34.92/21.15/100；11 | ❌ | negative |
| **B1_outlier_reject** | ✅ / ✅ | ❌（comp0 ✅ S4 227；**comp1 ❌ S4 800 cap**） | absMed −3.57%（差），其余 +6.77%/+3.75%/+6.63% 改善 | **55.56/38.46/100；20** | ❌（因 ba_converged） | **negative（best）** |
| B2_tight_schedule | ✅ / ✅ | ❌（comp0/comp1 S4 收敛但继承 fs4 健康口径均 False） | absMed −6.21%（差），其余 +1.06%/+1.91%/+1.13% | 49.28/32.69/100；17 | ❌ | negative |
| C1_quality_plus_outlier | ✅ / ✅ | ❌（comp0 ❌ S4 800 cap；comp1 ✅ S4 228 但 S3 cap） | 全部大幅变差（−655%/−701%/−597%/−729%） | 34.92/21.15/100；11 | ❌ | negative |
| posthoc B1+S4cap2000（非预注册） | 继承主运行 ✅/✅ | ✅（comp0 227、comp1 1860，均 status 2，全阶段 success） | absMed −3.22%（差），其余 +7.06%/+4.67%/+6.89% | **55.56/38.46/100；20** | 探索性 ✅ | exploratory positive（不改主 verdict） |

- `sanity_ok=True`（静态 sanity + RA/TA/tracks 池复现 + 8 次运行×2 分量 FD 全部通过）；`baseline_reproduction_ok=True`。
- 候选池 `['A1_quality_top2000','A2_quality_all','B1_outlier_reject','B2_tight_schedule','C1_quality_plus_outlier']`；通过 `ba_converged ∧ clusterness=100%` 的候选为空 → 回退到全部候选按 score/mAA/relRMS/absMed 排序 → `best_variant=B1_outlier_reject`。
- `positive_variants=[]`；`overall_positive=False`；**`overall_verdict=negative`**（预注册口径，不调阈值/判据；posthoc 与 seed 检查均不替换主 verdict）。
- 对照任务给出的宽松示例（“score/mAA > 51.43/34.62 或 relRMS<0.9416% 且 metric 不降，clusterness 100%”）：B1 在 S4=800 预注册运行中精度与 metric 两项均满足（55.56/38.46、relRMS 0.8791%），但预注册 `ba_converged` 门槛因 comp1 S4 触上限未过；若只看指标，B1 为指标/中心方向的正信号，但收敛稳定性未改善（S4 迭代更长且 cap hit、seed_202 −6.46pp）——两层结论均在报告中如实保留。

---

## 10. 讨论、异常与局限

1. **B1 为什么提升 metric/中心**：
   - 基线 S3 解中约 0.44%（comp0）/1.13%（comp1）观测残差 >8px（最大 46.9/58.9 px），在 soft_l1 f_scale=4 下虽被降权但权重非零，且这些坏观测集中在少数 track（29/56 个 track）。在 S3 后硬剔除这些观测并丢弃剩余 <2 obs 的 2/10 条 track，再在干净数据集上重优化，使 comp1 的 k 从 [−0.125,−0.098] 移到 [−0.133,−0.106]、f/f0 从 [0.968,0.983] 降到 [0.945,0.962]（角点尺度 0.955–0.964），干净 obs RMS 从 1.171 降到 1.041 px，metric 两场景各 +1 beyond 命中（A 18→20），整体 relRMS −6.6%、relMed −3.8%、absRMS −6.8%，旋转中位 0.363°→0.292°。
   - 代价：(a) 整体 absMedian 略变差（+3.6%），19 图中仅 8 张改善，ET 的 et005/006/008 变差 +6.6~12.2mm；(b) 对外点观测不再拟合，若用原始全量观测评估，重投影 RMS 反而升高（comp0 1.77→1.95、comp1 2.48→2.76）；(c) comp1 的 S4 收敛极慢（800 不够，需 1860 次 ftol，耗时 37.3 s vs baseline S3 9.3 s），在 800 预算下 cap hit；因此“指标提升”与“收敛稳定性未提升”并存。
2. **A 质量筛选失败的教训**：初始三角化 RMS/视差是局部几何质量，不是全局覆盖质量；按此门控恰好排除了半径向畸变/特定视角的相机（comp1 et003 全灭、4 台相机占 85% 观测；comp0 图像对 −27%），使 BA 在低重投影下仍无法确定相机中心（未观测相机中心停留于 TA/pinhole 初值，相对 GT 偏差 0.12–0.56 m）。若继续做质量筛选，需加入覆盖约束（每相机最少观测数/quota、图像对连通性、空间分布）与长轨迹保留，或采用加权/残差驱动而非初始 RMS 硬门控；当前结果明确不支持纯质量硬门控。
3. **B2 收紧 f_scale 的教训**：soft_l1 f_scale=2 在 52–80 次内快速满足自身目标，但把 2–8px 的中等残差过度降权，导致尾部 RMS 与 fs=4 代价变差、metric −1 命中；f_scale=4 更适合该数据（大部分观测 <1px、少数大残差）。未做 f_scale 网格搜索。
4. **seed 检查的含义**：B1 在确定性 top-2000 子集上 metric +4.13pp，但 seed_101 持平、seed_202 −6.46pp，说明 outlier 集合与轨迹子集强相关，metric 离散（1 命中=1.92pp）与 Horn 三点对齐放大了子集差异；relRMS 两 seed 均略降（−0.012/−0.008pp）方向一致但幅度远小于确定性基线的 −0.063pp。B1 尚不能作为“稳定提分方案”，需更多 seed/覆盖约束/自适应阈值验证。
5. **初始化/K 循环性/评估**：仍复用 recon_pinhole K（同批 matches 的 COLMAP pinhole BA，循环性同 EXP-033–038）；所有方法 pinhole jointR 热启动、gauge 相同；COLMAP pinhole/simple-radial 参考为历史日志值（未重跑）；仅 ETs 单数据集；metric 极严（0.002–0.04 m）。
6. **异常/透明记录**：
   - 首次完整脚本运行在判据汇总处因 `f"comp{cid}"` 双前缀（cid 已是 "comp0"/"comp1"）触发 `KeyError: 'compcomp0'` 崩溃；此前 5 个主变体已完成但未写 JSON/未清理 tmp；修复该纯代码 bug 后从头（重新写预注册、重新运行全部变体与 seed 检查）完成单次干净运行（12:58:06–13:02:22 UTC，sha 前后一致）。崩溃运行的输出已被覆盖/清理，不计入结果。
   - 开发探查脚本（已删除）曾误用 `EXP-038_tmp` 写入 gt/th 过滤临时文件（2 文件 5,559 B），已立即删除该临时目录；干净运行和事后诊断只使用 `EXP-039_tmp` 并在结束时删除（`tmp_dir_removed=True`）。
   - 事后诊断 `EXP-039_posthoc_b1_budget.py` 与 `EXP-039_coverage_diag.json` 均在主运行完成后生成，明确标记为非预注册，用于解释 B1 收敛预算与 A1 覆盖问题，不改变主结果/判据。
   - **实现瑕疵透明记录（gauge 轴不一致，仅影响 A1/A2/C1 的 comp0 初值路径）**：`pc["gauge_fixed"]` 取自 pinhole `BA_fixedR` 模型（comp0：node 9 `another_et010`，axis 0，值 −1.341418），而 `E35.run_ba_joint_r` 内部以 `rF["C"]` 重新计算 gauge（A1/A2/C1 的 comp0 上变为 node 9，**axis 2**，值 1.487192，因 fixedR 后该相机坐标最大分量换轴）；`make_init_state_jointR` 直接拷贝 jointR 的 C/R/X，径向模型再按 axis 0 模板覆盖 C[9,0]，造成初始状态几何不一致（初值 obs RMS 4.83px 而非 0.98px），S1/S2 将其修复后 S3 在有效 gauge 下收敛。baseline/B1/B2 的 comp0 与全部 comp1 运行中 rF 与 jointR 的 gauge 轴一致（comp0 node 9 axis 0；comp1 node 8 axis 0），完全不受影响；EXP-037 原实现同样假设二者一致，本次是首次在质量筛选子集上触发换轴。受影响的是 A1/A2/C1 的 comp0 初值重投影/cost 记录、`r0²` 预条件标量（同样在错误 gauge 状态上算得，仅影响预条件）、以及 comp0 的优化起点；**这些运行的最终中心/metric 是在有效 gauge 下求解并评估的，gauge/root 误差为 0，覆盖偏置诊断（comp1 无该瑕疵仍崩坏、et003 0 观测）仍是 A 系列负结果的主因**。因该瑕疵不影响 baseline/B1/B2 主结果，且 A 系列已明确失败，未为此重跑；后续若重启质量筛选应统一先按目标 gauge 重缩放/重建 jointR 初态（或令 jointR 使用与径向 BA 相同的 gauge 固定）。
7. **局限**：仅测试了 1 个质量门控阈值组合（RMS≤5px、视差≥5°）、1 个 outlier 阈值（8px、min 2 obs）、1 个更紧 f_scale（2.0）与 1 个扩展预算（2000，且仅对 B1 确定性轨迹）；未测重三角化/迭代剔除/覆盖约束轨迹选择/加权 soft_l1/更多 seed；B1 的 posthoc 收敛（1860/2000）仍接近上限；未提交 Kaggle。

---

## 11. 资源、清理与完整性

| 项目 | 数值 |
|---|---|
| 环境 | Python 3.10.20、Windows-10-10.0.19045-SP0、numpy 2.2.6、cv2 4.13.0、scipy 1.15.3、h5py 3.12.1、pycolmap 3.11.1、psutil 7.2.2；`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`、`cv2.setNumThreads(4)`；CPU only（16 逻辑核宿主，单进程 4 线程） |
| 主脚本总 wall | **256.61 s**（UTC 12:58:06→13:02:22；`script_sha256_at_start == at_end == 1ddc790c69cb1aa9…`） |
| 阶段耗时 | 静态 sanity 0.181 s；数据/RA/TA/轨迹池复现 1.928 s；baseline_repro 13.65 s（pinhole 1.78 + radial 12.18 + eval）；A1 33.20 s；A2 32.84 s；B1 35.92 s；B2 15.59 s；C1 50.93 s；seed_101_B1 36.25 s；seed_202_B1 35.74 s；cleanup 0.000 s |
| CPU / 内存（psutil 0.1 s，2346 samples） | 进程 CPU 平均 **99.90%**（≈1 核）、峰值 **129.0%**；系统 CPU 平均 10.48%、峰值 46.0%；CPU user 234.42 s + sys 22.11 s；RSS 平均 **150.24 MB**、峰值 **163.84 MB**，峰值工作集 164.50 MB；无 GPU |
| 清理 | 主脚本清理 `EXP-039_tmp/gt_ETs.csv`、`th_ETs.csv` 共 2 文件 **5,559 B**，删除 tmp 目录；posthoc 同样清理 2 文件 5,559 B；coverage diag 清理 2 文件 5,559 B；开发期 probe/selftest/diag 脚本与 console 日志已删除；保留 EXP-039 脚本/预注册/结果/日志/提交 CSV/事后诊断小文件 |
| 完整性 | 受保护目标 150 文件（`work/featureout`、`data`、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION}.md`）前后 size/mtime_ns/sha256 全一致；额外只读 60 项目标（EXP-033..038 全部产物/脚本与 `__pycache__`，展开 63 文件）共 **213 文件** `all_unchanged=True`（added/removed/changed 均空）；脚本运行期间 `EXPERIMENT_LOG.md` 未改动（`experiment_log_untouched_by_script=True`），结束后仅追加 EXP-039 行 |
| 源数据哈希 | keypoints `a5b3f9aca75ede5b…`、matches `022876f4ae21be7a…`（与 EXP-033..038 一致）；参考脚本：EXP-037 `49ac52dece083ce2…`、EXP-038 `ccb0d2523e0f826c…` |
| 事后诊断资源 | posthoc wall 59.11 s（radial 54.85 s：comp0 7.67 + comp1 47.02），进程 CPU 均 99.57%/峰 129.0%，RSS 峰 156.50 MB；coverage diag 约 4 s（纯 GT-free 统计） |

---

## 12. 产出文件与复现

`work/experiments/` 下 EXP-039 产物（大小 / sha256）：

- `EXP-039_robust_track_ba.py`（88,102 B；`1ddc790c69cb1aa94cc61ebfcde5bea17548036ad046a0bb5b4755e428481bbf`）：主脚本（预注册、静态 sanity、RA/TA/轨迹池复用、baseline 复现、5 主变体、判据、2-seed 检查、资源/清理/完整性）。
- `EXP-039_preregistration.json`（11,829 B；`fb4e39eb2c7a132d8ff7263e438c983dba1c2af7e8d66b0b41581dccb2b08da3`）：运行前落盘假设/配置/判据。
- `EXP-039_results.json`（534,921 B；`e37f706401f0bfd7b6daa881203ad220f0bef8f6b15056412438b21b048ed7e2`）：结构化结果。
- `EXP-039_analysis.log`（59,223 B；`50d9cd6dfc223bba657df501d196de1e4e6f21480242e99f3ba2b3208fd6007c`）：完整主运行日志。
- 提交 CSV（均为 19 有效 + 3 outliers NaN，GT-free 标签）：
  - `EXP-039_submission_baseline_repro.csv`（3,794 B；`f2a96b7daa869975…`，与 EXP-037 主方案相同）；
  - `EXP-039_submission_A1_quality_top2000.csv`（`dc0e2b774b8a4d14…`）；
  - `EXP-039_submission_A2_quality_all.csv`（`fee334ca1ead81a3…`）；
  - `EXP-039_submission_B1_outlier_reject.csv`（`2401ab70c5de53e5…`）— best 主变体；
  - `EXP-039_submission_B2_tight_schedule.csv`（`f4b86dd5759869f2…`）；
  - `EXP-039_submission_C1_quality_plus_outlier.csv`（`efd70b7d62c5f264…`）；
  - `EXP-039_submission_seed101_B1.csv`（`b32c779e46dc5cf5…`）；`EXP-039_submission_seed202_B1.csv`（`63f7158f1d4bf976…`）；
  - `EXP-039_submission_posthoc_B1_S4cap2000.csv`（`30b5af4cf4ad789d…`）。
- 事后诊断（非预注册）：`EXP-039_posthoc_b1_budget.py`（8,051 B；`d6a1063d7a496ede…`）、`EXP-039_posthoc_results.json`（66,393 B；`e857d1fde34a6e19…`）、`EXP-039_posthoc_analysis.log`（9,229 B；`211bad4ad62ebb39…`）、`EXP-039_coverage_diag.json`（5,100 B；`6b278f01fbd38f52…`）。
- `EXP-039_report.md`：本报告。
- `learning/experiments/EXPERIMENT_LOG.md`：脚本结束后追加 EXP-039 一行（状态“已完成，结果待讲解”）。

复现命令（项目根目录 PowerShell；纯 CPU；主脚本约 257 s，posthoc 另约 59 s，可选 coverage diag 约 4 s）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& tools\run_env.ps1 -B -u work\experiments\EXP-039_robust_track_ba.py
# optional post-hoc (not pre-registered):
& tools\run_env.ps1 -B -u work\experiments\EXP-039_posthoc_b1_budget.py
```

---

## 13. 一句话结论

EXP-039 逐位复现了 EXP-037 主方案（51.43%/34.62%/100%，relRMS 0.9416%）；**纯 GT-free 轨迹质量硬门控（RMS≤5px、视差≥5°）明确失败**（覆盖偏置使 comp1 一台相机 0 观测、relRMS 恶化至 7.73%，metric 34.92%/21.15%）；收紧 soft_l1 f_scale=4→2 亦负（metric 49.28%/32.69%，RMS 尾部变差）；**事后硬剔除 >8px 观测（0.46%/1.22%）+ 重优化（B1）为最佳变体**：metric 升至 **55.56%/38.46%/100%（A=20/52，+4.13/+3.85pp vs EXP-037，距 COLMAP simple-radial 仍差 6.38/6.41pp）**，relRMS 降至 **0.8791%**、relMed 0.6260%、absRMS −6.8%、旋转 0.292°，但整体 absMed 略变差 3.6%，且 comp1 的 S4 在预注册 800 次数上限内未收敛（status=0）→ **预注册判据未达、overall_verdict=negative**；事后将 S4 预算放宽到 2000 后 comp1 在 1860 次 ftol 收敛、metric 不变、relRMS 0.8767%，达到探索性 positive 但非预注册；2-seed 检查显示 metric 增益不复现（seed_101 持平、seed_202 −6.46pp，relRMS 两 seed 均略降），总 wall 256.6 s（posthoc 59.1 s）、RSS 峰 163.8 MB、213 个受保护/只读文件前后一致、未提交 Kaggle。
