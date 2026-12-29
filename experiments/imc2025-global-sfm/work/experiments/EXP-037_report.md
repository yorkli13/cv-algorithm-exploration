# EXP-037 报告：自实现 Global SfM 的 SIMPLE_RADIAL BA——分阶段优化、收敛预算、内参参数化/预条件与弱正则化（ETs）

- 状态：**已完成，结果待讲解**
- 预注册：`work/experiments/EXP-037_preregistration.json`（真实数据计算前落盘；sha256 `d07f81eb97fb71fa02aba5f637238b475d723d817d0041931bb4bd56f2e3983d`）
- 最终干净运行（UTC）：2026-12-22T12:11:26Z → 2026-12-22T12:13:09Z；总脚本 wall **102.91 s**（纯 CPU、`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`cv2.setNumThreads(4)`；无 GPU；无 Kaggle 提交；未改核心代码/源数据/受保护文件）
- 脚本：`work/experiments/EXP-037_staged_radial_ba.py`（sha256 `49ac52dece083ce2c49b5fb6793576d0922e229ee87860ce3c2d5d0f76812bed`，运行前后一致）

## 0. 核心结论

1. **基线复现全部通过**：EXP-033 RA（中位全局旋转误差 1.4810°，差 0.00000°，root-gauge dR max 4.96e-10）、EXP-034 TA（中心 max 差 4.96e-10，基线 metric 3.7736%/1.9231%/100%）、EXP-035 轨迹/三角化（有效点 6,227/6,390，采样 2,000/2,000，obs 10,097/8,691）与 pinhole `BA_fixedR`/`BA_jointR`（cost/nfev/status 完全一致，中心/旋转差 ≤4.96e-10，metric **34.9206%/21.1538%/100%**，A=11/52，整体 abs median 0.030639 m、abs RMS 0.049113 m、rel median 0.7806%、rel RMS 1.1604%）全部精确复现；EXP-036 主方案（per-image k，f 固定，direct，warm start pinhole jointR，k=0，|k|≤1，单阶段 `max_nfev=50`）逐项复现（nfev=50/50、status=0/0、cost 8582.496/11092.234，k 与 cost 差 0/3.6e-12；metric **40.0000%/25.0000%/100%**，A=13/52；整体 abs median 0.032894 m、abs RMS 0.046413 m、rel median 0.7463%、rel RMS 1.0962%）；pinhole jointR 复现提交与 EXP-035 存档 sha256 相同（`fd63d2c0…`），EXP-036 主方案复现提交与 EXP-036 存档 sha256 相同（`ab0dc540…`）。
2. **瓶颈定位**：(a) EXP-036 主方案两分量均处在 `max_nfev=50` 上限（status=0），尾段为平坦谷底（放宽预算后收敛仅再降 0.001%/0.15% cost，metric 不变）；(b) 在 pinhole jointR 初值处，`f` 与 `k` 的 Jacobian 列高度共线（direct f+k 逐图 |cos| 中位 **0.901 / 0.928**，范围 0.87–0.96），而中心/点/旋转列范数中位数约 697–21,293 px、k 列约 940–1,102 px、df 列约 5,972–6,791 px——`x_scale='jac'` 只做列缩放，不能消除 f–k 共线耦合；(c) `per-image k` 固定 f 时，各重力图 k 仅能在径向与焦距/深度之间做很小再分配（comp1 最终 k≈−0.08..−0.10 但 f 不能同步调整），metric 仅至 40%/25%；(d) `huber` f_scale=4 与 `soft_l1` f_scale=4 的鲁棒权重差异很大，huber 下阶段 1/2 停滞、comp1 800 次仍不收敛且 metric 退回 34.92%/21.15%。
3. **主变体（`staged_fk_scaled_centered`：分阶段 BA + per-image f+k 中心化线性径向基/预条件 + `soft_l1`，无正则，pinhole jointR 热启动，800/阶段预算）**：
   - **真正收敛**：comp0 Stage1 4 次 → Stage2 5 次 → Stage3 **94/800** 次（success=True，status=2 ftol）；comp1 Stage1 4 次 → Stage2 21 次 → Stage3 **474/800** 次（success=True，status=2 ftol）；两分量均非迭代上限，全部阶段 success=True。
   - 数据鲁棒 cost：8617.349→**8563.931**（comp0）、11506.093→**10864.001**（comp1）；观测重投影中位/RMS：0.6122→0.6119 / 1.7718→**1.7675 px**（comp0）、0.5322→**0.4318** / 2.5183→**2.4734 px**（comp1）；track RMS 1.7771→1.7732 / 2.4214→**2.3778 px**；全部深度正（min 0.6613 / 0.9976）、gauge/root/root-rotation 误差 0。
   - 参数范围：comp0 k∈[−0.02138,+0.01747]、f_ratio∈[0.99527,1.00372]；comp1 k∈[−0.12497,−0.09830]、f_ratio∈[0.96789,0.98268]；无碰界，图像角点径向尺度 `1+k·r_corner²` ∈ [0.9906,1.0077] / [0.9596,0.9681]（均 >0.95，无折叠）。
   - 中心误差（逐场景 Umeyama，整体 19 图）：abs median 0.030639→**0.026474 m**（−13.60% vs pinhole jointR；−19.52% vs EXP-036 主）、abs RMS 0.049113→**0.039124 m**（−20.34% / −15.70%）、rel median 0.7806%→**0.6503%**（−16.69% / −12.86%）、rel RMS 1.1604%→**0.9416%**（−18.86% / −14.10%）。逐场景：another_ET abs median 0.02801→0.03311（+18.2%，relMedian ratio 1.182≤1.25，relRMS 0.981%→0.951% 改善）、ET abs median 0.03550→0.02647（−25.4%，relMedian 0.8054%→0.6006%，−25.4%）。
   - ETs-only metric：**51.4286% / 34.6154% / 100%**（A=**18/52**），相对 EXP-036 主 **+11.4286 pp score / +9.6154 pp mAA**，相对 COLMAP pinhole 参考 42.42%/26.92% 为 **+9.01 pp / +7.70 pp**；距 COLMAP simple-radial 参考 61.94%/44.87% 仍差 **10.51 pp score / 10.25 pp mAA**。
   - **预注册正判据全部满足 → 主方案 verdict = positive；overall_verdict = positive**。
4. **次变体结论**：
   - `staged_per_image_k`（V1：分阶段 per-image k，f 固定）：两分量收敛（91/650 次，status=2），cost 8582.439/11085.371，metric 仍 **40.00%/25.00%/100%**（A=13/52），中心 abs median 0.03304（比 pinhole 差 7.8%、比 EXP-036 主差 0.45%）→ 仅 **partial**（收敛但中心与 metric 不达正判据）。说明单靠 staging/预算不能让 k-only 超过 COLMAP pinhole。
   - `staged_fk_scaled_uncentered`（sq，不中心化）：收敛（52/494 次），cost 8564.214/10869.907，metric 51.43%/34.62%/100%，中心 abs median 0.02703、abs RMS 0.03937、rel median 0.6614%、rel RMS 0.9467% → **positive**（与主方案 metric 相同，中心各项略差于中心化 sqc）。
   - `staged_fk_scaled_reg20`（主方案 + 弱 L2 正则 w_k=w_s=20 px/组均值）：收敛（92/513 次），数据 cost 8563.981/10863.355，正则残差 max 0.440/0.302 px（≪f_scale 4，近似二次），metric 51.43%/34.62%/100%，中心 abs median 0.02654、abs RMS 0.03908、rel median 0.6533%、rel RMS 0.9407% → **positive**；与无正则主方案几乎相同（差异 <0.02 pp / <0.5% 中心指标），未见过拟合收益或损害。
   - `staged_fk_scaled_uncentered_cold_fixedR`（V3：sq 冷启动自 pinhole `BA_fixedR`）：收敛（165/436 次），cost 8562.594/10864.944，metric **49.28%/32.69%/100%**（A=17/52），中心 abs median 0.02713、abs RMS 0.03939、**rel median 0.6155%（全部方案最佳）**、rel RMS 0.9485%，且 **两场景 median 均改善**（another_ET 0.714%→0.668%，ET 0.805%→0.616%）→ **positive**；说明不依赖 jointR 热启动也能从 fixedR 收敛并达正判据，但 metric 比主方案低 2.15/1.92 pp。
   - `sharedk_perimage_f`（每分量/resolution 组共享 1 个 k + per-image f）：comp0 收敛（212 次），comp1 **800/800 触上限未收敛**（status=0），metric 47.06%/30.77%/100%（A=16/52），整体 abs median 0.03080（比 pinhole 差 0.5%）、rel median 0.7536%（比 EXP-036 主差 0.98%），another_ET rel median ratio 1.255>1.25 → **negative**（共享 k 减少径向自由度且拖慢/阻碍 comp1 收敛）。
   - `staged_fk_scaled_centered_huber`（huber f_scale=4）：comp0 S2 触 150 上限失败、S3 xtol（status=3）；comp1 S1/S2/S3 全部触上限（S3 800/800 status=0）；metric 34.92%/21.15%/100%，中心 rel median 0.7694%、rel RMS 1.1543% → **negative**；`soft_l1` 是该数据/初值下更合适的鲁棒损失选择。
5. **资源/完整性**：总 wall 102.91 s（7 个变体合计 94.8 s，其中优化 93.4 s；单变体 11.3–17.1 s 含各自评估/提交）；进程 CPU 均值 99.70%（≈1 核）、峰值 129.0%；RSS 均值 148.31 MB、峰值 159.50 MB，峰值工作集 160.82 MB；清理 `EXP-037_tmp` 2 文件 5,559 B 并删除目录；150 个受保护文件 + 39 个额外只读目标（EXP-033..036 产物、脚本与既有 `__pycache__`）共 **189 文件**前后 size/mtime_ns/sha256 全一致；脚本运行期间 `EXPERIMENT_LOG.md` 未改动，运行后仅追加 EXP-037 一行；开发期草稿脚本/日志已删除。

---

## 1. 预注册假设、预测与 GT 使用边界

预注册在真实数据计算前写入 `EXP-037_preregistration.json` 并完整存入 `EXP-037_results.json.meta.pre_registration`。核心固定项：

| 项 | 预注册值 / 规则 |
|---|---|
| **H1（收敛/分阶段）** | EXP-036 主方案失败源于 50 次上限与平坦尾段；S1 固定 pose/3D 仅优化内参 → S2 固定内参优化 center/rotation/3D → S3 联合全部（max_nfev=800）应使 per-image k 收敛（success=True），但固定 f 限制 k 与焦距解耦，metric 仍约 40%/25%、中心不改善，V1 单独不应达正判据 |
| **H2（参数化/共享/正则）** | direct f+k 中 f 与 k 的 Jacobian 列强共线（双线性耦合）导致 EXP-036 post-hoc f+k 400 次未收敛；用线性径向基 `s=f/f0, q=s·k` 使 `u=f0(s·x+q·x·r²)+cx`，列变为 `f0·x` 与 `f0·x·r²`；再以分量平均 r² 中心化（`s'=s+q·r0²`，`u=f0(s'·x+q·x(r²−r0²))+cx`）正交化 focal-scale 与 radial-quadratic 列（sqc）。预测：主方案两分量 800 次内收敛，cost 约 8564/10864，metric 超过 COLMAP pinhole（约 51%/35%），整体中心误差相对 EXP-035 与 EXP-036 主均改善，clusterness 100%。shared k+per-image f（同分量同分辨率）减少径向自由度，预计更慢/更低；弱 L2 正则（w=20 px 向组均值收缩）非必需，可能略拖慢尾段或基本中性 |
| **H3（初始化/预条件）** | pinhole jointR 热启动安全；从 pinhole `BA_fixedR` 冷启动（不同 C/X/旋转，k=0）用无中心化 sq 检验盆地稳健性，预测也能收敛并改善 metric/中心（可能落入略不同局部解）；失败则说明初始化敏感 |
| **H4（鲁棒 loss）** | `soft_l1` f_scale=4px 为 EXP-035/036 固定选择；同 f_scale 的 `huber` 改变大残差权重，消融检验它是否是瓶颈的一部分 |
| 数据/观测/初值 | 只读复用 ETs `featureout/ETs/{keypoints.h5,matches.h5}`（22 图、157 存储对、125 对 key1>key2、规格化方向交换列；89,943 keypoints、68,914 raw matches）与 primary `recon_pinhole` K（21 主 + 1 回退，全部 SIMPLE_PINHOLE）；EXP-033 RA、EXP-034 TA、EXP-035 冲突感知轨迹/DLT/确定性 2000 tracks/分量（obs 10,097/8,691）与 pinhole `BA_fixedR`/`BA_jointR` 全部只读重跑；**gauge 与 EXP-035/036 完全一致**（root center=0；gauge 相机=距 root 最远非根节点，最大绝对值坐标固定于 TA 初值；root 旋转固定） |
| 投影模型 | 与 EXP-036 相同并经 pycolmap 校验的 SIMPLE_RADIAL：`x=X/Z, y=Y/Z, r²=x²+y², d=1+k r²`，`u=f·x·d+cx, v=f·y·d+cy`（k=0 精确退化为 pinhole）；解析稀疏 CSR 雅可比 |
| 优化器/阶段 | `scipy.optimize.least_squares(method='trf', loss='soft_l1' [huber 消融除外], f_scale=4px, x_scale='jac', xtol=ftol=gtol=1e-7, bounds=box)`；所有 staged 变体统一 S1_intrinsics_only cap 60 / S2_pose_points_fixed_intrinsics cap 150 / S3_joint_all cap 800；S1/S2 末态作为下一阶段初值（旋转在阶段边界重新设基 R←project_SO3(R)，delta 归零）；无网格搜索、无后验删点、无 GT 早停 |
| 内参参数化/约束 | direct：`f=f0(1+df), df∈[−0.5,0.5]`、`k∈[−1,1]`；sq：`s=f/f0∈[0.5,1.5]`、`q=s·k∈[−0.5,0.5]`（保证 |k|=|q/s|≤1）；sqc：`s'=s+q·r0²∈[0.55,1.45]`、`q∈[−0.4,0.4]`，`r0²` 为 pinhole jointR 状态该分量观测归一化 r² 均值（comp0 0.11082、comp1 0.07183，GT-free）；实现保证 s≥0.55−0.4×0.25=0.45、|k|≤0.4/0.45<1；实际全部 |k|≤0.125、f_ratio∈[0.968,1.010]、无碰界 |
| 弱正则化 | 仅 V5：对 per-image k 与 s=f/f0 偏离分量（也是该分量唯一 resolution 组）均值加 L2 惩罚，残差行 `w_k(k_i−k̄)`、`w_s(s_i−s̄)`，`w_k=w_s=20 px`；解析稀疏行附加于数据行后；实际最终惩罚残差 max 0.440/0.302 px≪4，近似二次；报告数据 cost 与正则残差分别列出 |
| 变体清单 | PRIMARY=`staged_fk_scaled_centered`；secondary：V1 `staged_per_image_k`、V2/3 消融 `staged_fk_scaled_uncentered`、V2 共享 `sharedk_perimage_f`、V2 正则 `staged_fk_scaled_reg20`、V3 初始化 `staged_fk_scaled_uncentered_cold_fixedR`、loss 消融 `staged_fk_scaled_centered_huber`；另复现 V0=EXP-036 主 50 次 |
| GT 边界 | `data/train_labels.csv`、`data/train_thresholds.csv` 仅用于评估（中心误差、metric、逐场景命中、eval-only 诊断），不参与模型校验、轨迹/三角化、采样、BA 变量/残差/loss/bounds/初值/正则、停止、场景标签或提交生成；标签固定 GT-free `cluster0`/`cluster1`/`outliers` |
| 正判据 | ① `sanity_reproduction`；② `ba_converged`：两分量最终阶段 success=True、status∈{1,2,3,4}、nfev<max_nfev（非迭代上限）、有限、数据鲁棒 cost < 该变体初值、obs RMS 与 track RMS 均较该变体初值下降、全部深度>0、gauge/root/root-rotation 误差 <1e-7/1e-9/1e-9、|k|≤1、f/f0∈[0.5,1.5]；③ `center_ok`：整体 abs median/abs RMS/rel median/rel RMS 四项均 ≤ 复现的 EXP-035 pinhole jointR 且 ≤ 复现的 EXP-036 主方案（50 次），且至少一项相对 pinhole jointR 降幅 ≥10%，且场景 guard：每个 GT 场景 rel-median ratio ≤1.25 且至少一个场景 abs/rel median 降幅 ≥20%；④ `metric_ok`：clusterness=100% 且 score > 42.42%（COLMAP pinhole 参考）且 mAA > 26.92%；`positive`=①∧②∧③∧④，`partial`=非 positive 且①∧②且有部分改善；overall_verdict 由 PRIMARY 决定，secondary 按同一判据单独报告 |

**开发透明说明**：方法开发使用独立草稿脚本（`EXP-037_dev*.py`，已在交付前删除）在同一公开 ETs 训练数据上探索，GT 同样仅用于评估；探索中确认了 staging 的 S2 阶段必要性、sq/sq_c 改善直接 f+k 收敛、huber 不利、shared k 与正则的行为，并据此冻结最终预注册配置。最终报告全部数字来自上述预注册后（12:11:26–12:13:09 UTC）的单次干净完整运行。

---

## 2. 基线复现与瓶颈定位

### 2.1 复现结果（全部通过）

| 校验项 | 本次复现 | 存档 / 期望 | 判定 |
|---|---|---|---|
| h5 匹配方向单测（key1>key2 交换列） | 规范 rows 匹配、key1>key2=1、bounds ok、错误不交换版本不同 | 与 EXP-033/036 相同 | ✅ |
| pycolmap SIMPLE_RADIAL 公式（EXP-036 校验复用） | 9 组相机 max 差 5.68e-14 px；逆变换 7.77e-16；往返 3.21e-12 | <1e-9 px / <1e-6 | ✅ |
| 合成 radial BA / pinhole 模型等价（EXP-036 复用） | passed=True / passed=True | EXP-036 存档 | ✅ |
| RA（EXP-033） | 157 对、96 可靠边；中位全局旋转误差 1.48100°；root-gauge dR max 4.96e-10（21 图） | 1.48100°；diff 0.00000° | ✅ |
| TA（EXP-034） | 57 保留边；19 图中心 max 差 4.96e-10；scene_map 相等；metric 3.7736%/1.9231%/100% | 存档逐项一致 | ✅ |
| 轨迹/三角化（EXP-035） | comp0：tracks≥2 7,674、冲突 6,824、有效点 6,227（len≥3 3,733）、采样 2,000/10,097 obs；comp1：7,307、3,134、6,390（3,696）、2,000/8,691 obs；length hist 相等 | 存档逐项一致 | ✅ |
| pinhole BA（EXP-035） | fixedR nfev 27/33 status2；jointR nfev 17/23 status2；cost 0 差；中心/旋转 max 差 ≤4.96e-10；metric 34.9206%/21.1538%/100%，absMed 0.030639、absRMS 0.049113、relMed 0.7806%、relRMS 1.1604%；提交 sha 同 `fd63d2c0…` | 存档逐项一致 | ✅ |
| EXP-036 主方案（50 次） | comp0/comp1 nfev 50/50、status 0/0、cost 8582.496226/11092.234324（差 0/3.6e-12）、k max 差 0；metric 40.0000%/25.0000%/100%（A=13/52）；absMed 0.032894、absRMS 0.046413、relMed 0.7463%、relRMS 1.0962%；提交 sha 同 `ab0dc540…` | 存档逐项一致 | ✅ |
| 新模型等价性（真实 comp0 状态） | pinhole `StagedRadialBAModel` vs EXP-035 `BAModel`：x0 差 0、残差 max 1.14e-13、雅可比 max **1.14e-13**、gauge 相等；direct per-image k vs EXP-036 `RadialBAModel`：x0/残差/雅可比差均 **0.0** | <1e-9 | ✅ |
| sq/sq_c 前向与 FD（真实状态，非零 k/f） | 前向 vs SIMPLE_RADIAL 公式 max 2.27e-13 px；FD max rel 4.02e-9 / 3.94e-9（28 方向）；sqc+reg20 非零 k/f FD max rel 3.98e-9 / 4.48e-9（28/26 方向） | <1e-4 | ✅ |
| 各变体真实初态解析雅可比 FD | comp0/comp1 max rel 3.84e-9–4.52e-9（全部 <1e-4） | <1e-4 | ✅ |

### 2.2 瓶颈诊断（pinhole jointR 初值处，GT-free）

| 分量 | 参数化 | center 列范数中位 | point 列范数中位 | rotation 列范数中位 | 内参列范数中位 (px/单位) | 内参两列 \|cos\| 中位 [min,max] |
|---|---|---:|---:|---:|---|---|
| comp0 | pinhole k-only | 8,669.0 | 696.7 | 12,344.7 | k: 1,101.6 | — |
| comp0 | direct f+k | 8,669.0 | 696.7 | 12,344.7 | k: 1,101.6; df: 5,972.3 | **0.9007** [0.8706, 0.9284] |
| comp0 | sq（线性基，未中心化） | 8,669.0 | 696.7 | 12,344.7 | s: 5,972.3; q: 1,101.6 | **0.9007** [0.8706, 0.9284] |
| comp0 | **sqc（r² 中心化）** | 8,669.0 | 696.7 | 12,344.7 | s′: 5,972.3; q: **541.4** | **0.5261** [0.4520, 0.7663] |
| comp1 | pinhole k-only | 9,896.1 | 550.5 | 21,292.6 | k: 939.7 | — |
| comp1 | direct f+k | 9,896.1 | 550.5 | 21,292.6 | k: 939.7; df: 6,791.5 | **0.9284** [0.9136, 0.9622] |
| comp1 | sq | 9,896.1 | 550.5 | 21,292.6 | s: 6,791.5; q: 939.7 | **0.9284** [0.9136, 0.9622] |
| comp1 | **sqc** | 9,896.1 | 550.5 | 21,292.6 | s′: 6,791.5; q: **507.7** | **0.7384** [0.4744, 0.8644] |

（r0²：comp0 0.11082、comp1 0.07183，均为 pinhole jointR 状态下选中轨迹观测的归一化 r² 均值。）

- **尺度不均衡**：中心/旋转/点列范数可达 10³–10⁴ px/单位，而 k 列约 10³、df/s 列约 6×10³；`x_scale='jac'` 做列归一化解决了量纲，但**不能旋转参数坐标**，f–k 共线（|cos|≈0.90–0.93）造成的平坦谷底保留。
- **共线性的含义**：direct f+k 中 `u=f(1+k r²)x`，列 `∂u/∂k=f x r²` 与 `∂u/∂f=x(1+k r²)` 在有限视场 r²∈[0,0.47]（comp0，f≈540）与 [0,0.31]（comp1，f≈722）上近似成比例；sq 只是把参数变换为 `(s,q)`（Jacobian 列仍为 `x` 与 `x r²`，完全相同的列空间与夹角）；sqc 用 `r²−r0²` 替代 `r²`，两列夹角显著下降（comp0 0.90→0.53，comp1 0.93→0.74）。因此 sq 与 direct 的**模型与最优解相同但优化轨迹/收敛性不同**（线性化后目标对 (s,q) 在固定 pose/points 时是线性的、避免乘积耦合），sqc 进一步降低耦合。
- **EXP-036 主方案失败分解**：50 次上限导致 `status=0`，但即使放宽到 400 次（EXP-036 post-hoc），主方案 metric 仍为 40%/25%、中心 abs median 0.0335（变差 9.3%）——故 50 次 cap 是收敛标志失败的直接原因，但**质量瓶颈是 f 固定 + 单 k 的模型灵活性不足**。V1 用 staging+800 次真正收敛（91/650 次）后 metric 仍 40%/25%，直接验证了这一点。
- **loss 设置**：huber f_scale=4 消融（V7）在 S2 出现 cost 反向（8598.5→8606.2，soft_l1 口径）并触上限、comp1 800 次未收敛、metric 退回 34.92%/21.15%；soft_l1 对少量大残差观测（后验 max ~50–60 px，<4 px 约 97%）的降权更平滑，是保留配置。

---

## 3. 变体设计

所有变体共用：相同 19 图/2 分量、相同 4,000 条轨迹/18,788 观测、相同 gauge、相同解析稀疏雅可比、相同 trf/soft_l1/f_scale=4px/x_scale='jac'/tol 1e-7、相同阶段 caps（S1 60 / S2 150 / S3 800）与边界约束。

| 变体 | 角色 | 内参 | 初值 | 正则 | loss | 目的 |
|---|---|---|---|---|---|---|
| `staged_fk_scaled_centered`（sqc） | **PRIMARY** | per-image f+k，`s'=f/f0+q·r0²`, `q=s k`，r² 按分量均值中心化 | pinhole jointR | 无 | soft_l1 | 分阶段 + 线性化 + 正交预条件 |
| `staged_per_image_k` | secondary V1 | per-image k，f 固定 | pinhole jointR | 无 | soft_l1 | 检验 staging+800 能否让 EXP-036 主方案收敛并改善 |
| `staged_fk_scaled_uncentered`（sq） | secondary 消融 | per-image f+k，`s=f/f0, q=s k`，不中心化 | pinhole jointR | 无 | soft_l1 | 分离“线性化”与“r² 中心化正交化” |
| `sharedk_perimage_f` | secondary V2 共享 | 每分量 1 个共享 k（单 resolution 组）+ per-image df | pinhole jointR | 无 | soft_l1 | 比较共享 k 减少径向自由度 |
| `staged_fk_scaled_reg20` | secondary V2 正则 | 同 primary sqc | pinhole jointR | w_k=w_s=20 px 向组均值 | soft_l1 | 检验弱 L2 是否稳/益或拖慢 |
| `staged_fk_scaled_uncentered_cold_fixedR` | secondary V3 初始化 | 同 sq | **pinhole fixedR**（C,X,R_RA,k=0） | 无 | soft_l1 | 检验对 jointR 初值依赖 |
| `staged_fk_scaled_centered_huber` | secondary loss 消融 | 同 primary sqc | pinhole jointR | 无 | **huber** f_scale=4 | 检验鲁棒 loss 选择 |

---

## 4. 收敛、参数范围与重投影结果

### 4.1 各变体最终阶段收敛与代价（逐分量）

| 变体 / 分量 | nparams (+intr) | 最终阶段 success / status / nfev(cap) | 迭代上限？ | 全部阶段 success | 数据鲁棒 cost 初→末 | 观测中位 初→末 (px) | 观测 RMS 初→末 (px) | track RMS 初→末 (px) | min depth | k 范围 / max\|k\| / 碰界 | f_ratio 范围 / 碰界 | 角点尺度 `1+k r²` |
|---|---|---|---|---:|---|---|---|---|---:|---|---|---|
| **primary sqc** comp0 | 6073 (+20) | **True / 2 / 94(800)** | 否 | True | 8617.349→**8563.931** | 0.6122→0.6119 | 1.7718→**1.7675** | 1.7771→**1.7732** | 0.6613 | [−0.02138,+0.01747] / 0.02138 / 0 | [0.99527,1.00372] / 0 | [0.9906,1.0077] |
| **primary sqc** comp1 | 6065 (+18) | **True / 2 / 474(800)** | 否 | True | 11506.093→**10864.001** | 0.5322→**0.4318** | 2.5183→**2.4734** | 2.4214→**2.3778** | 0.9976 | [−0.12497,−0.09830] / 0.12497 / 0 | [0.96789,0.98268] / 0 | [0.9596,0.9681] |
| V1 staged k comp0 | 6063 (+10) | True / 2 / 91(800) | 否 | True | 8617.349→8582.439 | 0.6122→0.6114 | 1.7718→1.7697 | 1.7771→1.7751 | 0.6651 | [−0.01146,+0.01423] / 0.01423 / 0 | [1,1] / 0 | [0.9949,1.0067] |
| V1 staged k comp1 | 6056 (+9) | True / 2 / 650(800) | 否 | True | 11506.093→11085.371 | 0.5322→0.4685 | 2.5183→2.4918 | 2.4214→2.3958 | 0.9969 | [−0.09630,−0.06857] / 0.09630 / 0 | [1,1] / 0 | [0.9700,0.9793] |
| sq uncentered comp0 | 6073 (+20) | True / 2 / 52(800) | 否 | True | 8617.349→8564.214 | 0.6122→0.6119 | 1.7718→1.7677 | 1.7771→1.7733 | 0.6613 | [−0.02158,+0.01743] / 0.02158 / 0 | [0.99531,1.00374] / 0 | [0.9905,1.0077] |
| sq uncentered comp1 | 6065 (+18) | True / 2 / 494(800) | 否 | True | 11506.093→10869.907 | 0.5322→0.4319 | 2.5183→2.4739 | 2.4214→2.3784 | 0.9977 | [−0.12400,−0.09672] / 0.12400 / 0 | [0.96973,0.98433] / 0 | [0.9600,0.9687] |
| sharedk+f comp0 | 6064 (+11) | True / 2 / 212(800) | 否 | True | 8617.349→8602.064 | 0.6122→0.6121 | 1.7718→1.7708 | 1.7771→1.7762 | 0.6627 | 共享 k=+0.00557 / 0 | [0.99665,1.00115] / 0 | [1.0024,1.0026] |
| sharedk+f comp1 | 6057 (+10) | **False / 0 / 800(800)** | **是** | False | 11506.093→10892.830 | 0.5322→0.4340 | 2.5183→2.4781 | 2.4214→2.3824 | 0.9961 | 共享 k=−0.10651 / 0 | [0.96632,0.97880] / 0 | [0.9652,0.9662] |
| reg20 sqc comp0 | 6073 (+20) | True / 2 / 92(800) | 否 | True | 8617.349→8563.981 | 0.6122→0.6123 | 1.7718→1.7676 | 1.7771→1.7732 | 0.6613 | [−0.02033,+0.01740] / 0.02033 / 0 | [0.99529,1.00360] / 0 | [0.9911,1.0077] |
| reg20 sqc comp1 | 6065 (+18) | True / 2 / 513(800) | 否 | True | 11506.093→10863.355 | 0.5322→0.4316 | 2.5183→2.4734 | 2.4214→2.3778 | 0.9976 | [−0.12491,−0.09861] / 0.12491 / 0 | [0.96771,0.98249] / 0 | [0.9596,0.9680] |
| cold fixedR sq comp0 | 6073 (+20) | True / 2 / 165(800) | 否 | True | 23304.222→8562.594 | 0.9884→0.6107 | 2.7306→1.7667 | 2.8543→1.7725 | 0.6561 | [−0.01351,+0.01806] / 0.01806 / 0 | [0.99462,1.01009] / 0 | [0.9942,1.0080] |
| cold fixedR sq comp1 | 6065 (+18) | True / 2 / 436(800) | 否 | True | 27905.681→10864.944 | 1.5027→0.4323 | 3.3484→2.4736 | 3.2423→2.3780 | 0.9988 | [−0.12391,−0.09630] / 0.12391 / 0 | [0.96879,0.98343] / 0 | [0.9600,0.9688] |
| huber sqc comp0 | 6073 (+20) | True / 3(xtol) / 94(800)；**S2 False/0/150** | 否（S2 是） | **False** | 8617.349→8600.217 | 0.6122→0.6162 | 1.7718→1.7889 | 1.7771→1.7964 | 0.6630 | [−0.01252,+0.01092] / 0.01252 / 0 | [0.99792,1.00235] / 0 | [0.9945,1.0051] |
| huber sqc comp1 | 6065 (+18) | **False / 0 / 800(800)**；S1/S2 亦触上限 | **是** | **False** | 11506.093→11353.683 | 0.5322→0.5146 | 2.5183→2.5557（变差） | 2.4214→2.4663（变差） | 1.0096 | [−0.03944,−0.00033] / 0.03944 / 0 | [1.00005,1.00561] / 0 | [0.9878,0.9999] |

注：huber 变体的“数据鲁棒 cost”仍按 soft_l1 口径计算以便对比，scipy 内部目标为 huber；其 comp0 S2 的 soft_l1 数据 cost 8598.46→8606.21 反而上升，comp1 最终 obs RSM/track RMS 均比初值变差，故 `ok_ba_converged=False`。所有变体 gauge 误差 0、root center 误差 0、root rotation 变化 0、全部最终深度 >0、正交误差 ~0、无 NaN/Inf、无 k/f 碰界。

### 4.2 各阶段迭代数与数据 cost 轨迹（staged 变体）

| 变体 / 分量 | S1 内参 only (nfev；cost) | S2 pose+points，固定内参 (nfev；cost) | S3 联合全部 (nfev/cap；cost) | 合计 opt 时间 (s) |
|---|---|---|---|---:|
| **primary sqc** comp0 | 4（8617.35→8598.34；k∈[−0.0079,+0.0074], fr∈[0.9988,1.0014]） | 5（8598.34→8588.08） | **94/800**（8588.08→8563.93） | 2.04 |
| **primary sqc** comp1 | 4（11506.09→11431.75；k∈[−0.0231,+0.0030], fr∈[0.9996,1.0034]） | 21（11431.75→11381.77） | **474/800**（11381.77→10864.00） | 9.63 |
| V1 staged k comp0 | 3（8617.35→8613.94） | 4（8613.94→8610.92） | 91/800（8610.92→8582.44） | 1.77 |
| V1 staged k comp1 | 3（11506.09→11496.00） | 5（11496.00→11486.39） | 650/800（11486.39→11085.37） | 9.92 |
| sq uncentered comp0 | 4（→8598.34） | 5（→8588.08） | 52/800（→8564.21） | 1.26 |
| sq uncentered comp1 | 4（→11431.75） | 21（→11381.77） | 494/800（→10869.91） | 9.87 |
| sharedk+f comp0 | 3（→8614.64） | 4（→8612.56） | 212/800（→8602.06） | 3.89 |
| sharedk+f comp1 | 4（→11464.27） | 5（→11427.85） | **800/800**（→10892.83，未收敛） | 12.99 |
| reg20 sqc comp0 | 4（→8598.34） | 5（→8588.12） | 92/800（→8563.98） | 1.96 |
| reg20 sqc comp1 | 4（→11431.75） | 21（→11381.87） | 513/800（→10863.36） | 10.49 |
| cold fixedR sq comp0 | 4（23304.22→22885.11） | 16（22885.11→8767.23） | 165/800（→8562.59） | 3.89 |
| cold fixedR sq comp1 | 4（27905.68→27464.41） | 18（27464.41→11786.50） | 436/800（→10864.94） | 8.75 |
| huber sqc comp0 | 58/60（→8598.46） | **150/150 False**（→8606.21） | 94/800 xtol（→8600.22） | 4.20 |
| huber sqc comp1 | **60/60 False**（→11432.05） | **150/150 False**（→11414.57） | **800/800 False**（→11353.68） | 12.75 |

- 阶段 1（pose/点固定，仅内参）在所有 soft_l1 变体中 3–4 次即 ftol 收敛（sq/sq_c 的内参参数在固定位姿下近似线性）；阶段 2（固定内参）在 warm start 下 4–21 次收敛；主要耗时在阶段 3 的 comp1（ET 场景，k 与 f 从初值附近大幅移动到 k≈−0.10..−0.125、fr≈0.97–0.98）。
- 注意阶段 1 在 pose 固定时只给出很小的 k（comp1 |k|≤0.023、fr∈[1.000,1.003]），真正的径向/焦距解离发生在阶段 2 的位姿更新和阶段 3 的联合重分配中；这也是单靠 S1 固定 pose 求 k 不足以收敛到最终解的原因。中心位移（相对初值 RMS）：primary comp0 0.0022 / comp1 0.0073；非根旋转变化中位 0.026° / 0.424°；cold fixedR 位移 0.0943 / 0.0461，旋转变化中位 0.903° / 1.657°（相对 fixedR 初值）。

---

## 5. 评估：中心误差、旋转/方向误差与 metric

### 5.1 整体中心误差（逐 GT 场景 Umeyama 相似对齐，19 图整体）

| 方法 | abs median (m) | abs RMS (m) | rel median | rel RMS | 相对 EXP-035 pinhole 降幅 (absMed/absRMS/relMed/relRMS) | 相对 EXP-036 主降幅 | 判定 |
|---|---:|---:|---:|---:|---|---|---|
| EXP-035 pinhole `BA_jointR`（复现） | 0.030639 | 0.049113 | 0.7806% | 1.1604% | 基准 | — | 基线 |
| EXP-036 主 50 次（复现） | 0.032894 | 0.046413 | 0.7463% | 1.0962% | −7.36% / +5.50% / +4.40% / +5.53% | 基准 | 对照 |
| **primary sqc（PRIMARY）** | **0.026474** | **0.039124** | **0.6503%** | **0.9416%** | **+13.60% / +20.34% / +16.69% / +18.86%** | **+19.52% / +15.70% / +12.86% / +14.10%** | **positive** |
| V1 staged k | 0.033042 | 0.046609 | 0.7496% | 1.1004% | −7.84% / +5.10% / +3.97% / +5.16% | −0.45% / −0.42% / −0.45% / −0.39% | partial |
| sq uncentered | 0.027025 | 0.039371 | 0.6614% | 0.9467% | +11.80% / +19.84% / +15.27% / +18.41% | +17.84% / +15.17% / +11.37% / +13.63% | positive |
| sharedk + per-image f | 0.030796 | 0.038540 | 0.7536% | 0.9354% | −0.51% / +21.53% / +3.46% / +19.39% | +6.38% / +16.96% / −0.98% / +14.66% | negative（未收敛） |
| reg20 sqc | 0.026536 | 0.039079 | 0.6533% | 0.9407% | +13.39% / +20.43% / +16.31% / +18.93% | +19.33% / +15.80% / +12.46% / +14.18% | positive |
| cold fixedR sq | 0.027131 | 0.039394 | **0.6155%** | 0.9485% | +11.45% / +19.79% / **+21.15%** / +18.25% | +17.52% / +15.12% / +17.52% / +13.47% | positive |
| huber sqc | 0.030197 | 0.048843 | 0.7694% | 1.1543% | +1.44% / +0.55% / +1.44% / +0.52% | +8.20% / −5.24% / −3.09% / −5.31% | negative |

### 5.2 逐场景中心误差（Umeyama）

| 方法 | another_ET absMed / relMed / relRMS | ET absMed / relMed / relRMS | 场景 guard（ratio vs pinhole；显著降幅） |
|---|---|---|---|
| EXP-035 pinhole jointR | 0.02801 / 0.7136% / 0.9810% | 0.03550 / 0.8054% / 1.3316% | 基准 |
| EXP-036 主 50 次 | 0.02815 / 0.7172% / 0.9226% | 0.03834 / 0.8698% / 1.2613% | — |
| **primary sqc** | 0.03311 / 0.8436% / **0.9514%** | **0.02647 / 0.6006% / 0.9305%** | another ratio 1.182≤1.25；ET relMed −25.4% ≥20% → ✅ |
| V1 staged k | 0.02816 / 0.7175% / 0.9227% | 0.03701 / 0.8396% / 1.2691% | ratio 1.006 / 1.042；无 ≥20% 改善 → ❌ |
| sq uncentered | 0.03250 / 0.8279% / 0.9503% | 0.02703 / 0.6131% / 0.9427% | another ratio 1.160≤1.25；ET relMed −23.9% → ✅ |
| sharedk + per-image f | 0.03515 / 0.8955% / 1.0069% | 0.03080 / 0.6987% / 0.8490% | another ratio 1.255>1.25 → ❌ |
| reg20 sqc | 0.03307 / 0.8426% / 0.9523% | 0.02654 / 0.6020% / 0.9277% | another ratio 1.181；ET −25.2% → ✅ |
| cold fixedR sq | **0.02623 / 0.6683% / 0.9624%** | 0.02713 / 0.6155% / 0.9329% | **两场景 relMed 均改善**（ratio 0.937 / 0.764）→ ✅ |
| huber sqc | 0.02802 / 0.7139% / 0.9791% | 0.03572 / 0.8104% / 1.3220% | ratio 1.001 / 1.006；无 ≥20% → ❌ |

- **重点观察**：primary/sq/reg20 的 overall 改善主要来自 ET 场景（rel median −25%、rel RMS −30%、abs median −25%）；another_ET 场景 rel RMS 小幅改善（0.981%→0.951%）、Horn mAA 提升（28.57%→32.14%），但 abs/rel median 变差 18.2%（0.0280→0.0331；ratio 1.182 仍在预注册 ≤1.25 guard 内）。**cold fixedR sq 是唯一两场景 median 同时改善的变体**（another_ET 0.714%→0.668%、ET 0.805%→0.616%），但 metric 比 primary 低 2.15/1.92 pp；该差异体现了同一组 2000-track BA 数据上不同局部最优/初值的取舍，报告如实保留。
- 逐图中心误差与全部数值见 `EXP-037_results.json`（`variants.<name>.centers_eval`）。主方案最差图与基线对比（节选）：ET 场景原本较差的 `et003/et007/et008` 明显改善；another_ET 的 `et008/et002/et009` 等变化很小，`another_et010` 略变差（完整逐图列表在结果 JSON）。

### 5.3 旋转误差与中心方向误差（GT eval only）

| 方法 | 全局旋转误差中位 (deg) | 分量边世界方向误差 中位 / p90 (deg) |
|---|---:|---|
| pinhole jointR | 0.304 | 0.611 / 1.751 |
| **primary sqc** | 0.363 | **0.561 / 1.353** |
| V1 staged k | 0.330 | 0.700 / 1.686 |
| sq uncentered | 0.364 | 0.563 / 1.373 |
| sharedk + per-image f | 0.374 | 0.618 / 1.487 |
| reg20 sqc | 0.363 | 0.559 / 1.364 |
| cold fixedR sq | 0.332 | 0.553 / 1.406 |
| huber sqc | 0.304 | 0.629 / 1.740 |

- 径向 f+k BA 从 pinhole jointR 出发只对旋转做很小的再调整（非根旋转变化中位 0.026°/0.424°）；全局旋转中位 0.304°→0.363°（略退），但**分量边世界方向误差中位 0.611°→0.561°（改善）及 p90 1.751°→1.353°（改善）**，与中心/基线方向更一致；cold fixedR 的旋转中位 0.332° 更接近 pinhole 基线。

### 5.4 ETs-only metric（`third_party/metric.py::score`，临时过滤 GT/threshold 后清理）

所有提交均为 GT-free 标签 `cluster0`(10 图)/`cluster1`(9 图)/`outliers`(3 图 NaN)，19 行有效位姿；`metric.score` 与显式 breakdown 交叉校验全部一致（diff 0.0）；`max|c−(−R^T t)|≤1.33e-15`。

| 方法 | score | mAA | clusterness | A / 52 | Δscore (pp) vs EXP-036 主 | ΔmAA (pp) vs EXP-036 主 | Δscore / ΔmAA vs COLMAP pinhole | gap to COLMAP simple-radial (score / mAA) | another_ET Horn mAA；hits（0.002/0.005/0.008/0.01/0.02/0.04） | ET Horn mAA；hits |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| EXP-034 基线 TA（复现） | 3.7736% | 1.9231% | 100% | 1 | — | — | — | — | — | — |
| EXP-035 pinhole jointR（复现） | 34.9206% | 21.1538% | 100% | 11 | — | — | — | — | 28.57%；[3,3,3,4,6,7] | 12.50%；[1,3,3,3,4,5] |
| EXP-036 主 50 次（复现） | 40.0000% | 25.0000% | 100% | 13 | 基准 | 基准 | −2.42 / −1.92 | 21.94 / 19.87 | 35.71%；[3,4,4,5,6,7] | 12.50%；[3,3,3,3,4,5] |
| **primary sqc** | **51.4286%** | **34.6154%** | **100%** | **18** | **+11.4286** | **+9.6154** | **+9.01 / +7.70** | **10.51 / 10.25** | 32.14%；[3,4,4,4,5,8] | 37.50%；[1,3,4,4,5,8] |
| V1 staged k | 40.0000% | 25.0000% | 100% | 13 | 0.0000 | 0.0000 | −2.42 / −1.92 | 21.94 / 19.87 | 35.71%；[3,4,4,5,6,7] | 12.50%；[3,3,3,3,4,5] |
| sq uncentered | 51.4286% | 34.6154% | 100% | 18 | +11.4286 | +9.6154 | +9.01 / +7.70 | 10.51 / 10.25 | 32.14%；[3,4,4,4,5,8] | 37.50%；[2,3,4,4,5,8] |
| sharedk + per-image f | 47.0588% | 30.7692% | 100% | 16 | +7.0588 | +5.7692 | +4.64 / +3.85 | 14.88 / 14.10 | 28.57%；[3,3,4,4,5,7] | 33.33%；[3,3,3,4,6,7] |
| reg20 sqc | 51.4286% | 34.6154% | 100% | 18 | +11.4286 | +9.6154 | +9.01 / +7.70 | 10.51 / 10.25 | 32.14%；[3,4,4,4,5,8] | 37.50%；[1,3,4,4,5,8] |
| cold fixedR sq | 49.2754% | 32.6923% | 100% | 17 | +9.2754 | +7.6923 | +6.86 / +5.77 | 12.66 / 12.18 | 28.57%；[3,4,4,4,5,7] | 37.50%；[2,3,4,4,5,8] |
| huber sqc | 34.9206% | 21.1538% | 100% | 11 | −5.0794 | −3.8462 | −7.50 / −5.77 | 27.02 / 23.72 | 28.57%；[3,3,3,4,6,7] | 12.50%；[1,3,3,3,4,5] |
| COLMAP pinhole（EXP-001，参考，未重跑） | 42.42% | 26.92% | 100% | — | — | — | 基准 | — | — | — |
| COLMAP simple-radial（EXP-023 均值，参考，未重跑） | 61.94% | 44.87% | 100% | — | — | — | — | 基准 | — | — |

- 指标口径：阈值 `[0.002,0.005,0.008,0.01,0.02,0.04]`、`skip_top_thresholds=2`、`to_dec=3`；mAA 仅统计 0.008/0.01/0.02/0.04 四个阈值超出 3 张的命中，分母 `4×[(10−3)+(9−3)]=52`，单次命中=1.9231 pp；`score=2·mAA·clusterness/(mAA+clusterness)`。
- **主方案提升来源（A 13→18，+5 个命中）**：ET 场景 Horn hits [3,3,3,3,4,5]→[1,3,4,4,5,8]，beyond **3→9（+6：0.008 3→4、0.01 3→4、0.02 4→5、0.04 5→8）**；another_ET [3,4,4,5,6,7]→[3,4,4,4,5,8]，beyond **10→9（−1：0.01 5→4、0.02 6→5、0.04 7→8）**；合计 A=**18/52**，mAA 34.62% 相对 pinhole 21.15% 提升 63.6%。
- **Umeyama 全场景对齐命中（非 metric 默认 Horn 三点子集）**：primary another_ET [0,1,1,2,4,5]（0.01 m 2 张、0.02 m 4、0.04 m 5），ET [0,0,0,0,3,5]；相对 pinhole jointR another_ET [0,0,1,2,4,6]、ET [0,0,0,0,0,5]，说明改善不仅是三点子集对齐伪影，ET 全场景对齐在 0.02/0.04 m 上从 0/5 提升到 3/5。
- **与 COLMAP 对比**：primary 51.43%/34.62%/100% 明显超过 COLMAP pinhole 参考 42.42%/26.92%（+9.01/+7.70 pp），但仍低于 COLMAP simple-radial 参考 61.94%/44.87%（−10.51/−10.25 pp，约达 83%/77% 的指标水平）；本次未重跑 COLMAP pipeline，pinhole/simple-radial 参考取自 `EXPERIMENT_LOG.md`（EXP-001、EXP-023 均值）。

### 5.5 主方案逐图内参与角点径向尺度（primary sqc）

comp0（another_ET，360×640，f0 535.93–554.43，r0²=0.11082）：

| 图像 | k | f/f0 |
|---|---:|---:|
| another_et_another_et001.png | +0.01591 | 0.99716 |
| another_et_another_et002.png | +0.00335 | 0.99957 |
| another_et_another_et003.png | +0.01747 | 0.99527 |
| another_et_another_et004.png | −0.00543 | 0.99974 |
| another_et_another_et005.png | +0.00943 | 0.99814 |
| another_et_another_et006.png | +0.00307 | 0.99823 |
| another_et_another_et007.png | −0.00249 | 0.99657 |
| another_et_another_et008.png | +0.00421 | 1.00091 |
| another_et_another_et009.png | −0.00899 | 1.00037 |
| another_et_another_et010.png | −0.02138 | 1.00372 |

comp1（ET，480×640，f0 716.88–727.96，r0²=0.07183）：

| 图像 | k | f/f0 |
|---|---:|---:|
| et_et000.png | −0.10140 | 0.97205 |
| et_et001.png | −0.11968 | 0.97101 |
| et_et002.png | −0.10304 | 0.96789 |
| et_et003.png | −0.09830 | 0.97430 |
| et_et004.png | −0.11371 | 0.98149 |
| et_et005.png | −0.12497 | 0.98109 |
| et_et006.png | −0.10098 | 0.97282 |
| et_et007.png | −0.10255 | 0.96819 |
| et_et008.png | −0.12303 | 0.98268 |

- 与 EXP-036 主方案（f 固定）相比，f+k 使 ET 场景 k 从约 −0.08 移向 −0.10..−0.125，同时 f 下降 1.7%–3.2%；comp0 变化很小（k ±0.02、f ±0.5%）。这符合“recon_pinhole 的 COLMAP pinhole f 已部分吸收径向尺度，ET 场景仍有 f–k 再分配空间”的解释；所有角点径向尺度 0.96–1.008，图像不折叠。

---

## 6. 预注册判据核对

| 判据 | 摘要 | **primary sqc** | V1 staged k | sq uncentered | sharedk+f | reg20 sqc | cold fixedR sq | huber sqc |
|---|---|---|---|---|---|---|---|---|
| `sanity_reproduction` | 静态/公式/模型等价/FD + RA/TA/tracks/pinhole/EXP-036 主复现 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `ba_converged` | 两分量最终阶段 success=True 且非上限、cost 降、obs/track RMS 降、深度正、gauge ok、约束满足 | ✅（94/474 of 800） | ✅（91/650） | ✅（52/494） | ❌ comp1 800/800 cap | ✅（92/513） | ✅（165/436） | ❌ S2 fail；comp1 cap |
| `center_ok` | 整体四项 ≤ pinhole 且 ≤ EXP-036 主；至少一项 ≥10% 降幅；场景 guard | ✅（−13.6/−20.3/−16.7/−18.9%；another ratio 1.182、ET −25.4%） | ❌（absMed 变差 7.8%） | ✅（−11.8/−19.8/−15.3/−18.4%；ET −23.9%） | ❌（absMed ratio 1.255>1.25；absMed 差 0.5%） | ✅（−13.4/−20.4/−16.3/−18.9%；ET −25.2%） | ✅（−11.5/−19.8/−21.2/−18.3%；两场景改善） | ❌（absRMS 差 5.2% vs EXP-036 主；无 ≥20% 改善） |
| `metric_ok` | clusterness=100% 且 score>42.42% 且 mAA>26.92% | ✅ **51.43/34.62/100** | ❌ 40.00/25.00 | ✅ 51.43/34.62 | ✅ 47.06/30.77 | ✅ 51.43/34.62 | ✅ 49.28/32.69 | ❌ 34.92/21.15 |
| `positive` | 以上四项全满足 | ✅ **True** | ❌（partial） | ✅ True | ❌ | ✅ True | ✅ True | ❌ |
| verdict | — | **positive** | partial | positive | negative | positive | positive | negative |

- **overall_verdict = positive**（PRIMARY = `staged_fk_scaled_centered`）；`secondary_positive_with_sanity = [staged_fk_scaled_uncentered, staged_fk_scaled_reg20, staged_fk_scaled_uncentered_cold_fixedR]`。
- 正判据是在查看最终结果前按任务要求写入预注册文件并实现的（含场景 guard 与全部四项整体中心指标同时不劣于两个基线）；未在结果后调整阈值、判据或重跑选优。

---

## 7. 讨论、异常与局限

1. **为什么分阶段+线性径向基解决了收敛**：
   - 阶段 1 固定位姿/点只优化内参，问题在 (s,q) 下对每相机近似 2 维线性最小二乘，3–4 次即收敛，先把径向/焦距尺度从当前位姿中解出；阶段 2 固定内参做 jointR pose/points，将位姿点云移到与新内参一致的位置（comp1 21 次，cost 11431.8→11381.8）；阶段 3 联合优化时已处在良好盆地，sq/sq_c 的线性化列（`x` 与 `x r²`/`x(r²−r0²)`）避免了 direct f+k 的乘积耦合，最终 ftol 收敛。
   - 对比：V1（k-only，f 固定）虽然 staging+800 也收敛，但只能小步重分配、metric 停在 40%/25%；EXP-036 post-hoc f+k 400 次未收敛且 metric 49.28%/32.69%，本次 sq/sq_c 在 494/474 次真正 ftol 收敛、cost 更低（10869.9/10864.0 vs 10894.4）且 metric 升至 51.43%/34.62%。
   - 消融：sq（不中心化）与 sqc（中心化）最优模型相同，sqc 把 comp0/comp1 的 |cos| 降至 0.53/0.74，最终 cost 更低（8563.93/10864.00 vs 8564.21/10869.91）、整体中心指标略优，但阶段 3 迭代数 comp0 94 vs 52、comp1 474 vs 494（comp1 略少、comp0 略多）；说明中心化主要改善参数夹角与最终谷底质量，收敛次数收益依赖分量/路径，并非单调加速。
2. **正则化**：w_k=w_s=20 px 的弱 L2（惩罚残差 max 0.44/0.30 px ≪ f_scale=4px）与无正则 primary 指标几乎完全一致（metric 相同，中心差异 ≤0.003 m/0.003 pp），且 comp1 迭代 513 vs 474、数据 cost 10863.36 vs 10864.00（总目标含惩罚略高）——在 20 个内参 vs 18,788 观测的设定下**未见需要正则化的过拟合证据**；更弱/更强权重与不同季节的探索性草稿出现过拖慢收敛（未纳入最终结果），故最终只报告预注册的 w=20 配置并判定“无实质增益亦无损害”。
3. **共享 k**：ETs 两个分量内各自只有单一分辨率（comp0 360×640、comp1 480×640），shared k 即每分量 1 个 k。ET 场景各图 k 高度一致（primary 中位 −0.103、范围 −0.125..−0.098）看似适合共享，但共享约束迫使 comp1 在 800 次仍处平坦尾段（cost 10892.8 高于 per-image 的 10864–10870），metric 也降至 47.06%/30.77%；说明每图间的 k/f 小差异对位姿/中心有用，强行共享不值得。
4. **初始化**：cold fixedR sq 从差得多的初值出发（fixedR cost 23304/27906，obs RMS 2.73/3.35 px）经 S1/S2/S3 收敛到 cost 8562.6/10864.9（与 warm start 相当，comp0 甚至略低），metric 49.28%/32.69%、中心 rel median 0.6155%（最佳）、两场景 median 均改善。开发期草稿中 cold+sqc 曾在 comp1 800 次未收敛，因此最终预注册将冷启动变体定为无数据依赖 r0² 的 sq；最终干净运行验证 sq 冷启动收敛。这说明方法对初值有一定稳健性，也说明在平坦谷底中 centering/路径会改变收敛速度，但最终 metric 仍以 primary sqc 最佳。
5. **损失函数**：huber f_scale=4 在本数据上表现差（阶段 2 soft_l1 cost 上升、comp1 不收敛、metric 退回 34.92%/21.15%），说明 `soft_l1` 的平滑降权更匹配“多数 <4 px、少数 20–60 px 离群观测”的残差分布；未做 f_scale 网格搜索，保持与 EXP-035/036 一致的 f_scale=4。
6. **场景差异与局限**：
   - another_ET（360×640，f≈540）k≈±0.02、f±0.5%，metric Horn mAA 35.71%→32.14%（beyond 10→9），abs/rel median 变差 18%（ratio 1.182），仅 rel RMS 与 Umeyama 命中改善；ET 场景（480×640，f≈722）k≈−0.10..−0.125、f −1.7%..−3.2%，metric Horn mAA 12.5%→37.5%，是 overall 提升主来源。两场景 f–k 可辨识性差异可能与 COLMAP pinhole 初始 K/分层重建有关（K 循环性，recon_pinhole 来自同批 matches 的 COLMAP pinhole BA，本次径向参数是在其上的局部修正，并非独立标定）。
   - 仅 4,000 条多视图轨迹 / 18,788 观测（每分量 2,000），未使用全部有效 12,617 点，未做二次 outlier 剔除、全量局部 BA 或跨分量联合；仅 SIMPLE_RADIAL（单 k、fx=fy、主点固定图像中心）；未测 RADIAL/切向/主点自由。
   - metric 阈值极严（0.002–0.04 m ≈ 场景 RMS 4 m 的 0.05%–1%），单命中 1.9231 pp；Horn 三点子集对齐与 Umeyama 全场景对齐结果已分别报告，主方案在 Umeyama 全场景下 ET 0.02/0.04 m 为 3/5 张、another_ET 0.02/0.04 m 为 4/5 张，仍非严格 0.002–0.01 m 级别定位；距 COLMAP simple-radial（全量匹配增量 SfM + 逐图 free f/k + 多轮 BA）仍有 10.51/10.25 pp 差距。
   - 仅 ETs 公开训练集，未提交 Kaggle；COLMAP 参考来自历史日志未重跑。
7. **异常/开发透明记录**：
   - 开发期草稿（已删除，不计入最终结果）用于确认 staging schedule、sq/sq_c、正则与冷启动行为；最终脚本首次完整运行在 §5 判据汇总处因 `f"comp{cid}"` 双前缀 KeyError 崩溃（所有优化/评估已完成但未写结果 JSON），同时发现 pinhole 等价性 sanity 因两模型 gauge 定义不同出现 jac_diff 607（残差差 1.14e-13）；两处均为纯实现/校验 bug，修复后重新预注册（新 prereg sha `d07f81eb…`）并完成单次干净运行（脚本 sha 起止一致 `49ac52de…`）；修复前崩溃运行产生的提交文件已删除/覆盖，不进入报告。
   - 首次完整运行曾因 pinhole 等价性检查中 `(J35-J37).toarray()` 稠密化产生 ~1.8 GB 瞬时内存尖峰；最终脚本改为稀疏差分（不稠密化），RSS 峰值降至 159.5 MB。
   - `huber` 变体的“数据鲁棒 cost”按 soft_l1 计算以保持可比，非 scipy huber 目标值；其 `reproj_improved=False`（comp1）与 stage 失败均如实记录。

---

## 8. 资源、清理与完整性

| 项目 | 数值 |
|---|---|
| 环境 | Python 3.10.20、Windows-10-10.0.19045-SP0、numpy 2.2.6、cv2 4.13.0、scipy 1.15.3、h5py 3.12.1、pycolmap 3.11.1、psutil 7.2.2；`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`OPENBLAS/NUMEXPR=4`、`cv2.setNumThreads(4)`；CPU only（16 逻辑核宿主，单进程限制 4 线程） |
| 总 wall | **102.91 s**（UTC 12:11:26→12:13:09；`script_sha256_at_start == script_sha256_at_end == 49ac52dece083ce2…`） |
| 阶段耗时 | 静态 sanity 0.19 s；数据加载+RA+TA+轨迹+pinhole BA 复现 4.05 s；新模型等价/FD 0.20 s；耦合诊断 1.25 s；EXP-036 主方案复现 2.03 s；各变体：primary 11.88 s、V1 staged k 11.87 s、sq uncentered 11.34 s、sharedk+f 17.08 s、reg20 12.67 s、cold fixedR 12.85 s、huber 17.15 s；cleanup 0.0005 s |
| CPU / 内存（psutil 0.1 s，951 samples） | 进程 CPU 平均 **99.70%**（≈1 核）、峰值 **129.0%**；系统 CPU 平均 15.20%、峰值 42.5%；CPU user 93.81 s + sys 8.94 s；RSS 平均 **148.31 MB**、峰值 **159.50 MB**，峰值工作集 160.82 MB；无 GPU |
| 清理 | 脚本清理 `EXP-037_tmp/gt_ETs.csv`、`EXP-037_tmp/th_ETs.csv` 共 2 文件 **5,559 B**，删除 tmp 目录（`tmp_dir_removed=True`）；交付前删除开发期草稿 `EXP-037_dev1.py`、`EXP-037_dev2.py`、两份 dev 日志及 console 日志（5 文件共 213,303 B）；保留预注册/脚本/结果/日志/提交 CSV（小文件，无大数据残留） |
| 完整性 | 受保护目标 150 文件（`work/featureout` 全部、`data` 全部、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION}.md`）前后 size/mtime_ns/sha256 全一致；额外只读目标（EXP-033..036 全部产物与脚本、既有 `__pycache__`）共 39 文件；合计 189 文件 `all_unchanged=True`（added/removed/changed 均空）；`EXPERIMENT_LOG.md` 脚本运行期间未改动（`experiment_log_untouched_by_script=True`），脚本结束后仅追加 EXP-037 一行 |
| 源数据哈希 | ETs keypoints `a5b3f9aca75ede5b…`、matches `022876f4ae21be7a…`（与 EXP-033..036 一致）；参考脚本 sha256：EXP-033 `732782ab76030337…`、EXP-034 `e735629c42b4fdcf…`、EXP-035 `e7baa8af82afc2f3…`、EXP-036 `13cb943ef17f91f7…` |

---

## 9. 产出文件与复现

产物（`work/experiments/`，`EXP-037_*`）：

- `EXP-037_staged_radial_ba.py`（125,072 B；sha256 `49ac52dece083ce2c49b5fb6793576d0922e229ee87860ce3c2d5d0f76812bed`）：完整脚本（预注册、sanity、RA/TA/tracks/pinhole/EXP-036 主复现、耦合诊断、7 变体、评估/metric、判据、资源/清理/完整性）。
- `EXP-037_preregistration.json`（15,296 B；sha256 `d07f81eb97fb71fa02aba5f637238b475d723d817d0041931bb4bd56f2e3983d`）：运行前落盘的假设/配置/判据。
- `EXP-037_results.json`（525,794 B；sha256 `41e883dcd08cb9d7d97bebae13402aada023f252c72b2e5917907d014bca301b`）：全部结构化结果（meta/sanity/复现/诊断/变体/判据/资源/清理/完整性）。
- `EXP-037_analysis.log`（42,723 B；sha256 `96d7e2226a9129f58de4549df4da5f523594b0a4d71347bdfc200035a3922390`）：完整运行日志。
- 提交文件（均为 19 有效 + 3 outliers NaN，GT-free 标签）：
  - `EXP-037_submission_primary_fk_sqc.csv`（3,794 B；sha256 `f2a96b7daa86997500ce940597907cb4fcd227c409780324d3ed94ddaf480c99`）— **主方案**；
  - `EXP-037_submission_staged_k.csv`（3,795 B；`7c602786…`）— V1 staged per-image k；
  - `EXP-037_submission_fk_sq_uncentered.csv`（3,794 B；`08f9e300…`）— sq uncentered；
  - `EXP-037_submission_sharedk_perimagef.csv`（3,794 B；`6ff4cd4d…`）— shared k + per-image f；
  - `EXP-037_submission_fk_sqc_reg20.csv`（3,794 B；`827144a5…`）— reg20；
  - `EXP-037_submission_fk_sq_cold_fixedR.csv`（3,794 B；`c6600a0d…`）— cold fixedR sq；
  - `EXP-037_submission_fk_sqc_huber.csv`（3,795 B；`96729c9f…`）— huber 消融；
  - 复现对照：`EXP-037_submission_pinhole_jointR_repro.csv`（`fd63d2c0…`，同 EXP-035 jointR）、`EXP-037_submission_exp036_main_repro.csv`（`ab0dc540…`，同 EXP-036 主）、`EXP-037_submission_baseline_TA_repro.csv`（`1b2b7063…`，同 EXP-034/035 baseline）。
- `EXP-037_report.md`：本报告。
- `learning/experiments/EXPERIMENT_LOG.md`：脚本结束后追加 EXP-037 一行（状态“已完成，结果待讲解”）。

复现命令（项目根目录 PowerShell；纯 CPU 约 103 s）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& tools\run_env.ps1 -u work\experiments\EXP-037_staged_radial_ba.py
```

---

## 10. 一句话结论

针对 EXP-036 径向 BA 的 50 次上限与 f–k 共线平坦谷底，EXP-037 以“内参 only → 位姿/点固定内参 → 联合全部”的分阶段 BA（caps 60/150/800）配合 per-image f+k 的线性径向基与 r² 中心化正交预条件（sqc，soft_l1 f_scale=4px，pinhole jointR 热启动）使两分量真正 ftol 收敛（94/474 次，非上限），把整体中心误差降至 abs median **0.02647 m**（相对 pinhole jointR −13.6%、相对 EXP-036 主 −19.5%）、abs RMS **0.03912 m**（−20.3% / −15.7%）、rel median **0.6503%**、rel RMS **0.9416%**，ETs-only metric 提升至 **51.43% / 34.62% / 100%**（A=18/52，相对 EXP-036 主 +11.43/+9.62 pp，超过 COLMAP pinhole 参考 42.42%/26.92% 约 +9.0/+7.7 pp，距 COLMAP simple-radial 61.94%/44.87% 仍差约 10.5/10.3 pp），**全部预注册正判据满足，overall_verdict = positive**；次变体表明无中心化线性基、弱 L2 正则（w=20 px）与 fixedR 冷启动同样收敛并达正判据（metric 49.28–51.43%），而 k-only（40%/25%）、shared k（47.06%/30.77%，comp1 未收敛）和 huber（34.92%/21.15%，多阶段未收敛）不达正判据；总 wall 102.91 s、RSS 峰值 159.5 MB、189 文件受保护/只读完整性前后一致、未提交 Kaggle。
