# EXP-049 报告：支持均衡加权（SBW）扩展 seed 复现验证（holdout 404/505 + 5-seed 汇总，ETs）

- 状态：**已完成，结果待讲解**
- 日期：2026-12-23（最终干净运行 UTC 2026-12-23T07:46:20Z → 07:49:28Z）
- 数据：ETs（22 图；2 个 GT-free 分量：comp0 `another_ET` 10 图、comp1 `ET` 9 图；3 张离群图无位姿；19 有效相机）
- 运行环境：纯 CPU 4 线程（`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`、`cv2.setNumThreads(4)`）；无 GPU、无外部权重、无 Kaggle 提交
- 预注册：`work/experiments/EXP-049_preregistration.json`（22,646 B；sha256 `ae77f14540c0c7828586c867f3d9a6e8355e1d90b851374830498f1f2377dcf7`；在任何 EXP-049 真实数据 BA 计算前写入，运行起止一致）
- 脚本：`work/experiments/EXP-049_sbw_extended_seeds.py`（100,615 B；sha256 `c1def6838024b0745c470c82ce02064c56857f167011d6e7f2f5ebfd93ae8a42`，运行起止一致）
- 产物：`EXP-049_results.json`（1,149,521 B；sha256 `61da6cc4b09f33c6d279a7d841b64d05ad3dd5d6c0aa0128bdb838844d78fe0a`）、`EXP-049_analysis.log`（18,556 B；sha256 `df7322f228892983739c482bfde83a340bc897fc7a6a83f77c7212a3a73e71bd`）、`EXP-049_runs_summary.csv`（5,846 B；4 行；sha256 `bac19a3f79f6ba246e44db097a20e46621ce4d8b96c3cdd1891f8d48804534ca`）、`EXP-049_submission_*.csv`（4 个）、本报告
- 总 wall：**187.50 s（3.13 min，优于 6–9 min 目标）**；进程 CPU 均值 99.77% / 峰值 129.0%；RSS 均值 157.92 MB / 峰值 174.20 MB（Peak WSet 176.11 MB）
- GT 使用：GT labels/thresholds 仅用于官方 `third_party/metric.py` 评分、逐相机误差/旋转标注、低支持组误差与 5-run GT 均值；**C1/SBW 的相机选择、α_i/W_i/n_ref/权重缩放/guard/BA/停止全部 GT-free**（每 run 只用自身 fresh S3 残差的 V2 基础权重）。

---

## 0. 核心结论

1. **基线/存档核对与静态 sanity 全部通过（无需重跑 legacy 3 seeds BA）**：
   - 静态 sanity（orientation / pycolmap SIMPLE_RADIAL 公式 / 合成 radial BA / pinhole 等价）全过（公式 max diff 5.68e-14 px）；RA/TA/tracks pool 复现通过（RA 中位 1.4810°、keep_edges=57）。
   - Fresh 选择复现：det + legacy 101/202/303 与 EXP-041 C1 存档及 EXP-048 SBW 存档 selection 一致；holdout 404/505 与 EXP-043 C1 存档一致（404：comp0 2000/8311 obs sha16 `97118744955ef8ea`、comp1 2000/7444 `f286b89dc59e8a0b`；505：comp0 2000/8266 `a00d918378ee1079`、comp1 2000/7422 `115d2477960dc8ce`）。
   - 存档 CSV/结果自洽复核（8 个 EXP-041/048 存档 CSV + EXP-048 C1 det repro）：sha256 全匹配；按官方 `metric.py` 由 CSV 重算 score/mAA/clusterness/A 与存档差 <1e-6（A 精确相等、逐场景 hits 相等）；CSV 重建中心/旋转误差与存档差 <1e-7 m / <1e-3°；存档 FD 全通过（全局最大 5.92e-9 ≤ 5e-8）；C1 4-run spread 由存档 CSV 重算与 EXP-044 表最大差 mm 3.02e-7 / rel% 3.91e-8 / rot 6.78e-8，一致。
   - **Fresh holdout C1 404/505 逐项精确复现 EXP-043 存档**：selection/stages nfev/status/final cost/metric/centers/rotation/逐相机误差差 **0.0**；提交 CSV sha256 与 EXP-043 完全相同（404 `169d6fbf…`、505 `574f52bb…`）。
   - Fresh holdout 全阶段解析 Jacobian FD 全通过，最大相对误差 **5.05e-9**（≤5e-8）。

2. **Holdout 404/505 paired 验证：两个独立 seed 全部复现 SBW 增益，且严格收敛/覆盖全过**：
   - 两个 holdout seed 的 C1 与 SBW 共 8 个 run-分量，全阶段（S1–S4）均 `success=True, status=2` 非 cap（S4 nfev 均 <4800）、深度全正、gauge 0、k/f 未碰界、FD 通过、clusterness 100%、覆盖/权重 guard 全过、无零观测相机、pair 覆盖不降、全部 2000 tracks 与全部观测保留。
   - **seed404**：C1 47.0588%/30.7692%/100（A=16/52，absMed 25.278 mm、absRMS 37.161 mm、relRMS 0.8913%）→ SBW **49.2754%/32.6923%/100（A=17/52，+1 hit；absMed 24.518 mm、absRMS 36.030 mm、relRMS 0.8649%）**；Δscore **+2.2165 pp**、ΔmAA **+1.9231 pp**、ΔA **+1**、ΔrelRMS **−0.0264 pp（ratio 0.9704）**。
   - **seed505**：C1 53.5211%/36.5385%/100（A=19/52，absMed 24.826 mm、absRMS 33.497 mm、relRMS 0.8111%）→ SBW **55.5556%/38.4615%/100（A=20/52，+1 hit；absMed 24.848 mm、absRMS 32.774 mm、relRMS 0.7935%）**；Δscore **+2.0344 pp**、ΔmAA **+1.9231 pp**、ΔA **+1**、ΔrelRMS **−0.0176 pp（ratio 0.9783）**。
   - Holdout 2-seed 平均：C1 50.2900%/33.6538%/A17.5、relRMS 0.8512% → SBW **52.4155%/35.5769%/A18.5、relRMS 0.8292%**（Δ +2.1255 pp / +1.9231 pp / +1.0 hit / relRMS ratio **0.9742**）。两个 holdout seed 的 relRMS 均严格改善、absRMS 均改善、ΔA 均为 +1（无 ≥2-hit collapse）。
   - SBW 在 holdout 上 α∈[0.8124,1.9338]、**0 次 clip**、无相机 scaled 平均权重 <0.80、基础 V2 guard 绑定 0、base frac min ≥0.9908、scaled frac min ≥0.8091；缩放后每 track 正权重观测 ≥3、基础 active≥2；如 EXP-048 已披露，`w'≥0.5` 活跃数在 1–3 条 track 上可降至 0/1（未影响预注册覆盖判据）。

3. **5-seed 配对汇总（101/202/303 存档已校验 + 404/505 fresh）全面优于 C1**：
   - 5-seed 均值±std（ddof=0）：**score 55.0482±3.8904%** vs C1 53.0197±3.6091%（**Δ +2.0285 pp，严格 >**）；**mAA 38.0769±3.7290%** vs 36.1538±3.3086%（**Δ +1.9231 pp，严格 >**）；**A hits 19.8±1.939** vs 18.8±1.720（Δ +1.0）；**relRMS 0.7938±0.0441%** vs 0.8136±0.0463%（**Δ −0.0198 pp，严格 <**）；absRMS 32.675±1.996 vs 33.493±2.133 mm（Δ −0.818 mm）；absMed 23.823±1.820 vs 24.071±2.314 mm（Δ −0.248 mm）；relMed 0.5555±0.0555% vs 0.5641±0.0493%（−0.0086 pp）；rotMed 0.3554±0.0608° vs 0.3566±0.0529°（−0.0012°）。
   - 逐 seed ΔA：101 +2、202 +1、303 0、404 +1、505 +1；**无任何 seed 触发 ≥2-hit collapse**（所有 ΔA ≥ −1）。
   - Legacy 3 seeds（101/202/303）均值与 EXP-048 存档一致：SBW 56.8033/39.7436/0.7701% vs C1 54.8395/37.8205/0.7885%；holdout 2 seeds 均值：SBW 52.4155/35.5769/0.8292% vs C1 50.2900/33.6538/0.8512%。
   - Horn 离散解释：seed404/505 的 +1 hit 均来自 `another_ET` 场景 0.04 m 阈值 hits 7→8，ET 场景 hits 不变；按 EXP-047 口径，±1 hit（1.9231 pp）可由 Horn RANSAC 三元组/模型选择在阈值边界的跳变产生，不能单独等同几何提升；连续 relRMS/absRMS 在两个 holdout、全部 5 个 seed 上均改善，与 +1 hit 方向一致。

4. **预注册判定：`strong_positive`（强正）**。`sanity_repro_ok=True`、`holdout_gate_all_ok=True`、`holdout_center_ok=True`、`holdout_no_collapse_2hits=True`、5-seed mean score/mAA 严格 > C1、mean relRMS 严格 < C1、`no_seed_collapse_2hits_5seed=True`；所有 negative flags 为 False。按预注册规则，**最佳配置为固定 SBW 公式（`SBW`）**：确定性 SBW（EXP-048 存档已校验：57.5342%/40.3846%/100、relRMS 0.8610%）metric 与 C1 det 持平、连续中心更好；5-seed 均值 55.0482%/38.0769%/0.7938%；建议将 SBW 作为当前 ETs 推荐确定性主候选配置，EXP-041 C1_v2_budget4800 保留为可复现基线。
   - 低支持组（5-seed 同 6 相机）：spread_rel ratio **0.975**、spread_mm ratio **0.976**、5-run GT abs ratio **0.940**（28.53 vs 30.36 mm，5/6 相机改善）；仍未达到 EXP-048 旧强正门槛 ≤0.90（EXP-049 预注册的 strong_positive 判据不含该 ≤0.90 门槛，仅作报告/与 EXP-048 对比；最小 ratio 0.940）。

5. **异常/失败尝试披露**：最终干净运行前有两次脚本字段访问失败：首次在存档校验处 `KeyError: 'scene_map'`（`scene_map` 位于 `pipe` 而非 `base`，尚未运行任何 BA）；第二次在 seed404 C1 S4 完成后汇总 gate 时 `KeyError: 'convergence_ok'`（M45 gate 字典无此字段，已改为由显式阶段/覆盖检查计算）；两次均未写出结果 JSON，修正脚本字段访问后干净跑完（`started_utc`/`finished_utc` 与结果一致），预注册文件 sha 始终未变（`ae77f145…`）。

---

## 1. 假设、预测与预注册设计

预注册在真实 EXP-049 BA 计算前写入 `EXP-049_preregistration.json`（sha256 `ae77f145…`，运行前后一致）。固定规则、无参数/阈值/α/clip 网格、不删 seed。

| 假设 | 预注册预测 | 结果 |
|---|---|---|
| **H0 基线/存档/确定性** | 静态 sanity、RA/TA/pools、det+3 legacy+2 holdout 选择复现全部通过；EXP-041 C1 与 EXP-048 SBW 存档 det+3 seeds CSV 自洽（sha/metric/中心/旋转/FD）；fresh holdout C1 404/505 精确复现 EXP-043；无需重跑 legacy 3 seeds BA | **全部通过**（差 0；FD max 5.05e-9/5.92e-9；CSV sha 全匹配） |
| **H1 holdout SBW 复现** | 完全同一固定 SBW 公式在 404/505 上复现 legacy 增益：严格收敛/覆盖全过、连续 relRMS 改善、无 ≥2-hit collapse；5-seed paired mean score/mAA 严格 > C1、relRMS < C1 | **支持**：404/505 均 +1 hit、relRMS −0.0264/−0.0176 pp；5-seed mean score +2.0285 pp、mAA +1.9231 pp、relRMS −0.0198 pp |
| **H2 Horn 离散解释** | ±1 hit 可能来自 Horn RANSAC 三元组/阈值边界跳变；以连续中心误差为主，不把 +1 hit 单独当几何提升证据 | **支持**：两个 holdout +1 hit 均来自 another_ET 0.04m 阈值 7→8；连续 relRMS/absRMS 同向改善 |
| **H3 5-seed spread** | 5 个解对齐到同一 GT-free 参考比较低支持/非目标/全体 spread 与 5-run GT abs；不把 spread 作为 EXP-049 strong 门槛 | **报告**：目标组 spread ratio 0.975、GT abs ratio 0.940；全体 ratio 0.995/0.976；均未 ≤0.90 |

**固定设计摘要**：
- 复用 EXP-048/046/045/044/041/040/039/038/037/035/034/033 只读模块；`PRIMARY_CFG`=`staged_fk_scaled_centered`（sqc per-image f+k，`soft_l1 f_scale=4px`，trf `x_scale='jac'`，tol 1e-7，bounds 不变）。
- 阶段：S1 cap 60 / S2 150 / S3 1500（均无权）→ S3 后按 V2 规则计算并冻结基础权重 `w_ij`（r>8px `1/(1+((r−8)/4)^2)`，floor 0.02，每图保留≥0.80、每 track ≥2 obs w≥0.5、guard 0）→ SBW：`W_i=Σ_j w_ij`、`n_ref=median_i W_i`、`α_i=clip(sqrt(n_ref/W_i),0.5,2.0)`、`w'_ij=α_i w_ij`（冻结于 S3；不删 track/obs；缩放后不二次 guard）→ 单阶段 weighted S4 cap 4800（自 S3 warm start）。
- Holdout flow：固定 seeds **404、505**（与 EXP-038/041/043/048 相同 `random_uniform_multiview_2000` 规则），每 seed fresh selection + pinhole jointR + fresh S1–S3 一次；从**同一 S3 状态与 V2 基础权重**分别运行 C1 S4（V2 权重）与 SBW S4（w'），各自评估/保存提交 CSV；C1 fresh 核对 EXP-043 存档。
- Legacy flow：不重跑 BA；校验 EXP-041 C1 det+101/202/303 与 EXP-048 SBW det+101/202/303 存档结果/CSV（sha+官方 metric+中心/旋转+FD），fresh selection 复现；EX-048 C1 det repro CSV 亦校验。
- 5-seed：`[101,202,303,404,505]`；逐 seed 配对 C1/SBW；报告 per-seed/均值±std/中位/范围/ΔA。
- 低支持目标组（GT-free）：每 run/分量按选中轨迹的每相机 obs 数取 Q1，目标=`obs≤Q1`；5-seed union 为 primary，det 固定组、非目标、全体 19 相机并列报告。
- 5-seed spread：seeds 101/202/303 存档 CSV + 404/505 fresh CSV 位姿，逐分量 Umeyama Sim(3) 对齐到**同一公共参考** = EXP-041 C1 确定性 CSV 位姿，scale_ref=该 det 分量场景 RMS 半径；跨 5 解中心 spread RMS、相对 spread、旋转 spread RMS；5-run 平均 GT abs/rel 误差（eval-only）同表。

---

## 2. 基线、静态 sanity 与存档核对

| 检查项 | 本次结果 | 判定 |
|---|---|---|
| 静态 sanity（orientation / SIMPLE_RADIAL 公式 / 合成 radial BA / pinhole 等价） | 全通过（公式 max diff 5.68e-14 px） | ✅ |
| RA/TA/tracks pool 复现 | RA 中位 1.4810°、keep_edges=57、ra/ta/pools ok | ✅ |
| Fresh 选择复现（det + legacy 101/202/303 vs EXP-041/048；holdout 404/505 vs EXP-043） | 全部 tracks=2000、obs/sha16 精确一致（见 §0.1 与 JSON selection_repro） | ✅ |
| 存档 CSV sha 校验（EXP-041 C1 det/101/202/303；EXP-048 SBW det/101/202/303；EXP-048 C1 det repro） | 9/9 sha256 匹配（EXP-041 C1 det=`4087ba46…`、SBW det=`81271fd4…` 等） | ✅ |
| 存档 CSV 官方 metric 重算 | 8/8 通过，score/mAA/cluster/A/逐场景 hits 与存档一致（差 <1e-6；A 精确同） | ✅ |
| 存档 CSV 中心/旋转重算 | 8/8 通过（差 <1e-7 m / <1e-3°） | ✅ |
| 存档 Jacobian FD | 8/8 运行×2 分量全通过；max 5.92e-9（C1 seed303）；SBW max 5.15e-9 | ✅ |
| C1 4-run spread 重算 vs EXP-044 表 | max diff mm 3.02e-7 / rel% 3.91e-8 / rot 6.78e-8 | ✅ |
| Fresh holdout C1 404/505 vs EXP-043 存档 | selection/stages nfev/status/cost/metric/centers/rot/per-image 差 0；提交 CSV sha 完全相同 | ✅ |
| Fresh holdout 全阶段 FD | 8 个 run-分量全过，max 5.05e-9 | ✅ |

存档的关键数值（已复核；det/legacy 3 seeds 未重跑 BA）：C1 det 57.5342/40.3846/100（A=21，absMed 25.166 mm、absRMS 36.090 mm、relRMS 0.8717%）；C1 seeds 101/202/303 分别为 57.5342/40.3846（A=21）、51.4286/34.6154（A=18）、55.5556/38.4615（A=20），3-seed 均值 54.8395/37.8205/0.7885%；SBW det 57.5342/40.3846/100（A=21，absMed 24.953 mm、absRMS 35.674 mm、relRMS 0.8610%），SBW seeds 101/202/303 分别为 61.3333/44.2308（A=23）、53.5211/36.5385（A=19）、55.5556/38.4615（A=20），3-seed 均值 56.8033/39.7436/0.7701%。所有 detailed 校验字段见 `EXP-049_results.json.archive_verification` 与 `holdout_c1_vs_exp043`。

---

## 3. SBW 固定公式、α 分布、权重与覆盖（holdout fresh）

### 3.1 公式（唯一固定变体，无网格）
`W_i = Σ_{j∈obs(i)} w_ij`（`w_ij` 为 fresh S3 后 EXP-040 V2 冻结基础权重）；`n_ref = median_i W_i`；`α_i = clip(sqrt(n_ref/W_i), 0.5, 2.0)`；`w'_ij = α_i w_ij`；不增删任何 track/obs，不改 S1–S3/模型/loss/bounds/优化器/容差；缩放后不再施加 guard。

### 3.2 各 holdout run/分量 α 与权重

| Run / 分量 | n_ref | α min | α max | α mean | α>1 / <1 / =1 | clip lo/hi | W_base → W_scaled（Δ） | scaled w [min,max] | 变化>1e-4 obs | 基础 min frac | 缩放 min frac | 相机 scaled frac<0.8 | 降权相机（α<1） |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| **SBW_seed404 comp0** | 863.85 | 0.8228 | 1.9338 | 1.1408 | 5/5/0 | 0/0 | 8289.8 → 8210.5 (−79.3) | [0.0207,1.9338] | 8311/8311 (100%) | 0.99077 | 0.81896 | 0 | an001–an005 |
| **SBW_seed404 comp1** | 788.90 | 0.8232 | 1.4061 | 1.0217 | 4/4/1 | 0/0 | 7413.8 → 7158.5 (−255.3) | [0.0212,1.4061] | 6651/7444 (89.35%) | 0.99299 | 0.81977 | 0 | et001,005,006,007 |
| **SBW_seed505 comp0** | 853.37 | 0.8322 | 1.8187 | 1.1244 | 5/5/0 | 0/0 | 8237.1 → 8157.1 (−80.0) | [0.0170,1.8187] | 8266/8266 (100%) | 0.99260 | 0.82758 | 0 | an001–an005 |
| **SBW_seed505 comp1** | 767.02 | 0.8124 | 1.3762 | 1.0086 | 4/4/1 | 0/0 | 7393.8 → 7048.7 (−345.1) | [0.0203,1.3762] | 6652/7422 (89.63%) | 0.99314 | 0.80906 | 0 | et001,005,006,007 |

- holdout 上 α 均未触发 clip（lo/hi=0）；低观测相机（comp0 an008/009/010、comp1 et000/003/004）α>1，高观测相机（comp0 an001–005、comp1 et001/005/006/007）α<1；`et002` 恒 α=1.0。
- 总有效权重在 holdout 上略降（−79.3/−255.3/−80.0/−345.1），与 EXP-048 det/legacy 升降方向不同但均保持有限正；scaled w ∈[0.0170,1.9338] 全在 [0.01,2.0]。
- **降权事实披露**：被 α<1 降权的相机 scaled 每图平均权重仍全部 >0.80（min 0.8091）；无相机 scaled frac <0.8。
- **轨道活跃度（如实披露）**：基础 V2 每 track `w≥0.5` 活跃数 min=2（全部 2000 tracks）；缩放后每 track 正权重观测 min=3；但 `w'≥0.5` 活跃数 min 可为 0/1：seed404 comp0 1 条 track <2（min 0）、comp1 1 条（min 1）；seed505 comp0 3 条（min 0）、comp1 1 条（min 1）。预注册覆盖判据只要求基础 V2 active≥2 与缩放后正权重≥2，均满足；该降权副作用与 EXP-048 记录一致，未隐去。
- 基础 V2 guard 绑定 0 次；基础每图保留权重 frac min 0.99077–0.99314；每图 obs 数/对覆盖与基线完全相同（见 §4）。

---

## 4. 收敛、重投影、参数与覆盖（holdout 逐 run/分量）

### 4.1 4 阶段（S1–S4）nfev / status / 目标 / 重投影 / 参数

| Run / 分量 | 4 阶段 nfev（S1/S2/S3/S4） | 全阶段 status | S4 状态（非 cap） | S4 cost | 加权 obs RMS 后 (px) | 未加权 obs RMS 后 (px) | 加权 track RMS 后 (px) | k 范围 | f/f0 范围 | minDepth | FD max |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| C1_seed404 comp0 | 3/5/134/96 | 全 2 | status=2，96<4800 | 4226.569839 | 1.0772 | 1.8443 | 1.0545 | [−0.00056,+0.01649] | [0.99866,1.00358] | 0.6635 | 5.04e-9 |
| C1_seed404 comp1 | 4/6/545/2011 | 全 2 | status=2，2011<4800 | 4049.000526 | 1.1590 | 1.9564 | 1.0615 | [−0.13314,−0.10859] | [0.95094,0.96743] | 0.9981 | 4.43e-9 |
| **SBW_seed404 comp0** | **3/5/134/99** | **全 2** | **status=2，99<4800** | **4150.134133** | **1.0677** | **1.8460** | **1.0486** | [−0.00066,+0.01655] | [0.99904,1.00397] | 0.6634 | 5.04e-9 |
| **SBW_seed404 comp1** | **4/6/545/1377** | **全 2** | **status=2，1377<4800** | **3918.827310** | **1.1370** | **1.9569** | **1.0401** | [−0.13309,−0.10856] | [0.95180,0.96823] | 0.9980 | 4.41e-9 |
| C1_seed505 comp0 | 3/5/126/194 | 全 2 | status=2，194<4800 | 4576.349866 | 1.1379 | 1.9558 | 1.1052 | [−0.00201,+0.00760] | [0.99973,1.00206] | 0.6629 | 4.57e-9 |
| C1_seed505 comp1 | 4/6/528/1847 | 全 2 | status=2，1847<4800 | 3778.828406 | 1.1107 | 2.1271 | 1.0336 | [−0.13944,−0.10172] | [0.95288,0.96866] | 0.9914 | 4.57e-9 |
| **SBW_seed505 comp0** | **3/5/126/189** | **全 2** | **status=2，189<4800** | **4492.964577** | **1.1309** | **1.9568** | **1.1004** | [−0.00172,+0.00770] | [1.00022,1.00303] | 0.6626 | 5.05e-9 |
| **SBW_seed505 comp1** | **4/6/528/2336** | **全 2** | **status=2，2336<4800** | **3613.975281** | **1.0821** | **2.1210** | **1.0061** | [−0.13987,−0.10177] | [0.95340,0.96913] | 0.9912 | 4.57e-9 |

- 所有 8 个 run-分量：全阶段 `success=True,status=2,nfev<max_nfev`，`any_stage_cap_hit=False`、`ok_ba_converged=True`、`strict_converged_all_stages=True`；深度全正、gauge 误差 0、k/f 远离 bounds、FD max ≤5.05e-9；clusterness=100%。C1 与 SBW 的 S4 目标权重不同，cost 绝对值不直接比较。

### 4.2 覆盖/guard/活跃度（全部通过）

| Run / 分量 | tracks/obs 保留 | 每图 obs min/med/max | min obs/相机 | pair 覆盖（基线→后，lt5） | 0-obs 相机 | 基础 guard 绑定 | 基础 min frac | 缩放 min frac | 基础 track active≥0.5 min | 缩放 track active≥0.5 min（<2 track 数） | 缩放正权重/track min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1_seed404 comp0 | 2000/8311 全保留 | 231/868/1282 | 231 | 44/45→44/45（4→4） | 0 | 0 | 0.99077 | — | 2 | — | — |
| C1_seed404 comp1 | 2000/7444 全保留 | 399/793/1169 | 399 | 36/36→36/36（0→0） | 0 | 0 | 0.99299 | — | 2 | — | — |
| **SBW_seed404 comp0** | 2000/8311 全保留 | 231/868/1282 | 231 | 44/45→44/45（4→4） | 0 | 0 | 0.99077 | 0.81896 | 2 | 0（1 条） | 3 |
| **SBW_seed404 comp1** | 2000/7444 全保留 | 399/793/1169 | 399 | 36/36→36/36（0→0） | 0 | 0 | 0.99299 | 0.81977 | 2 | 1（1 条） | 3 |
| C1_seed505 comp0 | 2000/8266 全保留 | 258/858/1239 | 258 | 41/45→41/45（1→1） | 0 | 0 | 0.99260 | — | 2 | — | — |
| C1_seed505 comp1 | 2000/7422 全保留 | 405/770/1167 | 405 | 36/36→36/36（0→0） | 0 | 0 | 0.99314 | — | 2 | — | — |
| **SBW_seed505 comp0** | 2000/8266 全保留 | 258/858/1239 | 258 | 41/45→41/45（1→1） | 0 | 0 | 0.99260 | 0.82758 | 2 | 0（3 条） | 3 |
| **SBW_seed505 comp1** | 2000/7422 全保留 | 405/770/1167 | 405 | 36/36→36/36（0→0） | 0 | 0 | 0.99314 | 0.80906 | 2 | 1（1 条） | 3 |

- 注：pair 覆盖与基线选择完全相同（seed404 comp0 44/45 的 4 个 <5 对、seed505 comp0 41/45 的 1 个 <5 对均为该随机子集基线自带，SBW 未降）；C1 与 SBW 每相机 obs 数完全相同；全部 tracks/obs 保留，min_obs_image 均 ≥231（≥50 门槛），无零观测相机。

---

## 5. Holdout 404/505 配对评估结果（GT 仅评估）

| Seed | 配置 | score % | mAA % | cluster % | A/52 | absMed mm | absRMS mm | relMed % | relRMS % | rotMed ° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 404 | C1 | 47.0588 | 30.7692 | 100 | 16 | 25.278 | 37.161 | 0.5735 | 0.8913 | 0.4117 |
| 404 | **SBW** | **49.2754** | **32.6923** | 100 | **17** | **24.518** | **36.030** | **0.5563** | **0.8649** | 0.4147 |
| 404 | Δ SBW−C1 | **+2.2165** | **+1.9231** | 0 | **+1** | −0.759 | −1.132 | −0.0172 | **−0.0264** | +0.0030 |
| 505 | C1 | 53.5211 | 36.5385 | 100 | 19 | 24.826 | 33.497 | 0.6093 | 0.8111 | 0.4221 |
| 505 | **SBW** | **55.5556** | **38.4615** | 100 | **20** | 24.848 | **32.774** | 0.6112 | **0.7935** | 0.4283 |
| 505 | Δ SBW−C1 | **+2.0344** | **+1.9231** | 0 | **+1** | +0.022 | −0.722 | +0.0019 | **−0.0176** | +0.0062 |
| 404/505 均值 | C1 | 50.2900 | 33.6538 | 100 | 17.5 | 25.052 | 35.329 | 0.5914 | 0.8512 | 0.4169 |
| 404/505 均值 | **SBW** | **52.4155** | **35.5769** | 100 | **18.5** | **24.683** | **34.402** | **0.5837** | **0.8292** | 0.4215 |
| 404/505 均值 | Δ | **+2.1255** | **+1.9231** | 0 | **+1.0** | −0.369 | −0.927 | −0.0076 | **−0.0220** | +0.0046 |

- 逐 seed 中心：404 全部四项中心改善（absMed −0.759mm、absRMS −1.132mm、relMed −0.0172pp、relRMS −0.0264pp，relRMS ratio 0.9704）；505 relRMS −0.0176pp（ratio 0.9783）、absRMS −0.722mm、relRMS/absRMS 改善，absMed 略差 +0.022mm、relMed 略差 +0.0019pp、rotMed +0.0062°。旋转中位在两个 holdout 均略差 (+0.0030°/+0.0062°)。
- 提交 CSV sha256：C1_seed404 = `169d6fbffcc0ce6796287fb88b7df27b7eb247cdccb2ea26132b1e9c550326f8`（与 EXP-043 相同）；C1_seed505 = `574f52bb15907edd6e77943b7274ceb8f6e4c6838845970af570c96882d788ee`（与 EXP-043 相同）；SBW_seed404 = `080f13fce5d0335129a70d1b8da83223391254f8c3a97dbd5155d97432174941`；SBW_seed505 = `b2e6fc67bb562dd617ad38bdba2d1c80193d90cefffc1fd9518c9135104a105f`。
- Horn 逐场景 hits 变化（仅 0.04 m `another_ET` 阈值）：seed404 ET hits 不变（A 8→8），another_ET hits 7→8（A 8→9）；seed505 ET 不变（9→9），another_ET hits 7→8（A 10→11）。hits 差均为 +1，净 ΔA=+1。按 EXP-047：1 hit = 1/52 = 1.9231 pp，属于 Horn 三元组/阈值边界离散；连续 relRMS/absRMS 在两 seed 同向改善（relRMS 相对改善 2.96%/2.17%）与之一致，但不把单 hit 当强证据。

---

## 6. 5-seed（101/202/303/404/505）配对汇总

### 6.1 逐 seed 明细

| Seed | 来源 | 配置 | score % | mAA % | A/52 | absMed mm | absRMS mm | relMed % | relRMS % | rotMed ° |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 存档校验 | C1 | 57.5342 | 40.3846 | 21 | 21.560 | 30.523 | 0.4987 | 0.7496 | 0.3220 |
| 101 | 存档校验 | **SBW** | **61.3333** | **44.2308** | **23** | **20.745** | **29.915** | **0.4707** | **0.7337** | **0.3182** |
| 202 | 存档校验 | C1 | 51.4286 | 34.6154 | 18 | 27.370 | 32.806 | 0.6230 | 0.7917 | 0.3437 |
| 202 | 存档校验 | **SBW** | **53.5211** | **36.5385** | **19** | **26.025** | **31.699** | **0.6183** | **0.7660** | 0.3511 |
| 303 | 存档校验 | C1 | 55.5556 | 38.4615 | 20 | 21.322 | 33.479 | 0.5162 | 0.8243 | 0.2837 |
| 303 | 存档校验 | **SBW** | 55.5556 | 38.4615 | 20 | 22.978 | **32.956** | 0.5213 | **0.8107** | **0.2645** |
| 404 | fresh paired | C1 | 47.0588 | 30.7692 | 16 | 25.278 | 37.161 | 0.5735 | 0.8913 | 0.4117 |
| 404 | fresh paired | **SBW** | **49.2754** | **32.6923** | **17** | **24.518** | **36.030** | **0.5563** | **0.8649** | 0.4147 |
| 505 | fresh paired | C1 | 53.5211 | 36.5385 | 19 | 24.826 | 33.497 | 0.6093 | 0.8111 | 0.4221 |
| 505 | fresh paired | **SBW** | **55.5556** | **38.4615** | **20** | 24.848 | **32.774** | 0.6112 | **0.7935** | 0.4283 |

逐 seed Δ（SBW−C1）：

| Seed | Δscore pp | ΔmAA pp | ΔA hits | ΔabsMed mm | ΔabsRMS mm | ΔrelMed pp | ΔrelRMS pp | ΔrotMed ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | **+3.7991** | **+3.8462** | **+2** | −0.814 | −0.608 | −0.0280 | −0.0159 | −0.0038 |
| 202 | **+2.0926** | **+1.9231** | **+1** | −1.344 | −1.106 | −0.0047 | −0.0257 | +0.0075 |
| 303 | 0.0000 | 0.0000 | 0 | +1.656 | −0.523 | +0.0051 | −0.0136 | −0.0191 |
| 404 | **+2.2165** | **+1.9231** | **+1** | −0.759 | −1.132 | −0.0172 | −0.0264 | +0.0030 |
| 505 | **+2.0344** | **+1.9231** | **+1** | +0.022 | −0.722 | +0.0019 | −0.0176 | +0.0062 |

- 连续中心：relRMS 5/5 seed 改善；absRMS 5/5 改善；absMed 3/5 改善（303 +1.656mm、505 +0.022mm 略差）；relMed 3/5 改善；rotMed 2/5 改善（202/404/505 略差）。所有 5 seed 的 relRMS 改善范围 −0.0136 ~ −0.0264 pp。

### 6.2 5-seed 均值±std（ddof=0）/中位/范围

| 指标 | SBW 5-seed | C1 5-seed | Δ（SBW−C1） |
|---|---:|---:|---:|
| score % | **55.0482 ± 3.8904**（中位 55.5556，49.2754–61.3333） | 53.0197 ± 3.6091（中位 53.5211，47.0588–57.5342） | **+2.0285 pp（严格 >）** |
| mAA % | **38.0769 ± 3.7290**（中位 38.4615，32.6923–44.2308） | 36.1538 ± 3.3086（中位 36.5385，30.7692–40.3846） | **+1.9231 pp（严格 >）** |
| A/52 命中 | **19.800 ± 1.939**（17–23） | 18.800 ± 1.720（16–21） | **+1.000** |
| clusterness % | 100.0000 ± 0.0000 | 100.0000 ± 0.0000 | 0 |
| absMed mm | **23.823 ± 1.820**（20.745–26.025） | 24.071 ± 2.314（21.322–27.370） | −0.248 mm |
| absRMS mm | **32.675 ± 1.996**（29.915–36.030） | 33.493 ± 2.133（30.523–37.161） | −0.818 mm |
| relMed % | **0.5555 ± 0.0555**（0.4707–0.6183） | 0.5641 ± 0.0493（0.4987–0.6230） | −0.0086 pp |
| relRMS % | **0.7938 ± 0.0441**（0.7337–0.8649） | 0.8136 ± 0.0463（0.7496–0.8913） | **−0.0198 pp（严格 <）** |
| rotMed ° | **0.3554 ± 0.0608**（0.2645–0.4283） | 0.3566 ± 0.0529（0.2837–0.4221） | −0.0012° |

- 分组均值参考：legacy 3 seeds（101/202/303）SBW 56.8033/39.7436/0.7701% vs C1 54.8395/37.8205/0.7885%（与 EXP-048 完全一致）；holdout 2 seeds（404/505）SBW 52.4155/35.5769/0.8292% vs C1 50.2900/33.6538/0.8512%。5-seed 均值低于 legacy 3-seed 是加入分数较低且仍改善的 404/505 导致，非退化；同 seed 配对全部 5 个 seed relRMS 改善。
- Horn 命中变化（eval-only）：seed101/202/303/404/505 的 ΔA 分别 +2/+1/0/+1/+1；阈值变化见 `results.json.horn_hit_detail`（seed101 ET 0.04 +1、another_ET 0.002/0.005 −1、0.04 +1；seed202 another_ET 0.002 +2、0.04 +1；seed303 0.01 −1、0.04 +1 净 0；404/505 均 another_ET 0.04 +1）。不把单 hit 当几何改善，连续中心与多 seed 一致性作为主要依据。

---

## 7. 逐相机、低支持目标组与 5-seed spread（GT-free 对齐；GT 仅评估）

### 7.1 低支持目标组定义（动态 obs≤Q1，5 个 seed + det 完全一致）

- **identical_across_5seeds=True**：所有 5 个 seed 及 det 的每分量动态目标集合完全相同 → primary 5-seed union = det 固定组 = **6 相机**：
  - comp0：`another_et_008`、`another_et_009`、`another_et_010`（Q1：det 591.0；101 606.0；202 582.2；303 599.5；404 570.0；505 590.5）
  - comp1：`et_000`、`et_003`、`et_004`（Q1：det 832.0；101 636.0；202 637.0；303 631.0；404 623.0；505 618.0）
- 非目标 13 相机；全体 19 相机。

### 7.2 5-seed spread（公共参考=EXP-041 C1 det；scale_ref=C1 det 场景 RMS 半径）与 5-run 平均 GT 误差

| 分组 | 相机数 | spread_rel SBW/C1 (%) | ratio | spread_mm SBW/C1 (mm) | ratio | rot spread SBW/C1 (°) | ratio | 5-run GT abs SBW/C1 (mm) | ratio | GT rel ratio | spread_rel 改善 / GTabs 改善 | 最小 3 ratio | any≤0.90 |
|---|---:|---|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| **primary target（6 相机）** | 6 | 0.2864 / 0.2936 | **0.975** | 2.295 / 2.352 | **0.976** | 0.2436 / 0.2373 | 1.026 | 28.53 / 30.36 | **0.940** | 0.938 | 5/6, 5/6 | 0.940 | False |
| det target（同 6 相机） | 6 | 0.2864 / 0.2936 | 0.975 | 2.295 / 2.352 | 0.976 | 0.2436 / 0.2373 | 1.026 | 28.53 / 30.36 | 0.940 | 0.938 | 5/6, 5/6 | 0.940 | False |
| 非目标 | 13 | 0.1395 / 0.1375 | 1.015 | 1.119 / 1.102 | 1.016 | 0.2053 / 0.2063 | 0.995 | 28.56 / 28.72 | 0.994 | 0.994 | 5/13, 9/13 | 0.994 | False |
| 全部 19 相机 | 19 | 0.1859 / 0.1868 | 0.995 | 1.490 / 1.497 | 0.996 | 0.2174 / 0.2161 | 1.006 | 28.55 / 29.24 | 0.976 | 0.976 | 10/19, 14/19 | 0.976 | False |

- 与 EXP-048 4-run 对比：目标组 GT abs ratio 0.9437 → 本 5-run **0.940**（28.53 vs 30.36 mm，−6.0%）；目标组 spread_rel ratio 1.007 → **0.975**（加入 404/505 后略改善）；仍未 ≤0.90（EXP-049 预注册 strong 判据不含此门槛，已如实报告）。全体 19 相机 GT abs ratio 0.980 → **0.976**；spread_rel ratio 1.013 → **0.995**；旋转 spread 目标组略差（1.026）、全体略差（1.006）。

### 7.3 目标组 6 相机 5-seed 明细

| 相机 | 分量 | obs（101/202/303/404/505） | SBW/C1 spread_rel ratio | SBW/C1 spread_mm ratio | 5-run GTabs C1→SBW (mm) | GTabs ratio |
|---|---|---:|---:|---:|---:|---:|
| another_et_008 | 0 | 558/533/555/523/546 | 0.989 | 0.989 | 10.814 → 10.864 | 1.005 |
| another_et_009 | 0 | 310/314/310/305/305 | 0.921 | 0.921 | 40.097 → 36.417 | **0.908** |
| another_et_010 | 0 | 262/244/247/231/258 | 1.047 | 1.047 | 24.420 → 21.249 | **0.870** |
| et_000 | 1 | 636/637/631/623/618 | 0.974 | 0.974 | 21.736 → 21.677 | 0.997 |
| et_003 | 1 | 409/419/405/399/405 | 0.966 | 0.966 | 39.287 → 36.486 | **0.929** |
| et_004 | 1 | 571/557/566/554/556 | 0.968 | 0.968 | 45.828 → 44.474 | **0.970** |

- 5-run GTabs 最差相机：`another_et_006` 57.36 vs C1 58.84 mm（ratio 0.975）、`another_et_001` 51.96 vs 52.12（0.997）、`another_et_003` 47.82 vs 47.23（1.013，略差）、`et_008` 47.29 vs 48.03（0.985）、`et_004` 44.47 vs 45.83（0.970）；最差相机不是 target 组（target 中最差为 et_004 44.47mm）。全体 19 相机 14/19 GTabs 改善、10/19 spread_rel 改善。

---

## 8. 预注册判据核对与结论

| 判据 | 预注册要求 | 本次结果 | 判定 |
|---|---|---|---|
| `sanity_repro_ok` | 静态 sanity + RA/TA/pools + 选择复现 + 存档 CSV/metric/中心/旋转/FD 自洽 + fresh holdout C1 复现 EXP-043 + fresh FD | 全部 True；FD max 5.05e-9；holdout C1 差 0；存档 8/8 通过 | ✅ |
| `holdout_gate_all_ok` | 404/505 C1/SBW 两分量全阶段 success/status=2 非 cap、深度/gauge/k-f/FD、clusterness 100%、覆盖/α/权重全过 | 8/8 run-分量全过；S4 nfev 96/2011/99/1377（404 C1/SBW）与 194/1847/189/2336（505 C1/SBW）均 <4800；α∈[0.5,2]，scaled w∈[0.01,2]，guard 0，pair 不降 | ✅ |
| `holdout_center_ok` | 两个 holdout seed relRMS 均优于同 seed C1，或平均显著改善且无 seed 变差 | 两 seed 均改善（−0.0264/−0.0176 pp）；平均 ratio 0.9742；both_better=True，avg_imp_no_worse=True | ✅ |
| `holdout_no_collapse_2hits` | 两 holdout ΔA≥−1 | ΔA +1/+1；any_collapse=False | ✅ |
| 5-seed mean score 严格 > C1 | mean5 SBW score > mean5 C1 +1e-9 | 55.0482 > 53.0197（+2.0285 pp） | ✅ |
| 5-seed mean mAA 严格 > C1 | mean5 SBW mAA > mean5 C1 +1e-9 | 38.0769 > 36.1538（+1.9231 pp） | ✅ |
| 5-seed mean relRMS 严格 < C1 | mean5 SBW relRMS < mean5 C1 −1e-12 | 0.7938% < 0.8136%（−0.0198 pp） | ✅ |
| 5-seed `no_seed_collapse_2hits` | 所有 5 seed ΔA≥−1 | ΔA {101:+2, 202:+1, 303:0, 404:+1, 505:+1} | ✅ |
| **`strong_positive`** | 以上全部满足 | **True** | ✅ |
| `negative` | sanity/gate 失败、holdout ≥2-hit collapse、holdout 中心明显变差或 5-seed 均值明显变差 | 全部 negative flags False | ❌ 不成立 |
| `partial_positive` | gates + mean relRMS 改善 + mean metric 不劣 + 非强正非负 | 因 strong_positive=True 且 negative=False，partial=False | — |
| **总判定** | strong→positive；negative；否则 partial；否则 negative | **`overall_verdict=strong_positive`** | — |

- 未调整 α 公式/clip/阈值/预算/判据，未删 seed，未按 metric 选相机或早停；预注册文件运行前后 sha256 一致（`ae77f145…`）。
- **最佳配置**：固定 SBW（与 EXP-048 完全同一公式；确定性结果已在 EXP-048 存档并由本实验核验：57.5342%/40.3846%/100、relRMS 0.8610%、absMed 24.953mm、absRMS 35.674mm）。按预注册规则，SBW 达到 strong_positive，成为当前 ETs 推荐确定性主候选；EXP-041 C1_v2_budget4800 保留为可复现基线/对照。描述性最高单 run 仍为 `SBW_seed101`（61.3333/44.2308/100，A=23，relRMS 0.7337%），但它是随机 seed 成员，不作为确定性方案。

---

## 9. 讨论、机理与局限

1. **独立 holdout 复现成功**：404/505 是事先固定的两个独立随机子集（不参与 EXP-048 的 3-seed 均值/调参）；SBW 在两个 seed 上均 +1 hit、ΔmAA +1.9231pp、relRMS 相对改善 2.96%/2.17%、absRMS 改善 1.13/0.72mm，且全部阶段严格收敛/覆盖全过。说明 EXP-048 观察到的连续中心改善与基线优势不是 legacy 3 seeds 偶然产物。
2. **5-seed 均值提升的来源**：score +2.0285pp 中，离散 Horn 命中贡献（ΔA 平均 +1.0 hit = +1.9231pp）与连续中心改善（relRMS −2.4% 相对、absRMS −2.44% 相对、absMed −1.03% 相对）同向；5 个 seed 中 4 个 seed 提升 score/mAA（303 持平），无任何 seed 退化 ≥2 hit。按 EXP-047 口径，仍应把 relRMS/absRMS 连续改善与多 seed 胜率作为更稳健证据，而不夸大单 hit。
3. **SBW 的相机级均衡作用**：holdout 404/505 上 comp0 低观测相机 an008/009/010 获得 α=1.25–1.93，高观测 an001–005 被降至 α≈0.82–0.97；comp1 et003/et004/et000 获得 α≈1.12–1.41，et001/005/006/007 被降至 α≈0.81–0.95。总有效权重在 holdout 上略降（与 legacy seeds 一致；det 因未 clip 上限而略升），但 scaled 权重均正且每图平均保留权重仍 >0.80。降权确实把高观测相机的 S4 影响适度压低，使整体加权目标更均衡。
4. **低支持组**：5-run 平均 GT abs 从 30.36→28.53mm（ratio 0.940，5/6 相机改善；an010 0.870、an009 0.908、et003 0.929、et004 0.970、et000 0.997；an008 1.005 基本持平略差），5-seed spread_rel 也略降（ratio 0.975）。改善方向与 EXP-048 一致且略更强（EXP-048 4-run 0.9437、spread 1.007），但仍未达到 EXP-048 的 ≤0.90 旧门槛（本实验预注册未将其作为 EXP-049 strong 条件，只作报告）。旋转 spread 目标组略差（1.026），说明权重均衡对平移/中心更有效，对旋转 spread 帮助有限。
5. **局限**：仅 ETs 单数据集（19 有效相机、2 分量）；固定单 SBW 变体，无 α/阈值/预算网格；仅 2 个新 holdout seed + 3 个存档 legacy seed；legacy 3 seeds 与确定性未重跑 BA（通过 CSV sha/官方 metric/中心/旋转/FD 自洽校验及 EXP-041/043/044/048 多次复现记录保证）；确定性 SBW 本身来自 EXP-048 存档（本次已核验其 CSV/结果，未在 EXP-049 内重新优化）；Horn metric 离散（1 hit=1.9231pp）；5-seed spread 用固定 C1 det 作公共参考、样本数仍小（5 解）；α<1 降权导致少量 track `w'≥0.5` 活跃数降为 0/1，未来若要求缩放后仍严格每 track≥2 obs `w'≥0.5` 需另行预注册后置处理，本次未做。
6. **异常**：最终干净运行前两次脚本字段访问错误（见 §0.5）未写入结果；最终结果来自修复字段访问后的单次干净运行，预注册未变。

---

## 10. 与历史实验 / COLMAP 对比

| 方法 / 实验 | 配置 | score % | mAA % | cluster % | relRMS % | 备注 |
|---|---|---:|---:|---:|---:|---|
| EXP-037 主方案 | top2000 sqc 单解 | 51.4286 | 34.6154 | 100 | 0.9416 | 历史基线 |
| EXP-041 C1 确定性 | V2 软权 + S4 cap4800 | 57.5342 | 40.3846 | 100 | 0.8717 | 旧确定性主方案 |
| EXP-041 C1 3 seeds | 101/202/303 | 54.8395±2.5435 | 37.8205±2.3985 | 100 | 0.7885±0.0306 | 3/3 严格收敛 |
| EXP-041 C1 seeds 404/505 | 扩展存档 | 47.0588 / 53.5211 | 30.7692 / 36.5385 | 100 | 0.8913 / 0.8111 | 本次 fresh 逐位复现 |
| EXP-043 S4 M2 共识（主） | det+101/202/303 共识 | 55.5556 | 38.4615 | 100 | 0.7844 | 无 GT 4 解共识 |
| EXP-043 S6 M2 共识 | 6 解共识（含 404/505） | 53.5211 | 36.5385 | 100 | 0.8091 | 6 解（median）/mean 55.5556/38.4615/0.7966 |
| EXP-044 IRLS-3 3 seeds | 101/202/303 | 52.0283±3.8933 | 35.2564±3.6262 | 100 | 0.7862±0.0309 | 多轮 IRLS 未稳 |
| EXP-048 SBW 确定性 | 固定 α 公式 | 57.5342 | 40.3846 | 100 | 0.8610 | metric 持平/relRMS 更好 |
| EXP-048 SBW 3 seeds | 101/202/303 | 56.8033±3.3091 | 39.7436±3.2686 | 100 | 0.7701±0.0316 | 3/3 严格收敛 |
| **EXP-049 SBW 确定性（核验）** | 同 EXP-048 公式 | **57.5342** | **40.3846** | 100 | **0.8610** | 存档复核；推荐主候选 |
| **EXP-049 SBW holdout 404/505** | fresh paired | **49.2754 / 55.5556** | **32.6923 / 38.4615** | 100 | **0.8649 / 0.7935** | 均 +1 hit、严格收敛 |
| **EXP-049 SBW 5 seeds** | **101/202/303/404/505** | **55.0482±3.8904** | **38.0769±3.7290** | 100 | **0.7938±0.0441** | **本次强正；无 seed collapse** |
| EXP-049 C1 5 seeds（配对基线） | 同 5 seeds | 53.0197±3.6091 | 36.1538±3.3086 | 100 | 0.8136±0.0463 | 配对对照 |
| COLMAP pinhole（历史参考） | — | 42.42 | 26.92 | 100 | — | 未重跑 |
| COLMAP simple-radial（历史参考） | — | 61.94 | 44.87 | 100 | — | 仍领先 |

- 相对 EXP-041 C1：确定性 SBW metric 持平、relRMS −0.0107pp、absRMS −0.416mm、absMed −0.213mm；3-seed legacy 均值与 EXP-048 完全一致；5-seed 均值 score +2.0285pp / mAA +1.9231pp / relRMS −0.0198pp（同种子配对）。
- 相对 EXP-048 4-run 目标组：5-run GTabs ratio 0.944→0.940，spread_rel ratio 1.007→0.975；方向一致且略强，仍 <10% 改善门槛（0.940>0.90）。
- 相对 COLMAP simple-radial（61.94/44.87）：SBW 5-seed 均值差 **6.89pp score / 6.79pp mAA**（C1 5-seed 差 8.92/7.72pp）；确定性 SBW 差 4.41/4.49pp。COLMAP simple-radial 仍领先，主要差距来自 Horn 离散命中与中心/旋转绝对精度上限。
- 相对 EXP-043 S4 共识 55.5556/38.4615/0.7844：SBW 5-seed 均值略低（−0.51pp score / −0.38pp mAA / relRMS 高 0.0094pp），但两者参考集合不同（EXP-043 S4 为 det+legacy 3 seeds 的 4 解共识；EXP-049 为 5 个 seed 的配对均值），且 SBW 保留 S1–S3 不变、无共识融合、无需对齐估计，可直接作为确定性/单 run 方案；EXP-043 S6 共识（53.52/36.54/0.8091）低于 SBW 5-seed 均值。

---

## 11. 资源、清理、完整性与产出

- **耗时**：总 wall **187.50 s（3.13 min）**（UTC 07:46:20Z→07:49:28Z）。分项：static sanity 0.18s；setup/RA/TA/pools 1.94s；selection repro 0.14s；archive verify 0.96s；seed404 shared prep 14.67s（selection 0.02 + pinhole 1.54 + S1–S3 13.10）、C1 S4 40.71s、SBW S4 29.03s、seed404 flow wall 84.78s；seed505 shared prep 14.20s（0.02 + 1.82 + 12.35）、C1 S4 37.70s、SBW S4 46.75s、seed505 flow wall 98.99s；cleanup <0.001s。
- **资源**：进程 CPU 均值 99.77% / 峰值 129.0%；系统 CPU 均值 11.16% / 峰值 49.6%；RSS 均值 157.92 MB / 峰值 174.20 MB（Peak WSet 176.11 MB）；CPU user 162.28 s + sys 24.95 s；纯 CPU 4 线程，无 GPU。
- **清理**：`work/experiments/EXP-049_tmp` 已删除（`tmp_dir_removed=True`；清理 `inner_tmp/gt_ETs.csv`、`th_ETs.csv` 共 2 文件 5,559 B）；无 `__pycache__` 残留。
- **完整性**：受保护目标（`work/featureout`、`data`、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION,EXPERIMENT_LOG}.md`）+ 只读 EXP-033–048 全部产物 + EXP-049_preregistration.json + 脚本共 **350 个文件**（额外只读 199 项），运行前后 size/mtime_ns/sha256 全部一致（`all_unchanged=True`，added/removed/changed 均为空）；脚本运行结束时 `EXPERIMENT_LOG.md` 未改（由本会话随后仅追加 EXP-049 一行）。核心代码、源数据/特征、受保护文件未改；未提交 Kaggle。
- **参考脚本 sha256（前 16 位）**：EXP-048 `bd6ea1a8a610cc3d…`、EXP-047 `058a9d6211dd2205…`、EXP-046 `a251ffc85b191bdf…`、EXP-045 `c584d2b3539c0f29…`、EXP-044 `ac4a97097b313888…`、EXP-043 `569921eae6bde02c…`、EXP-041 `09e76ccea4362e1a…`、EXP-040 `633e79dae0c7c45f…`、EXP-039 `1ddc790c69cb1aa9…`、EXP-038 `ccb0d2523e0f826c…`、EXP-037 `49ac52dece083ce2…`。
- **产出文件**（`work/experiments/`）：
  - `EXP-049_sbw_extended_seeds.py`（100,615 B；sha256 `c1def6838024b0745c470c82ce02064c56857f167011d6e7f2f5ebfd93ae8a42`）
  - `EXP-049_preregistration.json`（22,646 B；sha256 `ae77f14540c0c7828586c867f3d9a6e8355e1d90b851374830498f1f2377dcf7`）
  - `EXP-049_results.json`（1,149,521 B；sha256 `61da6cc4b09f33c6d279a7d841b64d05ad3dd5d6c0aa0128bdb838844d78fe0a`）
  - `EXP-049_analysis.log`（18,556 B；sha256 `df7322f228892983739c482bfde83a340bc897fc7a6a83f77c7212a3a73e71bd`）
  - `EXP-049_runs_summary.csv`（5,846 B；4 行；sha256 `bac19a3f79f6ba246e44db097a20e46621ce4d8b96c3cdd1891f8d48804534ca`）
  - `EXP-049_submission_C1_seed404.csv`（3,794 B；sha256 `169d6fbffcc0ce6796287fb88b7df27b7eb247cdccb2ea26132b1e9c550326f8`，与 EXP-043 相同）
  - `EXP-049_submission_C1_seed505.csv`（3,794 B；sha256 `574f52bb15907edd6e77943b7274ceb8f6e4c6838845970af570c96882d788ee`，与 EXP-043 相同）
  - `EXP-049_submission_SBW_seed404.csv`（3,794 B；sha256 `080f13fce5d0335129a70d1b8da83223391254f8c3a97dbd5155d97432174941`）
  - `EXP-049_submission_SBW_seed505.csv`（3,794 B；sha256 `b2e6fc67bb562dd617ad38bdba2d1c80193d90cefffc1fd9518c9135104a105f`）
  - `EXP-049_report.md`（本报告）
  - `learning/experiments/EXPERIMENT_LOG.md`（追加 EXP-049 行，状态“已完成，结果待讲解”）
