# EXP-040 报告：覆盖感知鲁棒 outlier 剔除/软重加权 + 收敛预算与多 seed 复现验证（ETs）

- 状态：**已完成，结果待讲解**
- 预注册：`work/experiments/EXP-040_preregistration.json`（真实数据计算前落盘；sha256 `f7fb066ebbb05122b4dc9e3e1d5b673d1bb566d40c5b3a15ddb9401bc32c5773`）
- 最终干净运行（UTC）：2026-12-22T13:33:45Z → 2026-12-22T13:40:03Z；主脚本 wall **378.50 s（6.31 min，在 6–8 min 目标内）**
- 脚本：`work/experiments/EXP-040_robust_ba_replication.py`（sha256 `633e79dae0c7c45f10e0553d6496eb0f676f56c3aa663223c051d266f43edca9`，运行前后一致）
- 约束遵守：纯 CPU 4 线程（`OMP/MKL=4`、`cv2.setNumThreads(4)`）；只读复用 ETs featureout 与 EXP-033–039 实现/代码；无 GPU、无外部权重、无 Kaggle 提交；GT 仅用于评估；未改核心代码/源数据/受保护文件；临时文件已清理

---

## 0. 核心结论

1. **基线复现完全通过（逐位一致）**：确定性 EXP-037 top-2000 + `staged_fk_scaled_centered`（per-image f+k sqc，S1 60 / S2 150 / S3 800，soft_l1 f_scale=4px，pinhole jointR 热启动）复现 EXP-037：BA comp0/comp1 nfev **94/474**、status 2/2、cost **8563.931/10864.001**、中心 relRMS **0.9416%**、metric **51.4286%/34.6154%/100%**（A=18/52），提交 CSV sha256 与 EXP-037 主方案完全相同（`f2a96b7daa869975…`）。
2. **V1（覆盖感知硬剔除对照，S4 cap 800）精确复现 EXP-039 B1**：comp0 剔 46 obs/2 tracks、comp1 剔 106 obs/10 tracks；覆盖约束（每图保留 ≥80% 且 ≥50 obs）**0 次触发**（最大单图剔除比例 comp0 0.921%、comp1 2.116%；两分量零观测相机均为 0）；metric **55.5556%/38.4615%/100%**（A=20/52）、relRMS **0.8791%**，但 comp1 S4 仍 800/800 cap、status=0，`ba_converged=False`。
3. **V2（覆盖感知软重加权，不删观测/轨迹，S3 cap 1500 / S4 加权 cap 2400）**：所有 2000 tracks/观测保留，权重损失仅 0.265%/0.639%，每图保留有效权重 ≥99.44%/98.90%，零观测相机 0；确定性 metric **57.5342%/40.3846%/100%**（A=21/52）、中心 absMed/absRMS/relMed/relRMS 相对 EXP-037 分别改善 **4.91%/7.75%/12.18%/7.41%**（relRMS **0.8718%**），为本次最高确定性指标；**但 comp1 加权 S4 2400/2400 触上限（status=0，目标 cost 仍从 7211.8 降到 6259.8 未收敛）→ 按预注册未过 `ba_converged`，仅作探索性信号，不参与 seed 主验证。**
4. **V3（预注册预期主变体：覆盖感知硬剔除 + S3 cap 1500 / S4 cap 2400）**：**精确复现 EXP-039 事后 B1+cap2000**：comp0 S4 227/2400、comp1 S4 **1860/2400 status=2**，两分量全阶段成功、严格收敛；metric **55.5556%/38.4615%/100%**（A=20/52，+4.13/+3.85pp vs EXP-037），relRMS **0.8767%**（−6.89%）、absRMS −7.06%、relMed −4.67%、absMed +3.22%（略差），场景 guard 通过；**确定性预注册判据通过（deterministic_positive=True）**。
5. **多 seed 复现（V3，seeds 101/202/303，EXP-038 同随机规则）未达预注册判据**：
   - seed_101：comp0/comp1 S4 **403/1961** 均 status=2 严格收敛；metric **61.3333%/44.2308%**（+1.87/+1.92pp vs EXP-038 seed_101），relRMS 0.7561%（略优于 0.7603%）；absMed −0.19mm。
   - seed_202：comp1 S3 915/1500 status=2 收敛，但 S4 **2400/2400 cap status=0**；metric **49.2754%/32.6923%**（**−4.25/−3.85pp**），relRMS 0.8050%（优于 0.8120%）、absMed +3.00mm 变差。
   - seed_303：comp1 S3 445/1500 status=2，但 S4 **2400/2400 cap status=0**；metric 51.4286%/34.6154%（持平），relRMS **0.8441%**（差于 0.8184%，+0.0256pp）、absMed −3.10mm。
   - 3 seeds 均值±std：**score 54.0124±5.2508% / mAA 37.1795±5.0474% / clusterness 100%**，relRMS **0.8017±0.0360%**，absMed 0.02361±0.00235 m；相对 EXP-038 同 3 seeds 基线（54.8031/37.8205、relRMS 0.7969%）score −0.79pp、mAA −0.64pp、relRMS +0.0048pp（略差）；相对 EXP-038 4-seed 参考（52.8670/36.0577、relRMS 0.8287%）则 +1.15/+1.12pp、relRMS 更优。
   - 预注册 `multi_seed_positive=False`（2/3 seeds comp1 S4 cap 未收敛；均值未超同 seeds 基线；relRMS 均值未 ≤ 同 seeds 基线）。**overall verdict = negative**（如实判定，不调阈值/不补跑调参）。
6. **覆盖感知结论**：硬剔除的覆盖 guard 从未触发；最大单图删除 2.12%，零观测相机 0，图像对覆盖 comp0 45/45（seed_202 43/45）、comp1 36/36（seed 全 36/36）；**本次相对 EXP-039 B1 的增益/不稳定不是每相机覆盖崩坏造成**，而是硬删除后联合 BA 的优化代价/收敛预算与子集敏感性：S4 需 ~2000 次（约为基线 S3 的 4 倍），2400 在 2/3 seeds 仍不足；metric 对 seed 子集仍敏感（+1.87pp / −4.25pp / 0）。

---

## 1. 假设、预期与预注册设计

预注册在真实数据计算前写入 `EXP-040_preregistration.json` 并完整存入 `EXP-040_results.json.meta.pre_registration`。核心固定项：

| 假设 / 变体 | 预期与依据 |
|---|---|
| **H1 / V1 覆盖感知硬剔除（对照）** | 在 EXP-039 B1 的 >8px 观测剔除上显式加入覆盖约束：每图最多删至保留 ≥80% 观测且 ≥50 obs（按残差从大到小保留最大残差者为删除，其余恢复保留），每 track 至少保留 2 obs。GT-free 探查显示基线 S3 单图 >8px 比例 0–0.84%（comp0）/0–1.97%（comp1），故 guard 预期不触发，V1 应复现 B1；S4 cap 800 仍可能让 comp1 触上限，且 seed 指标不稳。 |
| **H2 / V2 覆盖感知软重加权** | 不硬删观测/轨迹，在 S3 残差处对 r>8px 观测赋平滑权重 `w=1/(1+((r−8)/4)^2)`、下限 0.02，r≤8px 权重 1；每图保留有效权重 ≥80%，每 track ≥2 个权重 ≥0.5 的观测；残差行乘 `sqrt(w)` 后做 S4 加权 joint sqc BA（soft_l1 f_scale=4，权重冻结在 S3）。预期保留全部约束/覆盖，缓解硬删除带来的子集敏感性；若收敛，观察 metric/中心是否至少保留部分增益。 |
| **H3 / V3 覆盖感知硬剔除 + 收敛预算（预期主变体）** | 同 V1 剔除规则，S3 cap 800→1500、S4 cap 800→2400。依据：EXP-039 事后诊断 B1 comp1 S4 需 1860/2000 才 status=2，且确定性 metric 与中心增益保持。预期确定性真正收敛并保持 +4.13pp/−6.9% relRMS；多 seed 检验该增益是否跨子集稳定。 |
| **固定 BA/数据** | 复用 ETs `featureout/ETs`（22 图、89,943 keypoints、68,914 raw matches）与 EXP-033 RA / EXP-034 TA / EXP-035 冲突感知轨迹/DLT/确定性 top-2000 池；SIMPLE_RADIAL per-image f+k 中心化线性径向基 sqc（`s'=f/f0+q·r0²`, `q=s·k`），`r0²` 按 EXP-037 `compute_r0_sq` 代码路径在各 run 自己的 pinhole jointR 态计算；解析稀疏雅可比每次 run 每阶段 FD 校验；`trf soft_l1 f_scale=4`、`x_scale='jac'`、tol 1e-7、同 EXP-037 边界/gauge。 |
| **GT 边界** | `data/train_labels.csv`、`data/train_thresholds.csv` 仅用于评估/metric/eval-only 诊断；不参与轨迹选择、outlier 阈值/权重/guard、BA 变量/残差/loss/bounds/初值/停止、场景标签或提交生成。提交场景标签为 GT-free `cluster0`/`cluster1`/`outliers`。 |
| **预注册判据** | ① `sanity`：静态 sanity + RA/TA/tracks 池复现 + 所有 run 所有阶段（含加权阶段）FD 通过；② `baseline_reproduction`：nfev/status/cost/k/f/中心/metric/提交 sha 逐位一致；③ `coverage_ok`：两分量零观测相机 0，硬剔除每图保留 ≥80% 且 ≥50 obs，软重加权每图有效权重 ≥80% 且全图保留；④ `ba_converged`：两分量最终阶段 success/status∈{1..4}/nfev<cap、有限、最终阶段自身目标 cost 降、最终数据集有效 fs4 cost 降、有效 obs RMS 与 track RMS 降（V2 用加权残差统计；V1/V3 用干净数据集）、深度全正、gauge/root/root-rot ok、\|k\|≤1、f/f0∈[0.5,1.5]；⑤ `deterministic_positive`：在 V1/V2/V3 中按预注册规则选出确定性 best（先取 ba_converged∧clusterness 100%∧coverage_ok，再按 score/mAA/relRMS/absMed 排序），best 需满足 sanity∧baseline∧ba_converged∧coverage_ok∧clusterness 100%∧(score>51.4286% 且 mAA>34.6154%)∧relRMS≤0.9416%∧每 GT 场景 rel-median ratio≤1.25；⑥ `multi_seed_positive`：确定性 best 在 seeds 101/202/303 上全部最终阶段收敛（success、status∈{1..4}、nfev<cap）、clusterness 100%、coverage_ok；3-seed 均值 score/mAA 严格高于 EXP-038 同 3 seeds 均值（54.8031%/37.8205%）且高于 EXP-038 4-seed 均值（52.8670%/36.0577%）；均值 relRMS ≤ 同 3 seeds 均值（0.7969%）且 ≤ 4-seed 均值（0.8287%）；至少 2/3 seeds score 不低于同 seed 基线且至少 2/3 seeds relRMS 不劣于同 seed 基线；⑦ `overall_positive = sanity∧baseline∧deterministic_positive∧multi_seed_positive`，否则 negative。 |

**开发透明说明**：设计仅基于 EXP-039 存档结果与一份 **GT-free** 基线 S3 残差探查（临时脚本已删除）：测得单图 >8px 观测比例范围 comp0 0–0.84%、comp1 0–1.97%，据此预期 80% 覆盖 guard 在确定性基线不触发；阈值 8px 来自 EXP-039（2×f_scale=4px），权重尺度 4px=f_scale，均为 GT-free 先验，无阈值网格。最终干净运行前删除探查文件与临时目录。

---

## 2. 基线复现与 sanity

| 校验项 | 本次 | 存档/预期 | 判定 |
|---|---|---|---|
| 静态 sanity（方向单测 / pycolmap SIMPLE_RADIAL 公式 / 合成 radial BA / pinhole 等价性） | 全部通过（公式 max diff 5.68e-14 px） | EXP-036/037 复用 | ✅ |
| RA/TA/轨迹池复现 | RA 中位 1.4810°、TA/池复现成功、keep_edges 57 | EXP-033/034/035 | ✅ |
| 基线 BA comp0 | S1/S2/S3 nfev **4/5/94**，status 2，cost 8563.931，obs med/RMS 0.6122→0.6119 / 1.7718→1.7675 px，track RMS 1.7771→1.7732 | EXP-037 完全一致（差 0.0） | ✅ |
| 基线 BA comp1 | S1/S2/S3 nfev **4/21/474**，status 2，cost 10864.001，obs med/RMS 0.5322→0.4318 / 2.5183→2.4734 px，track RMS 2.4214→2.3778 | 完全一致（差 0.0） | ✅ |
| 基线中心 | absMed 0.026474 m、absRMS 0.039124 m、relMed 0.6503%、relRMS 0.9416% | 差 0.0 | ✅ |
| 基線 metric / 提交 | 51.4286%/34.6154%/100%，A=18/52，rot 0.363°；提交 sha `f2a96b7daa869975…` | 与 EXP-037 相同 | ✅ |
| FD 校验（全部 7 个 run×2 分量×各阶段，共 50 次阶段/模型校验，含 V2 加权阶段） | max rel err 3.745e-9–5.171e-9 | <1e-4 | ✅ |

---

## 3. 变体设计与阶段预算

| 变体 | 轨迹 | S1/S2/S3 | S3 后鲁棒处理 | S4 | 标签 |
|---|---|---|---|---|---|
| `baseline_repro` | 确定性 top-2000 | 60/150/800 | 无 | 无（S3 即最终） | 复现对照 |
| `V1_cov_reject_cap800` | 确定性 top-2000 | 60/150/800 | 覆盖感知硬剔除：候选 >8px；每图最多删至保留 ≥80% 且 ≥50 obs；track 剩 <2 obs 丢弃 | joint sqc，cap **800** | 对照（B1+guard 同预算） |
| `V2_cov_soft_reweight_budget` | 确定性 top-2000（**不删任何 obs/track**） | 60/150/**1500** | 覆盖感知软权重（S3 残差处计算并冻结）：r≤8 w=1；r>8 w=1/(1+((r−8)/4)^2)，floor 0.02；每图有效权重 ≥80%；每 track ≥2 obs w≥0.5 | 加权 joint sqc，cap **2400** | 软重加权探索 |
| `V3_cov_reject_budget` | 确定性 top-2000 | 60/150/**1500** | 同 V1 覆盖感知硬剔除 | joint sqc，cap **2400** | **预注册预期主变体 / 确定性 best** |
| multi-seed (`seed_{101,202,303}_V3`) | EXP-038 `random_uniform_multiview_2000` 同规则 | 60/150/1500 | 同 V3 | 同 V3 cap 2400 | V3 多 seed 复现 |

---

## 4. 覆盖、剔除与重加权统计（GT-free）

### 4.1 确定性基线 V1/V3 硬剔除

| 分量 | obs 前→后 | 剔除总数（>8px / 短轨残余） | 占比 | tracks 前→后（<2 obs 丢弃） | 含 >8px obs 的 track 数 | 被剔观测残差 med/mean/max (px) | 保留残差 max (px) |
|---|---:|---|---:|---|---:|---:|---:|
| comp0 | 10097→10051 | 46（44 / 2） | 0.456% | 2000→1998（−2） | 29 | 13.80 / 17.81 / 46.91 | 7.93 |
| comp1 | 8691→8585 | 106（98 / 8） | 1.220% | 2000→1990（−10） | 56 | 13.10 / 16.87 / 58.94 | 7.91 |

- 覆盖 guard：**guard_binding_images=0（两分量）**；每图保留 obs：comp0 161 / 中位 1197 / 1578（最小保留比例 **0.9908**，最大删除比例 **0.921%**；`another_et006` 1195→1184 为最大删除），comp1 539 / 中位 1062 / 1208（最小保留比例 **0.9788**，最大删除比例 **2.116%**；`et_et004` 709→694 为最大删除）。零观测相机 0；有轨迹覆盖的图像对 comp0 **45/45**（<5 条轨迹的图像对 3 个）、comp1 **36/36**（<5 个 0 个）。与 EXP-039 B1 完全一致。
- 逐图（comp0 删除数：another_et001 5, 002 7, 003 5, 004 3, 005 4, 006 11, 007 6, 008 3, 009 2, 010 0；comp1：et000 5, 001 9, 002 10, 003 0, 004 15, 005 16, 006 16, 007 17, 008 18；完整逐图前/后/比例见 `EXP-040_results.json`）。

### 4.2 V2 软重加权统计（S3 处，无删除）

| 分量 | obs / tracks（前后相同） | >8px obs 数（占比） | 权重损失比例 | 权重 min / median / mean | w<0.5 / w<0.1 | 每图保留有效权重 min | guard 触发 / track 下限修正 track 数 | 每 track 最少活跃(w≥0.5) |
|---|---:|---:|---:|---|---:|---:|---|---:|
| comp0 | 10097 / 2000 | 44（0.436%） | 0.265% | 0.02 / 1.0 / 0.99735 | 28 / 13 | 0.9944 | 0 / 1 | 2 |
| comp1 | 8691 / 2000 | 98（1.128%） | 0.639% | 0.02 / 1.0 / 0.99361 | 54 / 31 | 0.9890 | 0 / 5 | 2 |

- >8px 观测残差 med/mean/max：comp0 15.27/18.39/46.91 px；comp1 13.72/17.87/58.94 px（权重由 S3 残差计算）。所有 2000 tracks、全部观测、全部图像对覆盖保留（零观测相机 0，pair 45/45 与 36/36，pairs_lt5 3 与 0）。

### 4.3 多 seed V3 覆盖统计

| Seed / 分量 | obs 前→后（剔除） | 剔除占比 | tracks 前→后 | 每图保留 obs min / med / max | 0-obs 相机 | 图像对覆盖 / 可能 | pairs_lt5 | 最大单图删除 |
|---|---:|---:|---|---:|---:|---|---:|---:|
| 101 comp0 | 8376→8342（34） | 0.41% | 2000→1997 | 262 / 868.5 / 1274 | 0 | 45/45 | 5 | 0.948% |
| 101 comp1 | 7410→7364（46） | 0.62% | 2000→1996 | 409 / 792 / 1130 | 0 | 36/36 | 0 | 1.087% |
| 202 comp0 | 8338→8295（43） | 0.52% | 2000→1997 | 244 / 853.5 / 1274 | 0 | **43/45** | 3 | 0.938% |
| 202 comp1 | 7471→7408（63） | 0.84% | 2000→1993 | 419 / 791 / 1151 | 0 | 36/36 | 0 | 1.795% |
| 303 comp0 | 8392→8356（36） | 0.43% | 2000→1997 | 247 / 866 / 1270 | 0 | 45/45 | 3 | 0.838% |
| 303 comp1 | 7474→7425（49） | 0.66% | 2000→1996 | 405 / 801 / 1160 | 0 | 36/36 | 0 | 1.590% |

所有 seed 均无零观测相机、每图保留 ≥98.2% 观测且 ≥244 obs，覆盖 guard 0 次触发；seed_202 comp0 有 2 个图像对不再由同一轨迹连接（43/45）。

---

## 5. 确定性变体：收敛、重投影、参数范围与耗时

### 5.1 收敛与最终阶段代价

| 变体 / 分量 | 最终数据集 tracks / obs | 阶段 nfev（S1/S2/S3/S4，cap） | 最终阶段 success / status / cap | 全阶段 success / strict | 最终目标 cost 初→末（最终数据集） | 未加权 fs4 cost 初→末 | obs med 初→末 (px) | obs RMS 初→末 (px) | track RMS 初→末 (px) | `ok_ba_converged` |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline comp0 | 2000/10097 | 4/5/**94**/—（60/150/800） | True / 2 / 否 | True / True | 8617.349→**8563.931** | 同左 | 0.6122→0.6119 | 1.7718→1.7675 | 1.7771→1.7732 | ✅ |
| baseline comp1 | 2000/8691 | 4/21/**474**/— | True / 2 / 否 | True / True | 11506.093→**10864.001** | 同左 | 0.5322→0.4318 | 2.5183→2.4734 | 2.4214→2.3778 | ✅ |
| **V1 comp0** | 1998/10051 | 4/5/94/**227**（60/150/800/800） | True / 2 / 否 | True / True | 5623.274→**5328.336** | 同左 | 0.6097→0.6011 | 1.0990→**1.0709** | 1.1108→**1.0668** | ✅ |
| **V1 comp1** | 1990/8585 | 4/21/474/**800/800** | **False / 0 / 是** | False / False | 5210.028→4122.332 | 同左 | 0.4258→0.4120 | 1.1034→1.0408 | 1.0933→1.0050 | ❌ |
| **V2 comp0** | 2000/10097 | 4/5/94/**82**（60/150/1500/2400，加权） | True / 2 / 否 | True / True | 6455.924→**6265.536**（加权目标） | 8617.349→8680.867（升） | 0.6119→0.6057（加权） | 1.2085→**1.1969**（加权；未加权 1.7718→1.8905） | 1.2030→**1.1927**（加权；未加权 1.7771→1.8878） | ✅ |
| **V2 comp1** | 2000/8691 | 4/21/474/**2400/2400** | **False / 0 / 是** | False / False | 7211.814→**6259.813**（加权目标，仍降） | 11506.093→11082.445（升 vs S3 10864） | 0.4318→0.4195（加权） | 1.4351→**1.3493**（加权；未加权 2.5183→2.6480） | 1.3727→**1.2851**（加权；未加权 2.4214→2.5665） | ❌ |
| **V3 comp0** | 1998/10051 | 4/5/94/**227**（60/150/1500/2400） | True / 2 / 否 | True / True | 5623.274→**5328.336** | 同左 | 0.6097→0.6011 | 1.0990→**1.0709** | 1.1108→**1.0668** | ✅ |
| **V3 comp1** | 1990/8585 | 4/21/474/**1860**（60/150/1500/2400） | True / 2 / 否 | True / True | 5210.028→**4119.443** | 同左 | 0.4258→**0.4108** | 1.1034→**1.0405** | 1.0933→**1.0047** | ✅ |

- V1 与 V3 的 comp0 完全一致（S3 94<800），V1 与 EXP-039 B1 确定性逐项一致；V3 与 EXP-039 事后 B1+S4cap2000 逐项一致（comp1 1860 收敛，cost 4119.4431）。
- V2 的加权目标 cost 两分量均下降、加权残差统计下降，但 comp1 在 2400 次仍 status=0（未收敛）；其未加权 fs4 cost/重投影在完整观测上升高（因不再拟合 >8px 离群观测），与 EXP-039 B1 全量观测口径现象一致；`ok_ba_converged=False`（按预注册加权口径仍要求最终阶段收敛）。

### 5.2 参数范围、深度、gauge 与耗时

| 变体/分量 | k 范围 | f/f0 范围 | 角点径向尺度 `1+k r²` | minDepth | gauge/root/root-rot 误差 | 优化耗时（S1+S2+S3+S4） |
|---|---|---|---:|---:|---|---:|
| V1 comp0 | [−0.01497, +0.01956] | [0.99457, 1.00448] | [0.9934, 1.0087] | 0.6602 | 0/0/0 | 0.06+0.11+2.01+5.40 = 7.58 s |
| V1 comp1 | [−0.13339, −0.10644] | [0.94498, 0.96234] | [0.9550, 0.9638] | 1.0044 | 0/0/0 | 0.05+0.43+9.76+18.46 = 28.69 s |
| V2 comp0 | [−0.01718, +0.01834] | [0.99518, 1.00500] | [0.9925, 1.0081] | 0.6605 | 0/0/0 | 0.06+0.11+1.99+2.18 = 4.33 s |
| V2 comp1 | [−0.13230, −0.10635] | [0.94647, 0.96516] | [0.9555, 0.9640] | 1.0056 | 0/0/0 | 0.05+0.40+9.73+53.31 = 63.49 s |
| V3 comp0 | [−0.01497, +0.01956] | [0.99457, 1.00448] | [0.9934, 1.0087] | 0.6602 | 0/0/0 | 0.07+0.11+1.93+5.31 = 7.41 s |
| V3 comp1 | [−0.13430, −0.10682] | [0.94307, 0.96089] | [0.9545, 0.9636] | 1.0054 | 0/0/0 | 0.05+0.40+9.80+38.38 = 48.64 s |

- 所有变体/seed 全部阶段有限、无 NaN/Inf、深度全正、k/f 无碰界、无角点折叠、gauge/root/root-rot 误差 0；每阶段解析 Jacobian FD max rel err 3.75e-9–5.17e-9（含 V2 加权阶段）。
- 确定性 run 耗时：V1 38.63 s（radial 36.77 s + pinhole 1.71 s）、V2 70.09 s（radial 68.25 s + pinhole 1.68 s）、V3 58.34 s（radial 56.54 s + pinhole 1.65 s）；per-seed V3 见 §7。

---

## 6. 确定性中心误差、旋转与 metric

### 6.1 整体中心误差（逐 GT 场景 Umeyama，19 图）

| 方法 | absMed (m) | absRMS (m) | relMed | relRMS | vs EXP-037 变化（absMed/absRMS/relMed/relRMS） | 判定 |
|---|---:|---:|---:|---:|---|---|
| EXP-037 主方案（本次复现） | 0.026474 | 0.039124 | 0.6503% | 0.9416% | 基准 | baseline |
| **V1_cov_reject_cap800** | 0.027418 | 0.036477 | 0.6260% | 0.8791% | −3.57% / +6.77% / +3.75% / +6.63% | negative（comp1 cap） |
| **V2_cov_soft_reweight_budget** | **0.025174** | **0.036093** | **0.5711%** | **0.8718%** | **+4.91% / +7.75% / +12.18% / +7.41%**（四项全改善） | negative（comp1 加权 S4 cap；探索性高指标） |
| **V3_cov_reject_budget（best，PRIMARY）** | 0.027327 | 0.036364 | 0.6200% | 0.8767% | −3.22% / +7.06% / +4.67% / +6.89% | **positive（确定性判据）** |
| EXP-039 posthoc B1+S4cap2000（历史） | 0.027327 | 0.036364 | 0.6200% | 0.8767% | 同 V3（逐位一致） | 参照 |
| 参照：EXP-035 pinhole jointR | 0.030639 | 0.049113 | 0.7806% | 1.1604% | — | 参照 |
| 参照：EXP-036 主 50 次 | 0.032894 | 0.046413 | 0.7463% | 1.0962% | — | 参照 |

### 6.2 逐场景中心误差

| 方法 | another_ET absMed / relMed / relRMS（relMed ratio vs base） | ET absMed / relMed / relRMS（ratio） | 场景 guard≤1.25 |
|---|---|---|---|
| baseline（EXP-037 复现） | 0.03311 / 0.8436% / 0.9514% | 0.026474 / 0.6006% / 0.9305% | — |
| V1 | 0.027923 / 0.7114% / 0.8986%（0.843） | 0.025355 / 0.5753% / 0.8570%（0.958） | ✅ |
| V2 | 0.028904 / 0.7364% / 0.9061%（0.873） | 0.023381 / 0.5305% / 0.8320%（0.883） | ✅ |
| **V3** | 0.027923 / 0.7114% / 0.8986%（0.843） | 0.026404 / 0.5990% / 0.8517%（0.997） | ✅ |

### 6.3 ETs-only metric（`third_party/metric.py::score`，19 有效位姿 + 3 outliers NaN，GT-free 标签；score 与显式 breakdown 交叉校验 diff 0.0）

| 方法 | score | mAA | clusterness | A/52 | Δscore / ΔmAA vs EXP-037 (pp) | Δ vs COLMAP pinhole (pp) | gap to COLMAP simple-radial (score / mAA, pp) | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| EXP-037 主方案（复现） | 51.4286% | 34.6154% | 100% | 18 | 基准 | +9.01 / +7.70 | 10.51 / 10.25 | baseline |
| **V1** | 55.5556% | 38.4615% | 100% | 20 | +4.1270 / +3.8462 | +13.14 / +11.54 | 6.38 / 6.41 | 复现 EXP-039 B1 |
| **V2** | **57.5342%** | **40.3846%** | 100% | **21** | **+6.1056 / +5.7692** | +15.11 / +13.46 | 4.41 / 4.49 | 探索性（comp1 加权 S4 cap 未收敛） |
| **V3（确定性 best）** | **55.5556%** | **38.4615%** | 100% | **20** | **+4.1270 / +3.8462** | **+13.14 / +11.54** | **6.38 / 6.41** | 两分量严格收敛；确定性判据通过 |
| COLMAP pinhole（EXP-001 历史参考） | 42.42% | 26.92% | 100% | — | — | 基准 | — | 未重跑 |
| COLMAP simple-radial（EXP-023 均值参考） | 61.94% | 44.87% | 100% | — | — | — | 基准 | 未重跑 |

逐场景 metric（Horn 三点子集；阈值 hits 顺序 0.002/0.005/0.008/0.01/0.02/0.04；beyond 为 0.008/0.01/0.02/0.04 之和）：

| 方法 | another_ET Horn mAA；hits；beyond | ET Horn mAA；hits；beyond | 全局旋转误差中位 |
|---|---|---|---:|
| baseline | 32.14%；[3,4,4,4,5,8]；9 | 37.50%；[1,3,4,4,5,8]；9 | 0.363° |
| V1 | 35.71%；[3,3,4,5,6,7]；10 | 41.67%；[3,4,4,5,6,7]；10 | 0.292° |
| V2 | 32.14%；[3,4,4,4,6,7]；9 | 50.00%；[3,3,5,5,6,8]；12 | 0.300° |
| **V3** | **35.71%；[3,3,4,5,6,7]；10** | **41.67%；[3,4,4,5,6,7]；10** | **0.292°** |

- V3 相对 baseline 两场景各 +1 beyond 命中（A 18→20，+4.13pp score / +3.85pp mAA）；unweighted metric 评估独立于被剔观测。V2 主要增益来自 ET 场景（beyond 9→12），another_ET 不变；但 comp1 未收敛。
- V3 整体 absMedian 比 baseline 略差（+3.22%，与 EXP-039 posthoc 相同），其余三项中心指标改善（relRMS −6.89%）；场景 guard 通过；逐图中心与 Umeyama 命中完整数据在 `EXP-040_results.json`。

---

## 7. 多 seed 复现（V3；seeds 101/202/303，EXP-038 同随机规则）

规则：`np.random.default_rng([seed, cid]).choice(valid len≥3 pool, 2000, replace=False)`（与 EXP-038 相同；seed 101/202 的 track ids sha16 与 EXP-038/039 存档一致，见 `EXP-040_results.json`）。

### 7.1 逐 seed 结果

| Seed | 选择（comp0/comp1 tracks/obs） | V3 收敛：comp0 / comp1 最终阶段 nfev（cap；status） | 全阶段 success / strict | 覆盖 | metric score / mAA / cluster（A/52） | relMed / relRMS | absMed (m) | 相对 EXP-038 同 seed Δscore / ΔmAA / ΔrelRMS / ΔabsMed |
|---|---|---|---|---:|---|---:|---:|---|
| 101 | 2000/8376；2000/7410 | S4 **403**/2400（status2）✅ / S4 **1961**/2400（status2）✅ | True/True；True/True | 无零观测；min obs 262/409；min ret 0.9905/0.9891 | **61.3333% / 44.2308% / 100%（23/52）** | 0.5347% / **0.7561%** | 0.021729 | **+1.8739pp / +1.9231pp / −0.0042pp / −0.19mm** |
| 202 | 2000/8338；2000/7471 | S4 201/2400（status2）✅ / S3 915/1500✅，S4 **2400**/2400（**status0 cap**）❌ | True/True；False/False | 无零观测；min obs 244/419；min ret 0.9906/0.9820；comp0 pair 43/45 | **49.2754% / 32.6923% / 100%（17/52）** | 0.6109% / **0.8050%** | 0.026928 | **−4.2458pp / −3.8462pp / −0.0070pp / +3.00mm** |
| 303 | 2000/8392；2000/7474 | S4 **866**/2400（status2）✅ / S3 445/1500✅，S4 **2400**/2400（**status0 cap**）❌ | True/True；False/False | 无零观测；min obs 247/405；min ret 0.9916/0.9841 | **51.4286% / 34.6154% / 100%（18/52）** | 0.5074% / **0.8441%** | 0.022169 | **0.0000pp / 0.0000pp / +0.0256pp / −3.10mm** |

- 各 seed 剔除：101 34/46 obs（comp0/comp1），202 43/63，303 36/49；guard 全不触发；全部 tracks 1997/1996、1997/1993、1997/1996。seed_101 两分量 S4 收敛；seed_202/303 comp1 均 S3 已 status=2（seed_202 比 EXP-038 基线 800 cap 有改善），但 S4 2400/2400 仍触上限。
- 各 seed comp1 最终阶段 cost/重投影（干净数据集，初→末）：101 3515.908→2756.0，obs RMS 1.0264→0.9087、track RMS 0.9827→0.8601；202 3662.232→2847.911，obs RMS 1.0501→0.9252、track RMS 1.0207→0.8807（未收敛但仍在下降）；303 3703.488→2840.130，obs RMS 1.0538→0.9199、track RMS 1.0150→0.8666（未收敛仍下降）。所有最终深度正、gauge 0、k∈[−0.1472, +0.0165]、f/f0∈[0.9427, 1.0053]（无碰界、无折叠）。
- seed 耗时（total / pinhole / radial）：101 59.66/1.56/57.95 s；202 65.27/1.83/63.29 s；303 69.35/1.52/67.69 s（radial 含 S4 comp1 46.3/56.3/48.6 s）。

### 7.2 3-seed 均值对照

| 方法 | score 均值±std（范围） | mAA 均值±std（范围） | relRMS 均值±std（范围） | relMed 均值 | absMed 均值±std (m) | absRMS 均值 (m) |
|---|---|---|---:|---:|---:|---:|
| **V3, seeds 101/202/303（本次）** | **54.0124±5.2508%（49.28–61.33）** | **37.1795±5.0474%（32.69–44.23）** | **0.8017±0.0360%（0.7561–0.8441）** | 0.5510% | 0.02361±0.00235 | 0.03283 |
| EXP-038 同 3 seeds（101/202/303，基線） | 54.8031±3.4016%（51.43–59.46） | 37.8205±3.2686%（34.62–42.31） | 0.7969±0.0260%（0.7603–0.8184） | 0.5647% | 0.02370±0.00138 | 0.03259 |
| EXP-038 4 seeds（101/202/303/404，参考） | 52.8670±4.4635%（47.06–59.46） | 36.0577±4.1636%（30.77–42.31） | 0.8287±0.0595%（0.7603–0.9240） | 0.5969% | 0.02486±0.00233 | 0.03408 |
| COLMAP pinhole（历史参考） | 42.42% | 26.92% | — | — | — | — |
| COLMAP simple-radial（历史参考） | 61.94% | 44.87% | — | — | — | — |

- V3 3-seed 均值相对 **同 3 seeds EXP-038 基线**：score −0.7906pp、mAA −0.6410pp、relRMS +0.0048pp（略差）、relMed −0.0137pp（略好）、absMed −0.096mm（略好）、absRMS +0.24mm（略差）。
- V3 3-seed 均值相对 **EXP-038 4-seed 参考**：score +1.1454pp、mAA +1.1218pp、relRMS −0.0270pp、relMed −0.0459pp、absMed −1.25mm；但这是不同 seed 集合的对比，不能替代同 seed 比较。
- 跨 seed 稳健性：score 非低于同 seed 基线 2/3（seed101 升、seed303 平、seed202 降 4.25pp）；relRMS 不劣于同 seed 基线 2/3（101/202 略好、303 差 0.0256pp）；comp1 最终阶段收敛仅 1/3（101 收敛；202/303 cap）。

---

## 8. 预注册判据核对

| 判据 | 要求 | 结果 | 判定 |
|---|---|---|---|
| `sanity` | 静态 + RA/TA/池复现 + 全 run 全阶段 FD 通过 | 静态/流复现通过；50 次阶段/模型 FD max rel err 5.17e-9；`sanity_ok=True` | ✅ |
| `baseline_reproduction` | 与 EXP-037 逐位一致（BA/中心/metric/sha） | 全部差 0.0；提交 sha 同 `f2a96b7daa869975…` | ✅ |
| `coverage_ok` | 无零观测相机；硬剔除每图 ≥80% & ≥50 obs；软重加权每图有效权重 ≥80% | V1/V2/V3/所有 seed 均满足；guard 0 次触发；零观测相机 0 | ✅ |
| 确定性 V3 `ba_converged` | 两分量最终阶段 status 1–4 非 cap、全阶段成功、cost/重投影降、约束/gauge 正常 | comp0 S4 227/2400 status2；comp1 S4 1860/2400 status2；strict True；cost/重投影均降；`ok=True` | ✅ |
| 确定性 V3 `deterministic_positive` | ba_converged ∧ cluster 100 ∧ coverage ∧ score>51.43 ∧ mAA>34.62 ∧ relRMS≤0.9416 ∧ 场景 guard | 55.56/38.46/100；relRMS 0.8767%；场景 ratio 0.843/0.997；`deterministic_best_positive=True`，V3 为确定性 best（V1/V2 未收敛不计入 converged pool） | ✅ |
| 多 seed 收敛 | 3 seeds 两分量最终阶段均 status 1–4 非 cap | seed101 ✅；seed202 ❌ comp1 S4 2400 cap；seed303 ❌ comp1 S4 2400 cap → `all_seed_final_converged=False` | ❌ |
| 多 seed clusterness / coverage | 100% / 全部满足 | 3/3 clusterness 100%；3/3 coverage ok | ✅ |
| 多 seed 均值 score/mAA | > 同 3 seeds 基线（54.8031/37.8205）且 > 4-seed 均值（52.8670/36.0577） | 54.0124/37.1795：> 4-seed 均值 ✅；< 同 3 seeds 基线 ❌ | ❌ |
| 多 seed 均值 relRMS | ≤ 同 3 seeds 均值（0.7969%）且 ≤ 4-seed 均值（0.8287%） | 0.8017%：≤ 4-seed ✅；> 同 3 seeds ❌ | ❌ |
| 跨 seed 稳定 | ≥2/3 seeds score 不低于同 seed 基线；≥2/3 relRMS 不劣 | 2/3、2/3（seed202 score −4.25pp；seed303 relRMS +0.0256pp） | ✅（但不足以抵消上面失败） |
| **`multi_seed_positive`** | 以上所有多 seed 条件 | 存在收敛失败 + 均值未超同 seeds + relRMS 未 ≤ 同 seeds | **False** |
| **`overall_verdict`** | sanity∧baseline∧deterministic_positive∧multi_seed_positive | 前三项通过、multi-seed 未达 | **negative** |

预注册 `best_variant = V3_cov_reject_budget`（确定性 converged pool = [V3]；V1/V2 因 `ok_ba_converged=False` 不进 converged pool）；`overall_positive=False`、`overall_verdict=negative`。未调阈值/判据，未用事后追加结果替换。

---

## 9. 讨论、失败原因与局限

1. **覆盖感知的作用与边界**：EXP-039 的 A 系列质量门控失败是严重的**轨迹选择覆盖偏置**（某相机 0 观测、图像对覆盖大幅丢失）；本次的覆盖约束作用在**事后 outlier 剔除/重加权**上。在确定性基线与全部 3 seeds 上，>8px 观测只占 0.41%–1.28%，单图最大删除 ≤2.12%，零观测相机始终为 0，图像对覆盖基本完整（仅 seed202 comp0 43/45）。因此 guard 0 次触发是预期且合理的结果：**B1/V3 的 seed 不稳定并非由每相机观测覆盖崩坏造成**，而是硬删除改变了联合 BA 的有效目标/局部解，且 S4 联合重优化非常慢（comp1 需 ~1860 次左右才 ftol；2400 在 seed202/303 仍不足）。
2. **收敛预算的关键性**：确定性上 cap 800→2400 让 comp1 从 800 cap 变为 1860 status=2，metric 与中心保持在 posthoc 水平（55.56/38.46、relRMS 0.8767%）；但 S4 迭代量约为基线 S3（474）的 4 倍，说明“删点后重新联合优化”在平坦谷底的效率并未改善。多 seed 下 S3 扩到 1500 让 seed202 comp1 S3 从 EXP-038 的 800 cap 变为 915 status=2，但 S4 仍触 2400 cap。仅增大 `max_nfev` 不是稳定且可负担的收敛策略；需要更合理的重置/热启动、加权/预条件或早停/重三角化策略（本次未测，不事后调参）。
3. **V2 软重加权的探索性信号**：不删任何观测/轨迹、每图有效权重 ≥98.9% 的软重加权在确定性基线上取得了全部方法最佳 metric（57.53/40.38，A=21）与四项中心指标全部改善（relRMS 0.8718%，absMed −4.91%），说明“只降权不硬删”在确定性数据上可能保留全部覆盖且更充分降权离群观测。但 comp1 加权 S4 在 2400 次仍 status=0（目标 cost 仍下降，尚未收敛），按预注册未过 `ba_converged`；未对它做 seed 复现，因此**不能声称稳定增益**，只作为后续可检验方向（更好的加权优化/预条件或更大预算）。
4. **多 seed 的指标敏感性**：V3 在 seed_101 上 +1.87pp（A 22→23）、relRMS 略优；在 seed_303 上 metric 持平但 relRMS 略差；在 seed_202 上虽 relRMS 改善 0.007pp，但 metric −4.25pp（A 19→17）、absMed +3mm 变差。3-seed 均值（54.01/37.18、relRMS 0.8017%）未超过同 3 seeds 的 EXP-038 基线（54.80/37.82、relRMS 0.7969%），且未全收敛，符合预注册“只单 seed 提升/多 seed 不复现→未达”的判定。metric 阈值极严（1 命中=1.9231pp）与 Horn 三点对齐对子集敏感，进一步放大了不同 seed 间差异。
5. **局限**：仅 ETs 单数据集；仅 3 个 seed（101/202/303），未运行 seed_404；V2 未做多 seed；仅一个 outlier 阈值 8px、一个权重函数/尺度 4px、一个预算方案（S3 1500、S4 2400）；硬剔除不重三角化、不更新观测权重；单次 IRLS 外迭代（V2 权重冻结在 S3）；COLMAP pinhole/simple-radial 为历史日志参考值未重跑；K 来自同批 matches 的 COLMAP pinhole BA（循环性同 EXP-033–039）。
6. **异常/透明记录**：
   - 设计阶段运行了 1 次 GT-free 基线 S3 探查（仅打印残差/覆盖统计，脚本与输出已删除），未使用 GT；探查数据仅用于确认覆盖 guard 预期不触发与设定权重公式。
   - 首次完整运行（wall 368.45 s，日志/产物已被后续覆盖）在新增的 `apply_obs_filter_cov` 统计字段中把 dropped counts 误当作 retained counts，导致日志/JSON 中 `filters[*].per_image`、`min_retained_obs_image` 等**报告字段**错误（筛选实际逻辑、BA 优化、metric/中心、独立计算的 `coverage_integrity` 与判据均不受影响，V1/V3 数值与正式运行一致）。发现后仅修复该统计 bug，并在 13:33:45–13:40:03 UTC 完整重跑一次干净运行；**本报告与全部交付文件仅来自重跑（wall 378.50 s）**，首次运行产物已被覆盖。开发透明记录保留。
   - 除该报告字段 bug 修复外，无其他代码/判据/阈值修改；脚本 sha 起止一致 `633e79dae0c7c45f…`；`EXPERIMENT_LOG.md` 在脚本运行期间未改动，脚本结束后仅追加 EXP-040 一行。

---

## 10. 资源、清理与完整性

| 项目 | 数值 |
|---|---|
| 环境 | Python 3.10.20、Windows-10-10.0.19045-SP0、numpy 2.2.6、cv2 4.13.0、scipy 1.15.3、h5py 3.12.1、pycolmap 3.11.1、psutil 7.2.2；`OMP/MKL/OPENBLAS/NUMEXPR=4`、`cv2.setNumThreads(4)`；CPU only |
| 总 wall | **378.50 s（6.31 min）**（UTC 13:33:45→13:40:03；`script_sha256_at_start == at_end == 633e79dae0c7c45f10e0553d6496eb0f676f56c3aa663223c051d266f43edca9`） |
| 阶段耗时 | static sanity 0.188 s；数据/RA/TA/轨迹池 1.969 s；baseline_repro（含在 14.62 s 单 run 内；其 radial 12.62 s）；V1 38.63 s；V2 70.09 s；V3 58.34 s；seed_101_V3 59.66 s；seed_202_V3 65.27 s；seed_303_V3 69.35 s；cleanup 0.0004 s |
| CPU / 内存（psutil 0.1 s，3495 samples） | 进程 CPU 平均 **99.95%**、峰值 **129.0%**；系统 CPU 平均 14.49%、峰值 70.8%；CPU user 336.08 s + sys 42.48 s；RSS 平均 **152.75 MB**、峰值 **166.11 MB**，峰值工作集 167.54 MB；无 GPU |
| 清理 | 主脚本清理 `EXP-040_tmp/gt_ETs.csv`、`th_ETs.csv` 共 2 文件 **5,559 B**，删除 tmp 目录（`tmp_dir_removed=True`）；开发探查脚本/输出与重复 console 日志已删除；保留 EXP-040 脚本/预注册/结果/日志/汇总 CSV/提交 CSV/报告 |
| 完整性 | 受保护目标 150 文件（`work/featureout` 全部、`data` 全部、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION}.md`）前后 size/mtime_ns/sha256 全一致；额外只读目标 78 项（EXP-033..039 产物/脚本及 `__pycache__`，展开 82 文件）与受保护 150 文件合计 **232 文件**前后全一致；`experiment_log_untouched_by_script=True` |
| 源数据哈希 | ETs keypoints `a5b3f9aca75ede5b693c6d5ece6b120b06ff8b8e7718649757f53f6151c98758`（729,784 B）；matches `022876f4ae21be7ada4fb94d900f7d1e7daa647b2c5e435220bfc4fdc87c80f5`（1,182,704 B） |
| 参考脚本 sha256 | EXP-037 `49ac52dece083ce2c49b5fb6793576d0922e229ee87860ce3c2d5d0f76812bed`；EXP-038 `ccb0d2523e0f826c2dff586fd655eb6f9eb2840053ca423f46f8bde47406fa90`；EXP-039 `1ddc790c69cb1aa94cc61ebfcde5bea17548036ad046a0bb5b4755e428481bbf` |

---

## 11. 产出文件与复现

`work/experiments/` 下 EXP-040 产物（大小 / sha256）：

- `EXP-040_preregistration.json`（8,271 B；`f7fb066ebbb05122b4dc9e3e1d5b673d1bb566d40c5b3a15ddb9401bc32c5773`）
- `EXP-040_robust_ba_replication.py`（100,141 B；`633e79dae0c7c45f10e0553d6496eb0f676f56c3aa663223c051d266f43edca9`）
- `EXP-040_results.json`（777,179 B；`9319a474b4ce797e26e611203947a8437af7df25ffd81907b32403bc21a60751`）
- `EXP-040_analysis.log`（16,910 B；`02b07585f687326727ce9b51a5d3e6c7a103db5ccb8d58be3e308dcfdd94270b`）
- `EXP-040_runs_summary.csv`（5,945 B；`0b376052b1dfcef96b7dd3c92296b67978a4dafa532b98feceab0d0ca4eaafec`）— 全部 7 runs 的收敛/剔除/权重/重投影/k/f/中心/metric/耗时汇总
- 提交 CSV（均 19 有效位姿 + 3 outliers NaN，GT-free 标签）：
  - `EXP-040_submission_baseline_repro.csv`（3,794 B；`f2a96b7daa86997500ce940597907cb4fcd227c409780324d3ed94ddaf480c99`，同 EXP-037 主方案）
  - `EXP-040_submission_V1_cov_reject_cap800.csv`（3,794 B；`2401ab70c5de53e50523b6624223e888bd2bc339a7bb92f0fa436fca70b4bf7d`，同 EXP-039 B1）
  - `EXP-040_submission_V2_cov_soft_reweight_budget.csv`（3,794 B；`a341c3219d2b248827b0d044f84983a4cfceefcec2696c76a9eed7fcc0db1d2c`）
  - `EXP-040_submission_V3_cov_reject_budget.csv`（3,794 B；`30b5af4cf4ad789d30429fe35c546f8cc8ac2ec65c6105f884d88dbef6e14f42`）— 确定性 best
  - `EXP-040_submission_seed101_V3.csv`（`1789eae682df26a61552b6cb51e9ca001fd42aed821c88fa3976687b2d8fb495`）
  - `EXP-040_submission_seed202_V3.csv`（`871c7290fa344c56933d2812d36d5bcd160ea0924973fd662c1d23e08ff53489`）
  - `EXP-040_submission_seed303_V3.csv`（`cd177d969beeae03725d18fa3c01b6981c0ba48f6ea7ea06becda73afece4826`）
- `EXP-040_report.md`：本报告。
- `learning/experiments/EXPERIMENT_LOG.md`：脚本结束后追加 EXP-040 一行（状态“已完成，结果待讲解”）。

复现命令（项目根目录 PowerShell；纯 CPU 约 378.5 s / 6.31 min）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& tools\run_env.ps1 -B -u work\experiments\EXP-040_robust_ba_replication.py
```

---

## 12. 一句话结论

覆盖感知硬剔除 + 扩大 S4 预算（V3）在确定性 ETs 基线上真正收敛并复现 55.56%/38.46%/100%、relRMS 0.8767% 的增益，但多 seed（101/202/303）下 2/3 seeds 的 comp1 S4 仍在 2400 次触上限，且 3-seed 均值（54.01%/37.18%、relRMS 0.8017%）未超过 EXP-038 同 seeds 基线（54.80%/37.82%、0.7969%），预注册多 seed 判据未达、整体判定 negative；覆盖 guard 在所有 run 均未触发（无覆盖偏置）；软重加权 V2 在确定性上给出最高的探索性指标（57.53%/40.38%、relRMS 0.8718%）但 comp1 加权 S4 未收敛，留待后续。
