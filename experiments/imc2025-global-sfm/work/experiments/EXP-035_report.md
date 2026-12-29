# EXP-035 报告：ETs 多视图特征轨迹三角化与轻量鲁棒 Bundle Adjustment（Global SfM 局部闭环）

- 状态：**已完成，结果待讲解**
- 预注册：`work/experiments/EXP-035_preregistration.json`（脚本计算前落盘；sha256 `ba7f1eac0bc32148…9c471b6`）
- 执行时间（UTC）：2026-12-22T10:33:12Z → 2026-12-22T10:33:16Z；总脚本 wall **4.59 s**（纯 CPU，`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`cv2.setNumThreads(4)`；无 GPU、无 Kaggle 提交、未改核心代码/数据/受保护文件）
- 核心结论：
  1. **约定/复现/sanity 全通过**：合成 h5 匹配方向单测、4 相机合成投影+DLT 三角化+相似变换 gauge 单测、小规模合成 fixedR/jointR BA 单测全部通过（DLT 3D 误差 2.33e-14，投影 2.27e-13 px，伪符号约定 0/200 正深度；合成 BA 中心相对误差 12.4%→0.30%/0.92%，非根旋转误差 0.744°→0.104°）。实测初始态 4 次解析稀疏雅可比方向有限差分校验最大相对误差 **3.96e-9**。只读重跑 EXP-033 Stage A/B：RA 全局旋转误差中位 1.4810°（与存档差 0.00000°、root-gauge 旋转最大差 4.96e-10）；重跑 EXP-034 Stage C：非线性 TA 中心与存档最大差 4.96e-10，基线 metric **3.7736% / 1.9231% / 100.00%** 与中心误差逐项精确复现（基线提交文件与 `EXP-034_submission.csv` 哈希一致）。
  2. **轨迹与三角化**：只在两个 2-core 纯场景分量（`cluster0` another_ET 10 节点/31 边；`cluster1` ET 9 节点/25 边）的 56 条可靠边上构建冲突感知关键点轨迹（共 57,195 行 raw matches；冲突丢弃 6,824 / 3,134）；tracks≥2 为 7,674 / 7,307；`P_i=[R_i | -R_i c_i]` DLT + 正深度 + RMS<20 px + 视差≥2° 筛选后有效 3D 点 **6,227 / 6,390（合计 12,617；其中多视图 len≥3 共 7,429）**，有效观测重投影中位 2.42 / 3.36 px、视差中位 18.9° / 12.1°；确定性采样每分量 2,000 个多视图轨迹（10,097 / 8,691 观测）进入 BA。
  3. **BA_fixedR（主方法：优化相机中心 + 3D 点，固定 RA 旋转）**：两分量均 `success=True`（status=2，nfev 27 / 33；cost 145,916→23,304 / 198,339→27,906），选中轨迹观测重投影 RMS 8.48→2.73 px / 10.08→3.35 px（中位 3.18→0.99 / 5.50→1.50 px），轨迹 RMS 中位 3.52→1.21 / 6.47→1.71 px；所有深度为正、gauge 误差 0。中心误差整体 rel median **3.75%→3.17%**、rel RMS **6.24%→4.19%**、abs median **0.1640→0.1279（−22.0%）**、abs RMS **0.2553→0.1713（−32.9%）**；metric **3.77% / 1.92% / 100% → 10.91% / 5.77% / 100%**（A=3/52）。
  4. **BA_jointR（次方法：在 BA_fixedR 基础上联合优化非根相机旋转 + 中心 + 3D 点，root 旋转固定）**：两分量均收敛（status=2，nfev 17 / 23；cost 23,304→8,617 / 27,906→11,506），观测重投影 RMS 2.73→1.77 px / 3.35→2.52 px（中位 0.99→0.61 / 1.50→0.53 px）；中心误差整体 rel median **3.75%→0.78%**、rel RMS **6.24%→1.16%**、abs median **0.1640→0.0306（−81.3%）**、abs RMS **0.2553→0.0491（−80.8%）**；another_ET rel median 4.95%→0.71%，ET 3.47%→0.81%；全局旋转误差中位 **0.304°**（基线 RA 1.481°），隐含中心方向误差中位 **0.61°**（基线 1.58°）；metric **34.92% / 21.15% / 100%**（A=11/52）。仍低于 COLMAP pinhole 参考 42.42% / 26.92% / 100%（simple-radial 61.94% / 44.87%，未重跑），但已进入同一量级。
  5. **预注册判据**：`BA_fixedR`（主）与 `BA_jointR`（次）均满足 `sanity/reproduction、ba_converged、center_improved、metric_improved` 全部正判据，`overall_verdict = positive`。须强调：主方法 fixedR 中心改善中等且 ET 场景 Horn mAA 归零（见 §7 对固定旋转误差偏差的分析），大幅提升来自联合旋转优化的 `BA_jointR`（次要方法）。
  6. **资源/完整性**：总 wall 4.59 s（Stage A 0.58 s、轨迹+三角化 1.30 s、BA 合计 1.86 s、评估 0.17 s）；进程 CPU 均值 98.2%、峰值 114.7%，RSS 峰值 139.12 MB；清理 `EXP-035_tmp` 2 个临时文件 5,559 B 并删除临时目录；150 个受保护文件 + 15 个额外只读文件（EXP-033/034 产物与既有 `__pycache__`）共 165 文件前后 size/mtime_ns/sha256 全一致；脚本运行期间 `EXPERIMENT_LOG.md` 未改动，运行后仅追加 EXP-035 一行。

---

## 1. 预注册假设、预测与 GT 使用边界

预注册固定内容在数据计算前写入 `EXP-035_preregistration.json` 并记录于结果 JSON `meta.pre_registration`。核心固定项：

| 项 | 预注册值 / 规则 |
|---|---|
| **H1（BA 中心）** | 以 EXP-033 RA 旋转（中位误差 1.48°）与 EXP-034 非线性 TA 中心（整体 rel median 3.75%）为初值，多视图三角化 + 鲁棒 BA（先固定旋转优化中心+点，时间允许再联合旋转）应收敛重投影误差；固定约 1.5° 旋转误差可能给中心更新带来偏差，因此仅将“中心是否改善”作为待检验假设，不预设一定改善 |
| **H2（metric）** | 仅当中心精度显著改善时才可能超过 EXP-034 的 3.77% / 1.92% / 100%；阈值 0.002–0.04 m 仅相当于场景 RMS 的 0.2%–1%，预期小幅 metric 变化需大幅中心误差下降支撑 |
| **H3（轨迹）** | 可靠分量边 dense（56 边 57,195 raw rows）；冲突感知关键点轨迹可得每分量数千条多视图轨迹；线性 DLT 在 RA/TA 初值下能得到正深度且中位 RMS 数 px 的 3D 点，足以支撑每分量 2000 轨迹的轻量稀疏 BA |
| 匹配/边集 | 只读复用 ETs primary `recon_pinhole` K（合法性门槛 + DB prior 回退，22/22 `SIMPLE_PINHOLE`）；Stage A/B、Stage C 边过滤 `<5°` 与 2-core 分量规则与 EXP-033/034 完全一致；跨场景/离群边不进入轨迹与 BA |
| 轨迹/三角化 | 规范 raw matches（key1>key2 交换列）；边按 `(-nvalid,a,b)` 排序；关键点贪心并查集，仅镜像集合不相交时合并，冲突匹配丢弃并计数；DLT `P_i=[R_i|-R_i c_i]`（归一化像点）；有效点门限：所有视角深度>0、track RMS 重投影 < **20 px**、最大两两射线夹角（视差）≥ **2°**、len≥2 |
| BA 采样与固定配置 | 每分量最多 **2000** 个有效轨迹；确定性排序 `(0 if len>=3 else 1, -length, -parallax, rms_reproj, track_id)`（无随机采样，seed 20261222 固定）；`scipy.optimize.least_squares(method='trf', loss='soft_l1', f_scale=4.0 px, max_nfev=50, xtol=ftol=gtol=1e-7, x_scale='jac')`；解析稀疏 CSR 雅可比；gauge：每分量 root 中心=0，gauge 相机=距 root 最远的非根节点，其最大绝对值坐标固定为初值；jointR 额外固定 root 旋转。固定 loss/scale/weights/参数，无网格搜索 |
| GT 边界 | `data/train_labels.csv` 仅用于评估（逐场景 Umeyama 中心误差、metric 分解、场景组成统计、坐标验证/诊断）。**不参与**边选择、轨迹构建、三角化门限、采样排序、BA 变量/残差/代价/loss/gauge、场景标签或提交生成 |
| 正判据 | ① `sanity_and_reproduction`（方向/投影/合成 BA/实测雅可比检查全过；RA、EXP-034 基线中心和 metric 复现）；② `ba_converged`（两分量 success=True、cost 下降、选中轨迹重投影 RMS 下降、全部深度正、gauge 保持）；③ `center_improved`（整体 abs median 与 abs RMS 均降 ≥20%，**或** 至少一个 GT 场景 rel/abs median 降 ≥20% 且另一场景 rel median 比值 ≤1.25）；④ `metric_improved`（clusterness=100% 且 mAA 或 score 严格高于 EXP-034 基线 1.9231% / 3.7736%）。`positive` = ①②③④ 全满足；`partial` = ①②满足且有正改善但未全达；`overall_verdict` 在主方法 `BA_fixedR` 或次方法 `BA_jointR` 达到 positive 时为 positive（分别报告两方法 verdict） |

---

## 2. 坐标约定与 sanity 校验（全部通过）

- 全局位姿（world→camera）：`X_cam_i = R_i X_world + t_i = R_i (X_world - c_i)`，`c_i = -R_i^T t_i`，`t_i = -R_i c_i`（与 `third_party/metric.py` 一致）。
- 每图 `SIMPLE_PINHOLE` 内参：`x_norm=(u-cx)/f`，`y_norm=(v-cy)/f`；像素投影 `u_px=f*X_cam.x/X_cam.z+cx`、`v_px=f*X_cam.y/X_cam.z+cy`；归一化相机矩阵 `P_i=[R_i | -R_i c_i]`（与 `K_i [R_i | t_i]` 等价，因 `t_i=-R_i c_i`）。
- 规范无序对 `(a,b), a<b`：`R_ab=R_b R_a^T`、`t_ab=-R_b(c_b-c_a)`、`d_ab=-R_b^T t_ab || unit(c_b-c_a)`。

| 校验项 | 结果 | 判定 |
|---|---|---|
| 合成 h5 方向单测（同时含 `b.png→a.png` key1>key2 与 `a.png→b.png` 存储） | 规范化后 rows 与期望逐行一致 `[[0,2],[2,0],[3,1],[4,1],[5,0]]`；不交换列的错误版本得到不同 rows；边界合法 | ✅ |
| 合成 4 相机 / 200 点投影约定 | 像素齐次式 `K[R|t]X` vs 直接公式最大差 **2.27e-13 px**；位姿往返 `c=-R^T t ↔ t=-R c` 误差 **2.22e-16** | ✅ |
| 合成 DLT 三角化（4 视角） | 最大 3D 绝对误差 **2.33e-14**；最大重投影 **3.81e-13 px**；正深度 **200/200**；错误符号 `c→-c` 正深度 **0/200** | ✅ |
| 相似变换 gauge 单测（s=2.5 与旋转 Q，同时变换 `c,X,R`） | 投影最大差 **3.69e-13 px**（说明尺度/世界系相似变换为合法 gauge，BA 固定一坐标+root 中心有效） | ✅ |
| 合成 BA fixedR / jointR（4 相机 30 点 120 观测，0.3 px 噪声，初值中心 3.5% / 旋转 0.012 rad 扰动） | fixedR：success nfev 22，cost 9274.6→5.91，重投影 RMS 27.03→0.314 px，中心相对误差 12.4%→0.30%；jointR：success nfev 35，cost 9295.0→5.65，RMS 27.05→0.307 px，非根旋转中位误差 0.744°→0.104°，中心相对误差 12.4%→0.92%；两者解析雅可比方向校验通过（2.87e-9 / 8.33e-10） | ✅ |
| 实测初态解析稀疏雅可比方向有限差分检查（comp0/comp1 × fixedR/jointR） | 最大相对误差 **2.76e-9 / 3.96e-9 / 3.45e-9 / 3.53e-9**（阈值 1e-4） | ✅ |
| EXP-033 RA 复现 | 重算中位全局旋转误差 **1.48100°** vs 存档 1.48100°（差 **0.00000°**）；root-gauge 旋转最大绝对差 **4.96e-10**（21 图） | ✅ |
| EXP-034 基线复现 | 非线性 TA 中心最大绝对差 **4.96e-10**（19 图）；场景映射一致；中心误差与 metric（3.7736% / 1.9231% / 100.00%，A=1/52）逐项一致；基线提交 CSV 与 `EXP-034_submission.csv` sha256 完全相同 | ✅ |

---

## 3. 数据、K、匹配方向与 EXP-033/034 复用

- ETs 数据（只读）：22 图（another_ET 10 / ET 9 / outliers 3）、89,943 keypoints、157 个存储配对（125 个 `key1>key2`，占 79.6%）、68,914 raw matches；raw matches 索引/边界校验 `all_indices_in_range=True`、0 重复行、keypoints 全在图像边界内。sha256：keypoints `a5b3f9aca75e…`、matches `022876f4ae21…`（与 EXP-033/034 一致）。
- 相机内参 K：ETs primary `recon_pinhole`（`work/featureout/ETs/colmap_rec_aliked/0/cameras.bin`，合法性门槛 + 回退 DB prior，**21 张主来源 + 1 张回退**；全部 `SIMPLE_PINHOLE`，`k=0`，`f∈[167.58, 773.18] px`，`all_legal=True`），与 EXP-033/034 一致。来源循环性（该重建使用同一批 matches 的 COLMAP pinhole BA）与 EXP-033/034 相同，报告保留说明。
- Stage A/B 复用：只读导入 EXP-033/034 脚本（`sys.dont_write_bytecode=True`，未改脚本/未写 `__pycache__`），按 EXP-033 主配置重跑 Stage A（157 对、0 退化、96 条可靠边）与 Stage B RA（中位 1.4810°）。Stage C 边过滤 `post-RA residual <5°`：96→**57** 边（GT 仅评估：同场景 56、跨场景 0、离群 1）；2-core 后得到两个纯场景分量：`comp0/cluster0` = another_ET **10 节点 / 31 边**（root `another_et_another_et002.png`；剪掉 `outliers_out_et003.png`），`comp1/cluster1` = ET **9 节点 / 25 边**（root `et_et001.png`）。19 图恢复中心，3 张离群图（`out_et001/002/003`）无中心 → 提交 `outliers` + NaN，clusterness=100%。
- EXP-034 非线性 TA 中心作为 baseline 初值：重跑 linear+nonlinear TA 与存档中心差 ≤4.96e-10，整体 rel median 3.7497%、rel RMS 6.2389%，abs median 0.1640 m、abs RMS 0.2553 m；metric 3.7736% / 1.9231% / 100.00%。后续所有 BA 结果均在同一根 gauge 下与初值对比，评估时逐场景 Umeyama 对齐（去相似 gauge）。

---

## 4. 多视图轨迹构建、DLT 三角化与 BA 采样

规则：仅使用两个 2-core 分量的 active edges（56 条）；raw matches 已按规范方向交换列；边按 `(-nvalid, a, b)` 降序处理，行保持 h5 存储顺序；关键点观测 `(image, kp_idx)` 做贪心 union-find：两 track 镜像集合不相交才合并；已同根忽略；若镜像集合重叠则记为冲突并丢弃该匹配。轨迹按观测元组字典序确定性编号；至少 2 个观测（因冲突规则，每 track 每图至多 1 个关键点）。

| 统计项 | comp0 / cluster0（another_ET 10 图） | comp1 / cluster1（ET 9 图） | 合计 |
|---|---:|---:|---:|
| 节点 / 边 | 10 / 31 | 9 / 25 | 19 / 56 |
| raw match 行处理数 | 31,527 | 25,668 | 57,195 |
| 唯一关键点观测 | 26,093 | 24,599 | 50,692 |
| 合并 / 已同根 / **冲突丢弃** | 17,386 / 7,317 / **6,824** | 16,548 / 5,986 / **3,134** | 33,934 / 13,303 / **9,958** |
| 长度=1 / tracks≥2 | 1,033 / **7,674** | 744 / **7,307** | 1,777 / **14,981** |
| 轨迹长度分布（≥2；len2/3/4/5/6/7/8/9/10） | 3349/1815/1046/702/375/205/115/52/15 | 2697/1987/1625/485/211/161/87/54/0 | — |
| DLT 拒绝：深度≤0 / RMS≥20px / 视差<2° / SVD | 38 / 336 / 1,073 / 0 | 0 / 917 / 0 / 0 | 38 / 1,253 / 1,073 / 0 |
| **有效 3D 点**（len≥2）/ 其中多视图 len≥3 | **6,227** / 3,733 | **6,390** / 3,696 | **12,617** / 7,429 |
| 有效点观测重投影中位/均值/p90/max（px） | 2.42 / 4.01 / 8.93 / 38.53（n=20,469） | 3.36 / 5.30 / 12.88 / 43.65（n=19,167） | — |
| 有效点视差中位 / min_depth 中位 | 18.88° / 1.274 | 12.06° / 2.363 | — |
| **BA 采样轨迹**（全部 len≥3） | **2,000**（长度 4–9；obs 10,097） | **2,000**（长度 3–9；obs 8,691） | **4,000 / 18,788 obs** |
| 采样轨迹视差中位 / track RMS 中位（px） | 29.55° / 3.522 | 23.90° / 6.467 | — |

- 两分量有效多视图轨迹 3,733 / 3,696 均超过 2,000 上限，故 cap 绑定：每分量选中最长/高视差/低重投影误差的前 2,000 条多视图轨迹（确定性排序，无随机性）；未选中/被拒轨迹仍保留统计但未参与 BA。
- 轨迹关联复杂度/限制：仅使用可靠边上的 raw matches（未按 E inlier mask 二次过滤）；冲突规则为贪心确定性，像素级 outlier 由三角化门限与 BA 的 soft_l1 鲁棒损失进一步降权；无跨分量/跨场景轨迹（EXP-034 已确认两分量在可靠边过滤后完全分离）。

---

## 5. 轻量 Bundle Adjustment 设计与收敛结果

### 5.1 模型、残差与 gauge

- 每分量独立优化；观测为选中多视图轨迹的像素关键点（共 4,000 tracks、18,788 obs）。
- **BA_fixedR（主）**：变量 = 各非 root 自由相机中心坐标（root 固定 0 + gauge 相机最大绝对值坐标固定于初值；每分量 3(n−1)−1 = 26 / 23 个中心参数）+ 全部 3D 点（6000 参数）→ 总参数 **6,026 / 6,023**。`X_cam=R_i(X_p−c_i)`，残差为像素重投影误差（`f_i*X_cam.x/max(z,1e-4)+cx_i−u_obs` 与 y 分量）；RA 旋转固定。
- **BA_jointR（次）**：以 BA_fixedR 解为初值；额外优化非根相机旋转（左扰动 `R_i=exp([δ_i]_×)R_i^0`，root 旋转固定，3(n−1)=27 / 24 参数）→ 总参数 **6,053 / 6,047**；旋转 gauge 由 root 固定，平移/尺度 gauge 同上。
- 目标：`soft_l1`，`f_scale=4.0 px`（与 EXP-033 E 阈值同量级），`trf`，`x_scale='jac'`，`max_nfev=50`，`xtol=ftol=gtol=1e-7`；解析稀疏 CSR 雅可比（点/中心/旋转块，旋转块用 SO(3) 左雅可比 `J_l(δ)`），与 SciPy cost 完全一致（`cost_vs_scipy_abs_diff=0.0`）。两分量 gauge 值：comp0 `another_et_another_et010.png` x 坐标 = −1.3414183405984312；comp1 `et_et008.png` x 坐标 = 1.4563602011549963；优化前后 gauge 误差、root 中心误差、root 旋转变化均为 **0.0**。

### 5.2 优化与重投影误差（选中轨迹）

| 分量 / 方法 | npts / nobs / nparams | success / status / nfev(njev) | 鲁棒 cost（初→末） | 观测重投影中位 / RMS / p90 前→后（px） | 轨迹 RMS 中位 / RMS 前→后（px） | min depth 前→后 | 中心位移 RMS / max（root gauge） | 非根旋转变化中位 / p90 / max（°） | 优化耗时 |
|---|---|---|---:|---|---:|---|---:|---|---:|
| comp0 BA_fixedR | 2000 / 10097 / 6026 | True / 2 / 27 (23) | 145,916.33→23,304.22 | 3.182→0.988 / 8.481→2.731 / 14.254→3.323 | 3.522→1.206 / 7.914→2.854 | 0.5252→0.6376 | 0.0622 / 0.1195 | — | 0.374 s |
| comp1 BA_fixedR | 2000 / 8691 / 6023 | True / 2 / 33 (30) | 198,338.67→27,905.68 | 5.504→1.503 / 10.078→3.348 / 18.113→4.116 | 6.467→1.709 / 9.864→3.242 | 0.9732→0.9739 | 0.0528 / 0.1328 | — | 0.291 s |
| comp0 BA_jointR | 2000 / 10097 / 6053 | True / 2 / 17 (14) | 23,304.22→8,617.35 | 0.988→0.612 / 2.731→1.772 / 3.323→1.618 | 1.206→0.724 / 2.854→1.777 | 0.6376→0.6634 | 0.1000 / 0.2673（vs fixedR） | 0.861 / 3.686 / 8.486 | 0.575 s |
| comp1 BA_jointR | 2000 / 8691 / 6047 | True / 2 / 23 (22) | 27,905.68→11,506.09 | 1.503→0.532 / 3.348→2.518 / 4.116→1.682 | 1.709→0.618 / 3.242→2.421 | 0.9739→1.0097 | 0.0446 / 0.0674（vs fixedR） | 1.990 / 2.736 / 2.822 | 0.515 s |

- 两方法均 `ftol` 收敛（status=2，未触及 max_nfev=50），全部选中观测深度>0（无退化/坍塌/负深度），所有中心/点有限；重投影误差与 cost 显著下降。
- 观测误差 <4 px 比例：fixedR comp0 6,197/10,097→9,307/10,097（92.2%），comp1 3,213/8,691→7,765/8,691（89.3%）；jointR comp0→9,968/10,097（98.7%），comp1→8,445/8,691（97.2%）。少数离群观测在 `soft_l1` 下保留较大残差（后验 obs max 45.9–60.0 px），符合鲁棒损失预期；无盲目调参/未通过删点刷分。
- BA_fixedR 中心位移 RMS 0.053–0.062（相对归一化 RMS 半径 1 的 5–6%），Umeyama 对齐后残差位移 RMS 0.044–0.056，说明位移主要是实际形状调整而非 gauge 漂移；jointR 中心相对 fixedR 进一步移动 RMS 0.045–0.100，伴随非根旋转中位 0.86°/1.99° 修正。

---

## 6. 评估：相机中心误差、本地 metric 与对比

### 6.1 相机中心误差（逐 GT 场景 Umeyama 相似对齐，GT 仅评估）

| 场景 / 方法 | n | 场景 GT RMS (m) | 绝对误差 median / mean / p90 / max (m) | 绝对 RMS (m) | 相对 median | 相对 RMS |
|---|---:|---:|---|---:|---:|---:|
| **another_ET** 基线 TA（EXP-034） | 10/10 | 3.9249 | 0.1944 / 0.2412 / 0.4791 / 0.4820 | 0.2756 | **4.95%** | 7.02% |
| **another_ET** BA_fixedR | 10/10 | 3.9249 | 0.1250 / 0.1527 / 0.2770 / 0.4236 | 0.1875 | **3.18%**（ratio 0.643） | 4.78%（ratio 0.680） |
| **another_ET** BA_jointR | 10/10 | 3.9249 | **0.0280** / 0.0331 / 0.0581 / 0.0672 | **0.0385** | **0.71%**（ratio 0.144） | **0.98%**（ratio 0.140） |
| **ET** 基线 TA | 9/9 | 4.4077 | 0.1531 / 0.1848 / 0.3260 / 0.5382 | 0.2307 | **3.47%** | 5.23% |
| **ET** BA_fixedR | 9/9 | 4.4077 | 0.1396 / 0.1388 / 0.2225 / 0.2413 | 0.1513 | **3.17%**（ratio 0.912） | 3.43%（ratio 0.656） |
| **ET** BA_jointR | 9/9 | 4.4077 | **0.0355** / 0.0515 / 0.0900 / 0.0981 | **0.0587** | **0.81%**（ratio 0.232） | **1.33%**（ratio 0.254） |
| **整体 19 图** 基线 TA | 19 | — | 0.1640 / 0.2145 / 0.4795 / 0.5382 | 0.2553 | **3.75%** | 6.24% |
| **整体 19 图** BA_fixedR | 19 | — | 0.1279 / 0.1461 / 0.2452 / 0.4236 | 0.1713 | **3.17%** | 4.19% |
| **整体 19 图** BA_jointR | 19 | — | **0.0306** / 0.0418 / 0.0799 / 0.0981 | **0.0491** | **0.78%** | **1.16%** |

- 相对 EXP-034 非线性基线：BA_fixedR 整体 abs median **−21.98%**、abs RMS **−32.91%**、rel median −15.56%、rel RMS −32.78%；BA_jointR 整体 abs median **−81.32%**、abs RMS **−80.76%**、rel median −79.18%、rel RMS −81.40%。两方法下两场景均无恶化（最大 rel median ratio 0.912 ≤1.25）。
- 逐图相对误差（基线→fixedR→jointR，节选）：基线最差 `another_et007/009` 12.28%/12.20%、`et003` 12.21%；fixedR 最差 `another_et010` 10.79%、`another_et009` 6.64%、`et004` 5.47%；jointR 最差 `et007` 2.23%、`et008` 2.00%、`et003` 1.77%，其余 0.26%–1.71%。

### 6.2 本地 metric（ETs-only `third_party/metric.py::score`，临时过滤 GT/threshold 后清理）

提交文件：`EXP-035_submission.csv`（BA_fixedR 主结果）、`EXP-035_submission_jointR.csv`（BA_jointR 次结果）、`EXP-035_submission_baseline.csv`（重算基线；与 EXP-034 提交 hash 一致）。均为 GT-free 标签 `cluster0`（10 图）/`cluster1`（9 图）/`outliers`（3 图 NaN）；19 行有效位姿，`max|c-(-R^T t)|` 分别为 1.11e-15 / 4.44e-16 / 8.88e-16；metric.score 与显式分解交叉校验一致（diff 0.0）。

| 方法 | score | mAA | clusterness | A / mAA 分母 | ET Horn mAA | another_ET Horn mAA | 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| EXP-033 Stage C 线性谱 | 0.00% | 0.00% | — | 0/52 | 0 | 0 | 参考（EXP-034 复现） |
| **EXP-034 非线性 TA 基线（本次重算）** | **3.7736%** | **1.9231%** | **100.00%** | 1 / 52 | 4.17% | 0.00% | ET 0.04 m 阈值 4 张命中（A=1）；Umeyama 全局对齐全阈值 0 命中 |
| **EXP-035 BA_fixedR（主）** | **10.9091%** | **5.7692%** | **100.00%** | 3 / 52 | 0.00% | 10.71% | another_ET Horn hits `[0,1,3,3,4,5]`→beyond 3（0.02/0.04 m）；ET hits `[1,3,3,3,3,3]`→0；Umeyama 命中仅 another_ET 0.04 m 1 张 |
| **EXP-035 BA_jointR（次）** | **34.9206%** | **21.1538%** | **100.00%** | 11 / 52 | 12.50% | 28.57% | ET hits `[1,3,3,3,4,5]`→beyond 3（0.02:1、0.04:2）；another_ET hits `[3,3,3,4,6,7]`→beyond 8（0.01:1、0.02:3、0.04:4）；Umeyama 全局对齐 also 命中：another_ET 0.02 m 4/10、0.04 m 6/10；ET 0.04 m 5/9 |
| COLMAP pinhole 基线（EXP-001，参考） | 42.42% | 26.92% | 100.00% | — | — | — | 历史参考，未重跑 |
| simple-radial（EXP-023 均值，参考） | 61.94% | 44.87% | 100.00% | — | — | — | 历史参考，未重跑 |

- 指标口径：metric.py `skip_top_thresholds=2`、`to_dec=3`，阈值序列 `[0.002,0.005,0.008,0.01,0.02,0.04]`；每 GT 场景取 n_common 最大（再 mAA）用户场景；mAA 只统计跳过前两阈值后每阈值超出 3 张的命中；`harmonic` 融合 score 与 clusterness。两 BA 结果均保持 clusterness 100%。
- 与基线/COLMAP 对比：BA_fixedR metric 提升至基线约 2.9×（score）/3.0×（mAA），但 ET 场景 Horn 命中反而从 1 降为 0（another_ET 贡献 3 个 hit）；BA_jointR 将 score 提升至基线约 9.3×、mAA 约 11.0×，且首次在逐场景 Umeyama 全相机对齐下实现 0.02/0.04 m 多张命中（another_ET 4/10→0.02 m、6/10→0.04 m；ET 5/9→0.04 m）。相对 COLMAP pinhole 参考，BA_jointR 仍差 score 7.5 pp、mAA 5.8 pp（约达到 82% / 79%），更远低于 simple-radial 参考；阈值 0.002–0.01 m 在全局对齐下仍 0 命中（Horn 最佳三点子集对齐才有少量命中）。

---

## 7. 诊断、瓶颈与失败/限制分析

- **隐含中心方向误差（GT eval only）**（56 条分量边，用各方法中心 `unit(c_b−c_a)` 经逐场景 RA/method Kabsch 齐次对齐后与 GT 方向比较）：

| 方法 | 整体中位 / mean / p90 / max（°） | another_ET 中位（°） | ET 中位（°） |
|---|---:|---:|---:|
| 基线 TA | 1.583 / 1.946 / 4.149 / 5.447 | 1.502 | 1.690 |
| BA_fixedR | 1.583 / 2.012 / 4.452 / 7.580 | **1.117** | **2.209（变差）** |
| BA_jointR | **0.611 / 0.866 / 1.751 / 5.041** | **0.465** | **0.774** |

- **联合旋转误差（GT eval only）**：基线 RA 逐场景 Kabsch 对齐全局旋转误差中位 1.481°（another_ET 1.275°，ET 1.889°）；BA_jointR 后降为整体中位 **0.304°**（mean 0.338°，p90 0.465°，max 0.809°；another_ET 0.240°，ET 0.411°），非根旋转相对 RA 改动中位 0.86°/1.99°（最大 8.49°/2.82°），root 旋转固定不变。说明 RA 的 ~1.5° 旋转误差确实存在且被多视图像素残差联合优化纠正到 ~0.3°。
- **为什么 BA_fixedR 只是中等改善且 ET 方向/Horn 命中变差**：固定 RA 旋转时，BA 只能通过调整中心形状与 3D 点来吸收约 1.5° 的旋转误差；像素重投影误差显著下降（RMS 8–10→2.7–3.3 px），但这部分下降包含“用中心形变补偿旋转偏差”的分量。诊断证实 fixedR 对 another_ET 隐含方向误差 1.50°→1.12°（改善，匹配 metric 提升），但 ET 1.69°→2.21°（变差，ET Horn mAA 4.17%→0%）。因此固定旋转 BA 的中心/m metric 增益有限，不能作为最终精度上限。
- **BA_jointR 大幅改善的原因**：多视图轨迹（平均 4.4–5.0 视角、视差中位 24–30°）与 18,788 个像素观测给旋转和中心提供强耦合约束；联合优化同时消除 RA 旋转误差与 TA 中心误差，使全局旋转 0.304°、中心整体 rel median 0.78%、隐含方向 0.61°；重投影仍剩 ~1.8–2.4 px 轨迹 RMS，符合观测噪声/少量 residual outliers/固定 f 的 pinhole 模型误差。
- **剩余误差与落后 COLMAP 的原因/局限**：
  1. 轻量采样限制：每分量仅取 2,000 条最长多视图轨迹（共 4,000/18,788 obs），而有效点共 12,617（多视图 7,429）；更多轨迹/更多观测或直接全量局部 BA 可能进一步降低 0.78% / 0.031 m 误差，逼近 0.002–0.01 m 严格阈值。
  2. 相机模型仅 `SIMPLE_PINHOLE`（f 固定/逐图 K 来自 COLMAP pinhole 重建），未用 `SIMPLE_RADIAL` 畸变参数；EXP-023/025 已显示 radial 在 ETs 上可显著提分，联合 BA 若加入径向 k 可能继续提升。
  3. 仅使用可靠边上的 raw matches 与冲突感知贪心轨迹，丢弃了 9,958 个冲突匹配；未对 E inlier mask 精确建模，也未纳入被 Stage C 过滤掉的边（两分量外无可靠跨场景边，场景分离正确但未恢复 3 个 GT 离群图，它们无 GT 有效位姿，对 metric 分母无贡献）。
  4. 鲁棒 loss 固定 `soft_l1` f_scale=4 px；后验仍有少量大残差观测（<4 px 比例 97–99%，少数 >20 px）；未做二次 outlier 剔除/重加权或更长迭代（max_nfev=50 已收敛，nfev 17–33）。
  5. metric 阈值极严（0.002–0.01 m 约为 4 m 场景 RMS 的 0.05%–0.25%）：即使 jointR 中心 abs median 0.031 m、max 0.098 m，全局对齐下仍只有 0.02/0.04 m 阈值部分命中，score 34.92%/mAA 21.15% 低于 COLMAP 42.42%/26.92%。Horn 逐阈值最佳三点对齐会带来额外命中（0.002–0.01 m），解读时应区分全场景对齐与三点子集对齐。
  6. 仍为每个分量独立 BA（分量间无可靠边/无共同场景关联），无跨分量尺度统一（metric 逐场景对齐本身允许相似变换，所以不影响本任务；若未来合并场景需另处理）。
  7. K 循环性与 EXP-033/034 相同（recon pinhole 来自同批 matches 的 COLMAP 重建），未声称独立标定；GT 仅用于评估与诊断，所有选择/优化/标签均 GT-free。

---

## 8. 预注册判据核对

| 判据 | 预注册定义（摘要） | BA_fixedR（主） | BA_jointR（次） |
|---|---|---|---|
| sanity_and_reproduction | 方向/投影/合成 BA/解析雅可比 + RA 复现 + EXP-034 基线复现 | ✅ 全部通过（雅可比 max rel 3.96e-9；RA diff 0.00000°；基线 center diff 4.96e-10；metric 逐项一致） | ✅ 同左 |
| ba_converged | 两分量 success=True、cost≤初值、选中轨迹 RMS 下降、深度正、gauge 保持 | ✅ nfev 27/33、status=2；轨迹 RMS 7.91→2.85 / 9.86→3.24 px；gauge/root 误差 0 | ✅ nfev 17/23、status=2；轨迹 RMS 2.85→1.78 / 3.24→2.42 px；gauge/root 误差 0 |
| center_improved | 整体 abs median & RMS 降 ≥20%，或单场景 rel/abs median 降 ≥20% 且另一场景 ratio ≤1.25 | ✅ overall_sig=True（−22.0%/−32.9%）、scene_sig=True（another_ET −35.7%，ET ratio 0.912） | ✅ overall_sig=True（−81.3%/−80.8%）、scene_sig=True（两场景 −85.6%/−76.8%） |
| metric_improved | clusterness=100% 且 mAA 或 score > 基线 1.9231% / 3.7736% | ✅ 10.9091% / 5.7692% / 100%（A=3/52） | ✅ 34.9206% / 21.1538% / 100%（A=11/52） |
| **positive** | 以上四项全满足 | **positive（主）** | **positive（次）** |
| **overall_verdict** | primary 或 secondary positive | **positive**（两方法均达；须注明主方法增益中等、jointR 为主要提升来源） | — |

---

## 9. 资源、清理与完整性

| 项目 | 数值 |
|---|---|
| 环境 | Python 3.10.20、Windows-10-10.0.19045-SP0、numpy 2.2.6、cv2 4.13.0、scipy 1.15.3、h5py 3.12.1、psutil 7.2.2；`OMP/MKL/OPENBLAS/NUMEXPR=4`、`cv2.setNumThreads(4)`；CPU only（16 逻辑核宿主，单进程 4 线程限制） |
| 总 wall | **4.595 s**（UTC 10:33:12→10:33:16；脚本 started/finished UTC 记录） |
| 阶段耗时 | sanity 0.119 s；load data 0.041 s；Stage A 0.578 s；Stage B RA 0.084 s；baseline TA 0.028 s；baseline eval 0.065 s；tracks+triangulation 1.304 s；BA 合计 1.855 s（优化本身 fixedR 0.374+0.291 s、jointR 0.575+0.515 s）；evaluation 0.171 s；diagnostics 0.003 s；cleanup 0.000 s |
| CPU / 内存（psutil 0.1 s 采样，41 samples） | 进程 CPU 平均 **98.22%**（≈1 核）、峰值 **114.7%**；系统 CPU 平均 16.01%、峰值 29.8%；CPU user 4.234 s + sys 0.391 s；RSS 峰值 **139.12 MB**（均值 123.62 MB），峰值工作集 150.56 MB；无 GPU |
| 清理 | `EXP-035_tmp` 已删除不存在；清理 `gt_ETs.csv`、`th_ETs.csv` 2 文件共 **5,559 B**；方向单测合成 h5 即时删除；无大临时文件保留 |
| 完整性 | 受保护目标 150 文件（`work/featureout` 全部、`data` 全部、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION}.md`）前后 size/mtime_ns/sha256 全一致（added=[] removed=[] changed=[]）；额外只读目标（EXP-033 4 产物、EXP-034 8 产物、既有 `__pycache__` 3 文件）共 15 文件亦全一致，总 165 文件 `all_unchanged=True`；`EXPERIMENT_LOG.md` 脚本运行期间未改动（`experiment_log_untouched_by_script=True`），脚本结束后仅追加 EXP-035 一行 |
| 源数据哈希 | ETs keypoints `a5b3f9aca75e…`、matches `022876f4ae21…`（与 EXP-033/034 一致）；EXP-033 脚本 `732782ab…`、EXP-034 脚本 `e735629c…` 与记录一致 |

---

## 10. 异常、开发透明记录与局限

1. **最终干净单次运行**：上述所有结果来自 10:33:12–10:33:16 UTC 的单次完整运行（脚本运行前后 sha256 一致 `e7baa8af…`；预注册在运行开始落盘 `ba7f1eac…`）；未在查看真实数据结果后修改阈值/采样/判据，未做参数网格搜索。
2. **开发期（仅合成/代码调试，无真实 GT 调参）**：
   - 实现阶段在 `synthetic_ba_sanity` 发现 jointR 在 `max_nfev=40`、tol=1e-9 下因 lsmr 数值平台反复触发 cap（cost 已从 9,295 降至 5.65、重投影 RMS 0.31 px，但 `success=False`）；据此在预注册/最终运行前将固定优化预算定为 `max_nfev=50`、`xtol=ftol=gtol=1e-7`（仍在任务要求的 20–50 内），并完善合成 jointR 单测初值/判据（要求相对自身扰动初值改善）。最终真实运行两方法均 status=2 收敛，nfev 17–33，不依赖 cap 截断。
   - 修复了 `BAModel.initial_x` 自由中心坐标映射错误（自由变量按 row-major 顺序赋值，而非按 `Cflat[:nfree]` 错误索引）、对比日志 `log(..., end=...)` 调用错误、基线评估复现容差过紧等纯实现问题；均经合成单测与代码审阅修正，未使用 GT 结果调参。
   - 解析稀疏雅可比的解析导数（含 jointR 左雅可比 `J_l(δ)`）在合成 BA 与真实初值状态下均做有限差分方向校验（最大相对误差 3.96e-9），并交叉核对 scipy cost（差值 0.0）。
3. **局限与未做**：未提交 Kaggle；未改核心代码/源数据/受保护文件；未使用 GPU；未做全量轨迹 BA、未估计径向畸变/共享内参、未做二次 outlier 精剔、未做跨分量/多场景联合；主方法 fixedR 的 ET 场景 Horn mAA 归零、ET 隐含方向变差，说明固定旋转 BA 的偏差真实存在，结论中的大幅提升来自 `BA_jointR` 次要方法；metric 参考值（COLMAP pinhole / simple-radial）来自历史实验日志，本次未重跑对比 pipeline。

---

## 11. 产出文件与复现

产物（`work/experiments/`）：

- `EXP-035_triangulation_ba.py`（115,577 B；sha256 `e7baa8af82afc2f3031d58c063ec6a25a81c6a070661f7350aa537785748a0d3`）：完整可复现脚本（预注册、合成/实测 sanity、只读 EXP-033/034 复用、轨迹/三角化、BAModel 解析稀疏雅可比、基线复现、fixedR/jointR BA、评估/metric、诊断、资源/清理/完整性）。
- `EXP-035_preregistration.json`（8,868 B；sha256 `ba7f1eac0bc32148a90e594c2fded087cd93a48480095e11945ff52999c471b6`）：运行前落盘的假设/固定配置/判据。
- `EXP-035_results.json`（154,343 B；sha256 `96fc20dcab3ca7cc30f159193a08cf404cd9c2a998323b637af9bdf1e53889e1`）：结构化结果（meta/sanity/RA 复用/基线复现/轨迹三角化/BA 每分量/评估/metric/对比/诊断/判据/资源/清理/完整性）。
- `EXP-035_analysis.log`（13,382 B；sha256 `2d76a0ebf83d7d1328ca8bacb759fb71fd7c2d8fa1346b02fe4bccecbc9dff1e`）：完整运行日志。
- `EXP-035_tracks_summary.csv`（884 B；sha256 `7dc70f91d9170f9c04ba9d61a94bf0ba55b89c8233bf6ed80daeb2cf17abb0d5`）：两分量轨迹/三角化/BA 汇总表。
- `EXP-035_submission.csv`（3,796 B；sha256 `bac1272fac8f34613186eb4b64e7d8089bfb8ad97d45ee479cf7c7e3912bce90`）：BA_fixedR（预注册主方法）本地提交文件（19 有效 + 3 outliers NaN）。
- `EXP-035_submission_jointR.csv`（3,795 B；sha256 `fd63d2c021c87230c57faeee04b7f18100508c135a8ac6cd5d13a55b1a8a2a1e`）：BA_jointR（次要方法，指标最佳）本地提交文件。
- `EXP-035_submission_baseline.csv`（3,794 B；sha256 `1b2b70630d53e190fbe2c36042f00c1b94ce0d1bd4ec18ef45c8fcab779d0135`，与 EXP-034_submission.csv 相同）：EXP-034 非线性基线复现对照。
- `EXP-035_report.md`：本报告。
- `learning/experiments/EXPERIMENT_LOG.md`：脚本结束后追加 EXP-035 一行（状态“已完成，结果待讲解”）。

复现命令（项目根目录 PowerShell；纯 CPU 约 5 s）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& tools\run_env.ps1 -u work\experiments\EXP-035_triangulation_ba.py
```

---

## 12. 一句话结论

在 EXP-033 RA（1.481°）与 EXP-034 非线性 TA（整体 rel median 3.75%）基础上，仅用可靠 2-core 分量内 56 条边的冲突感知多视图轨迹与 DLT 三角化（12,617 有效 3D 点、每分量 2,000 条多视图轨迹），sparse `soft_l1` 鲁棒 BA 显著降低重投影误差并达成预注册正判据：固定旋转 `BA_fixedR` 将整体中心 rel median 3.75%→3.17%、metric 3.77%/1.92%/100%→10.91%/5.77%/100%；联合旋转 `BA_jointR` 进一步把整体中心 rel median 降至 **0.78%**（abs median 0.1640→0.0306 m，−81.3%）、全局旋转误差 1.481°→**0.304°**、metric 提升至 **34.92% / 21.15% / 100%**（A=11/52），大幅超越 EXP-034 并接近但仍低于 COLMAP pinhole 参考 42.42% / 26.92% / 100%；主方法 fixedR 受固定 RA 旋转误差偏差限制（ET 场景变差），大幅增益来自联合旋转优化。
