# EXP-036 报告：自实现 Global SfM/BA 引入 SIMPLE_RADIAL 径向畸变相机模型（ETs，EXP-035 基线上的 radial BA）

- 状态：**已完成，结果待讲解**
- 预注册：`work/experiments/EXP-036_preregistration.json`（任何真实数据计算前落盘；sha256 `4a5b04f2c9c7089b9f29f622e9524bf8727fddf31f735d71c6f1a1847e6540f8`）
- 最终干净运行（UTC）：2026-12-22T11:28:51Z → 2026-12-22T11:29:04Z；主脚本 wall **13.25 s**（纯 CPU；`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`cv2.setNumThreads(4)`；无 GPU；无 Kaggle 提交；未改核心代码/源数据/受保护文件）
- 核心结论：
  1. **SIMPLE_RADIAL 公式/符号与实现校验全部通过**：`pycolmap 3.11.1` 的 `Camera(model='SIMPLE_RADIAL')` 参数顺序为 `(f, cx, cy, k)`，`img_from_cam` 在 9 组合成/ETs 实际相机配置（k∈[-0.5,+0.5]）上与我们的前向公式 `x=X/Z, y=Y/Z, r²=x²+y², x_d=x(1+k r²), y_d=y(1+k r²), u=f x_d+cx, v=f y_d+cy` 最大差 **5.68e-14 px**；`cam_from_img` 与 `cv2.undistortPointsIter(100 iters)` 最大归一化差 **7.77e-16**；往返 3.21e-12。`RadialBAModel(k=0)` 与 EXP-035 `BAModel` 残差差 5.68e-14、雅可比差 1.14e-13。解析稀疏雅可比（含 k/f 列）在合成与全部真实初态上方向有限差分最大相对误差 **≤4.52e-9**（阈值 1e-4）。
  2. **基线复现完全一致**：EXP-033 RA（中位 1.4810°、差 0.00000°、root-gauge dR 4.96e-10）、EXP-034 非线性 TA（中心最大差 4.96e-10、基线 metric 3.7736%/1.9231%/100%）、EXP-035 轨迹/三角化（有效点 6,227/6,390；采样 2,000/2,000、obs 10,097/8,691）与 pinhole `BA_fixedR`/`BA_jointR`（cost/nfev 完全一致，中心/旋转与存档舍入值差 ≤4.95e-10，metric **34.9206% / 21.1538% / 100%**、A=11/52）逐项复现；对应提交 CSV 与 EXP-035 存档 sha256 完全相同。
  3. **主实验（径向 BA 主方案：jointR + per-image k，f/cx/cy 固定，从 pinhole jointR 热启动，k 初值 0，|k|≤1，`max_nfev=50` 与 EXP-035 同预算）**：两分量均 `status=0`（触及 50 次迭代上限，`success=False`），但 cost 均下降（8617.35→8582.50 / 11506.09→11092.23），观测重投影中位/RMS **0.612→0.611 / 1.772→1.770 px**（comp0）与 **0.532→0.469 / 2.518→2.492 px**（comp1，ET 场景中位 −11.8%），track RMS 1.777→1.775 / 2.421→2.396 px；全部深度正、gauge/root 误差 0、k 无碰界（comp0 k∈[-0.011,+0.014]，comp1 k∈[-0.095,-0.067]、均约 −0.08）。中心误差：整体 abs median 0.0306→**0.0329 m**（−7.36% 改善为负，变差）、abs RMS 0.0491→**0.0464 m**（+5.50%）、rel median 0.781%→**0.746%**（+4.40%）、rel RMS 1.160%→**1.096%**（+5.53%）；ET 场景 abs median 0.0355→0.0383（变差 8.0%），another_ET 0.0280→0.0282（−0.5%）；全局旋转误差中位 0.304°→0.308°，边世界方向误差中位 0.611°→0.713°。ETs-only metric：**score 40.0000% / mAA 25.0000% / clusterness 100%**（A=13/52），相对 pinhole jointR **+5.0794 pp score / +3.8462 pp mAA / 0 pp clusterness**；但仍略低于 COLMAP pinhole 参考 42.42%/26.92%（score 40.00% < 42.42%、mAA 25.00% < 26.92%），远低于 COLMAP simple-radial 61.94%/44.87%。
  4. **次方法（sensitivity）**：shared k（每分量 1 个 k）metric **42.4242% / 26.9231% / 100%**（A=14/52，+7.50/+5.77 pp；comp0 18 次收敛，comp1 触 cap），整体 abs median 0.0349（变差 14.0%）、abs RMS 0.0478（+2.6%）、rel RMS 1.133%（+2.4%）；per-image k+f（f=f0(1+df)，|df|≤0.5，f_ratio 0.983–1.004）metric **44.7761% / 28.8462% / 100%**（A=15/52，+9.86/+7.69 pp），abs median 0.0351（变差 14.7%）、abs RMS **0.0416**（+15.3%，全部方案最佳）、rel RMS **0.995%**（+14.3%）；冷启动（从 pinhole fixedR）per-image k metric 同为 44.7761%/28.8462%/100%（A=15/52），但 ET 场景 abs median 0.0457（变差 28.6%，超 1.25 场景 guard）。4 个径向变体的中心误差均未同时满足预注册 `center_improved`，且 8 个径向分量运行中 7 个触 `max_nfev=50`（仅 shared comp0 18 次收敛），因此 **预注册 `ba_converged=False`、`center_improved=False`、`metric_improved=True` → 主方案 verdict = negative（未达正判据）**，overall_verdict = **negative**（不调阈值/不刷结果）。
  5. **事后（post-hoc，非预注册、不改变上述结论）收敛诊断**：把预算放宽到 `max_nfev=400`（loss/f_scale/tol/x_scale/bounds/初值/轨迹完全不变）后，主方案两分量分别在 **75 / 203 次**迭代达到 `success=True (status=2)`、cost 8582.43 / 11075.22，metric **仍为 40.0000% / 25.0000% / 100%**（A=13/52），中心 abs median 0.0335（仍比 pinhole jointR 差 9.3%）、abs RMS 0.0472（+3.9%）、rel median 0.761%（+2.5%）、rel RMS 1.114%（+4.0%）→ 说明 50 次 cap 只影响收敛标志，不改变“径向 k 提升 metric、但不提升中心 median”的结论；secondary shared k 在 18/286 次收敛后 metric 仍 42.4242%/26.9231%（中心更差）；secondary f+k 在 comp0 143 次收敛、comp1 400 次仍未收敛（status=0，cost 10894.37 仍缓降）时 metric 升至 **49.2754% / 32.6923% / 100%**（A=17/52），中心 abs median 0.0296（+3.4%）、abs RMS **0.0404**（+17.7%）、rel median **0.673%**（+13.8%）、rel RMS **0.968%**（+16.6%），超过 COLMAP pinhole 的 metric（42.42%/26.92%）但仍低于 COLMAP simple-radial（61.94%/44.87%）。该结果仅作诊断/后续假设，不替换预注册 verdict。
  6. **资源/完整性**：主脚本总 wall 13.25 s（sanity 0.19、load 0.04、Stage A 0.57、RA 0.08、TA 0.03、轨迹+三角化 1.26、pinhole BA 1.82、径向 BA 4 变体合计 8.27、评估 0.66 s）；进程 CPU 均值 99.15%/峰值 116.4%，RSS 峰值 173.94 MB；清理 `EXP-036_tmp` 2 文件 5,559 B；150 个受保护文件 + 24 个额外只读目标（EXP-033/034/035 产物与 `__pycache__`）共 174 文件前后 size/mtime_ns/sha256 全一致；`EXPERIMENT_LOG.md` 脚本运行期间未改动，运行后仅追加 EXP-036 一行。事后诊断另行耗时 24.5 s、独立清理临时文件。

---

## 1. 预注册假设、预测与 GT 使用边界

预注册固定内容在真实数据计算前写入 `EXP-036_preregistration.json` 并存入结果 JSON `meta.pre_registration`。本次严格沿用 EXP-035 的轨迹、采样、观测、loss/scale/迭代预算与评估协议，只把投影模型/参数从 pinhole 扩展为 SIMPLE_RADIAL：

| 项 | 预注册值 / 规则 |
|---|---|
| **H1（公式/实现）** | COLMAP SIMPLE_RADIAL：`x=X/Z, y=Y/Z, r²=x²+y², x_d=x(1+k r²), y_d=y(1+k r²), u=f x_d+cx, v=f y_d+cy`，k=0 退化为 SIMPLE_PINHOLE。预注册预测：与 `pycolmap.Camera(model='SIMPLE_RADIAL').img_from_cam` 差 <1e-9 px，解析雅可比（含 k/f）FD 相对误差 <1e-4 |
| **H2（重投影/几何）** | EXP-035 pinhole jointR 还剩观测中位 0.61/0.53 px、track RMS 1.78/2.42 px；真实照片中可能含系统性径向畸变。加 per-image k（|k|≤1，f/cx/cy 固定）与中心/非根旋转/3D 点联合优化应收敛并降低重投影，k 可能落在合理范围（EXP-025 COLMAP radial BA 在 ETs 得 k≈−0.19..+0.02）；因 k 与焦距/位姿/深度耦合，中心误差（基线 rel median 0.78%/RMS 1.16%）可能改善也可能权衡，不预设一定改善 |
| **H3（metric）** | 若径向 k 消除畸变导致的中心/旋转偏差，中心误差下降且 ETs-only metric（基线 34.9206%/21.1538%/100%，A=11/52）可提升（mAA>21.15% 或 score>34.92%，clusterness 保持 100%）；COLMAP simple-radial 61.94%/44.87% 使用全量匹配增量 SfM 与逐图 f+k，本轻量 2000-track 固定 f BA 未必达到 |
| 输入/内参 | ETs primary `recon_pinhole` K（`featureout/ETs/colmap_rec_aliked/0/cameras.bin`，合法性门槛 + DB prior 回退，与 EXP-033/034/035 完全相同）；19 张 BA 图全部来自 recon pinhole：per-image `f` 按分辨率/场景不同（another_ET 360×640：f 535.93–554.43、cx=180、cy=320；ET 480×640：f 716.88–727.96、cx=240、cy=320），`cx,cy` 全部为图像中心；SIMPLE_RADIAL 参数为 `(f_i, cx_i, cy_i, k_i)`，k_i 初值 0 |
| 轨迹/三角化/采样 | 与 EXP-035 完全一致：两个 2-core 分量（cluster0 another_ET 10 节点/31 边；cluster1 ET 9 节点/25 边）、冲突感知关键点轨迹（丢弃冲突 6,824/3,134）、DLT `P_i=[R_i|-R_i c_i^init]`、正深度/RMS<20 px/视差≥2°/len≥2、每分量确定性 2000 条多视图 tracks（10,097/8,691 obs） |
| 主方案 BA | **radial jointR per-image k**：初值=pinhole `BA_jointR` 解（C,X,R），所有 k_i=0；优化自由相机中心 + 非根旋转（左扰动，root 固定）+ 3D 点 + per-image k_i；f_i/cx_i/cy_i 固定；`|k|≤1.0` 无正则；loss=soft_l1 f_scale=4 px，trf，x_scale='jac'，max_nfev=50，xtol=ftol=gtol=1e-7；解析稀疏 CSR 雅可比；gauge 与 EXP-035 相同且所有方法共享（root 中心=0；gauge 相机=距 root 最远非根节点，其最大绝对值坐标固定于 TA 初值；root 旋转固定） |
| 次方案（对照/敏感性） | ① `radial_shared_k`：每分量共享 1 个 k（1 参数）；② `radial_per_image_fk`：per-image k 且 per-image f（f=f0(1+df)，df∈[-0.5,0.5]）；③ `radial_per_image_k_from_fixedR`：从 pinhole `BA_fixedR`（C,X + RA 旋转）冷启动 radial jointR per-image k，检查初值盆地 |
| bounds 依据 | `|k|≤1.0` 与 EXP-033 相机合法性阈值一致；ETs 非离群图归一化角点半径² 最大约 0.47（another_ET，f≈540）/0.31（ET，f≈722），故 |k|≤1 时角点径向尺度 `1+k r² ≥ 0.53 > 0`，映射不折叠、可逆 |
| GT 边界 | `data/train_labels.csv`、`data/train_thresholds.csv` 仅用于评估、metric 评分、类别统计与 eval-only 诊断；不参与公式校验、轨迹/三角化/采样、BA 变量/残差/loss/bounds/初值、场景标签或提交生成 |
| 正判据 | ① `sanity_reproduction`：方向单测 + pycolmap SIMPLE_RADIAL 公式/逆变换校验 + 合成 radial BA + pinhole 等价性 + 全部解析雅可比 FD 检查 + EXP-033 RA/EXP-034 TA+metric 复现 + EXP-035 轨迹/三角化计数精确复现 + pinhole `BA_fixedR`/`BA_jointR` 复现（costs/centers/rotations/metric ≤1e-6）；② `radial_ba_converged`：两分量 `success=True`、有限、cost_final≤cost_initial、obs RMS 与 track RMS 均下降、深度全正、gauge/root/root-rotation 误差 <1e-7/1e-9/1e-9、|k|≤1（f 若自由需在 [0.5,1.5]f0）、nfev≤max_nfev；③ `center_improved`（vs 复现的 pinhole `BA_jointR`）：整体 abs median 降 ≥10% 且 abs RMS 降 ≥10%，或至少一个 GT 场景 abs/rel median 降 ≥20% 且另一场景 rel median ratio ≤1.25；④ `metric_improved`：clusterness=100% 且 mAA > 21.1538%+1e-9 或 score > 34.9206%+1e-9。`positive`=①②③④ 全满足；`partial`=①②满足且有正改善但未全达；`negative`=其余。`overall_verdict` 仅由**主方案**（per-image k）决定；次方案同样报告指标/判据但不替换主 verdict |

---

## 2. 坐标约定、SIMPLE_RADIAL 公式校验与内参来源

### 2.1 位姿与投影约定（与 EXP-033/034/035 相同）

- 全局位姿（world→camera）：`X_cam_i = R_i X_world + t_i = R_i (X_world − c_i)`，`c_i = −R_i^T t_i`，`t_i = −R_i c_i`（与 `third_party/metric.py::read_csv` 一致）。
- SIMPLE_RADIAL（COLMAP 定义，**经 pycolmap 实测确认**，非凭印象）：
  `x = X_cam.x / Z, y = X_cam.y / Z, r² = x² + y², d = 1 + k r², x_d = x·d, y_d = y·d, u = f x_d + cx, v = f y_d + cy`；k=0 精确等于 SIMPLE_PINHOLE。注意 d 乘在**归一化坐标**上（前向成像/畸变公式），不是对像素/归一化坐标做逆去畸变；符号 k>0 使角点向外扩张、k<0 使角点向内收缩。`pycolmap.Camera.params_info = 'f, cx, cy, k'`，构造参数顺序即 `[f,cx,cy,k]`。

### 2.2 pycolmap 校验结果（`EXP-036_results.json.sanity.simple_radial_pycolmap_validation`）

校验点：8 个归一化齐次点（含 Z≠1 的 `[0.12,0.08,2.0]`，r² 最大约 0.34），对 9 组相机分别用 `pycolmap.Camera(model='SIMPLE_RADIAL', width, height, params=[f,cx,cy,k])` 调 `img_from_cam` 与自实现 numpy 公式比较；另对 2 组配置比较 `cam_from_img` 与 `cv2.undistortPointsIter`（100 次迭代、1e-12），并做前向-逆向往返检查。

| 校验 | 结果 | 判定 |
|---|---|---|
| 合成 640×480（f=600, cx=330, cy=235），k = −0.50 / −0.12 / 0 / +0.10 / +0.50 | max\|pycolmap − ours\| = 5.68e-14 / 5.68e-14 / 0 / 5.68e-14 / 2.84e-14 px | ✅ |
| ETs 实际配置 another_ET 360×640（f=543.19453, cx=180, cy=320），k = −0.10 / +0.10 | 2.84e-14 / 5.68e-14 px | ✅ |
| ETs 实际配置 ET 480×640（f=726.73093, cx=240, cy=320），k = −0.15 / +0.10 | 2.84e-14 / 5.68e-14 px | ✅ |
| 全部 9 组最大差 | **5.684e-14 px**（阈值 <1e-9） | ✅ |
| 逆向 `cam_from_img` vs `cv2.undistortPointsIter(100)`（k=−0.12 与 +0.10 两组，5 像素点含四角） | 最大归一化差 **7.77e-16**（阈值 <1e-6） | ✅ |
| `cam_from_img(img_from_cam(P))` 往返（k=−0.12，含齐次点） | 最大归一化差 **3.21e-12** | ✅ |
| 公式符号/参数顺序 | 与 `x_d=x(1+k r²)` 一致，k 符号方向经 ±0.5 验证无歧义 | ✅ |

### 2.3 合成 radial BA、模型等价性与解析雅可比校验

- **合成 radial BA**（5 相机围圆、36 个 3D 点、仅保留出图内且 ≥2 视角观测 → 33 点/137 obs；像素由 `pycolmap.Camera(SIMPLE_RADIAL).img_from_cam` 生成并加 0.2 px 噪声；k_gt=[−0.12,+0.08,−0.05,+0.15,−0.09]；圆心/点/非根旋转加扰，k 初值 0；jointR per-image k，f 固定，预算 50）：cost 18,422.64→2.418、reproj RMS 50.66→**0.188 px**（噪声底 0.2 px）、中心相对误差中位 2.51%→**0.405%**、非根旋转误差中位 1.042°→**0.282°**、k 绝对误差中位 0.090→**0.00549**（最大 0.00866）、深度全正、解析雅可比 max rel err **9.45e-10**；`success=False status=0 nfev=50`（该小型合成问题在 50 次到达噪声底但未触发 scipy ftol，详见 §9；`passed` 以噪声底/恢复指标判定，并如实记录 scipy flag）。✅
- **Pinhole 等价性**：`RadialBAModel(k_mode='none', f_mode='fixed')` vs EXP-035 `BAModel`（同合成 jointR 数据，92 参数）：`x0` 差 0.0、残差最大差 5.68e-14、雅可比最大差 1.14e-13、gauge 完全相同。✅
- **实测初态解析稀疏雅可比方向 FD 检查**（中心/点/旋转/k/f 单位方向 + 4 随机方向，eps=1e-6，阈值 1e-4）：

| 模型 / 分量 | 检查数 | max rel err | 判定 |
|---|---:|---:|---|
| pinhole BA_fixedR comp0 / comp1 | 7 / 7 | 2.76e-9 / 3.96e-9 | ✅ |
| pinhole BA_jointR comp0 / comp1 | 8 / 8 | 3.45e-9 / 3.53e-9 | ✅ |
| **radial per-image k** comp0 / comp1 | 9 / 9 | **4.30e-9 / 3.96e-9** | ✅ |
| radial shared k comp0 / comp1 | 9 / 9 | 4.07e-9 / 4.52e-9 | ✅ |
| radial per-image f+k comp0 / comp1 | 10 / 10 | 4.03e-9 / 4.35e-9 | ✅ |
| radial per-image k (from fixedR) comp0 / comp1 | 9 / 9 | 3.55e-9 / 4.21e-9 | ✅ |

### 2.4 内参来源与 ETs 多分辨率 inventory

19 张进入 BA 的图全部使用 recon pinhole 相机（无回退；回退仅影响离群图 `outliers_out_et001`，不进入 BA）。`f` 每图不同、`cx,cy` 均为图像中心：

| 分量 / 分辨率 | 图数 | `f` 范围 (px) | `cx, cy` | `f/(1.2·max(W,H))` | 角点最大 r² ≈ (半对角/f)² |
|---|---:|---|---|---|---:|
| comp0 / another_ET，360×640 | 10 | 535.93–554.43 | (180, 320) | 0.698–0.722 | 0.467 |
| comp1 / ET，480×640 | 9 | 716.88–727.96 | (240, 320) | 0.933–0.948 | 0.306 |

- k 初值 0，bounds |k|≤1；在此 r² 下 `1+k r²∈[0.53,1.47]`（comp0）/ `[0.69,1.31]`（comp1），全图可逆无折叠。完整逐图 K 见 `results.sanity.intrinsics_inventory_recon_pinhole`。

---

## 3. EXP-035 pinhole 基线复现（全部通过）

- **RA/TA 复现**：Stage A 157 对 0 退化、96 可靠边；Stage B RA 中位全局旋转误差 **1.4810°**（存档 1.4810°，差 0.00000°），root-gauge 旋转最大绝对差 4.96e-10（21 图）；Stage C 非线性 TA 中心与 EXP-034 存档最大差 **4.96e-10**（19 图），场景映射一致；基线 metric **3.7736% / 1.9231% / 100%**（与 EXP-034 存档逐项一致，center eval 复现通过；提交 `EXP-036_submission_baseline.csv` sha256 与 EXP-034 提交相同）。
- **轨迹/三角化复现**：comp0 raw rows 31,527、冲突丢弃 6,824、合并 17,386、tracks≥2 7,674、有效点 **6,227**（len≥3 3,733）、采样 2,000（obs **10,097**）；comp1 raw rows 25,668、冲突 3,134、合并 16,548、tracks≥2 7,307、有效点 **6,390**（len≥3 3,696）、采样 2,000（obs **8,691**）；length hist 与有效/采样计数全部与 EXP-035 存档逐项相等。
- **pinhole BA 复现**（E35 原 runner 直接调用）：

| 分量/方法 | nfev / status | cost 初→末（存档） | 观测 RMS 前→后 (px) | 轨迹 RMS 前→后 (px) | 与 EXP-035 存档中心/旋转最大差 | jac max rel err |
|---|---|---|---|---:|---|---:|
| comp0 BA_fixedR | 27 / 2 | 145,916.334→23,304.222（同） | 8.481→2.731 | 7.914→2.854 | 中心 4.96e-10 | 2.76e-9 |
| comp1 BA_fixedR | 33 / 2 | 198,338.672→27,905.681（同） | 10.078→3.348 | 9.864→3.242 | 中心 4.58e-10 | 3.96e-9 |
| comp0 BA_jointR | 17 / 2 | 23,304.222→8,617.349（同） | 2.731→1.772 | 2.854→1.777 | 中心 4.84e-10 / 旋转 4.83e-10 | 3.45e-9 |
| comp1 BA_jointR | 23 / 2 | 27,905.681→11,506.093（同） | 3.348→2.518 | 3.242→2.421 | 中心 4.95e-10 / 旋转 4.87e-10 | 3.53e-9 |

- **pinhole jointR 复现评估**：metric **34.9206% / 21.1538% / 100%**（A=11/52，与 EXP-035 存档完全一致），整体中心 abs median 0.0306 m、abs RMS 0.0491 m、rel median 0.781%、rel RMS 1.160%（与存档一致）；逐场景 abs median：another_ET 0.0280 m（rel median 0.714%、rel RMS 0.981%、Horn mAA 28.57%）、ET 0.0355 m（rel median 0.805%、rel RMS 1.332%、Horn mAA 12.50%）。提交 `EXP-036_submission_pinhole_jointR.csv` 与 `EXP-035_submission_jointR.csv` sha256 完全相同（`fd63d2c0…`），`EXP-036_submission_pinhole_fixedR.csv` 与 `EXP-035_submission.csv` 相同（`bac1272f…`）。

---

## 4. Radial BA 设计（SIMPLE_RADIAL 联合优化）

- **残差**：对每个选中轨迹观测 `(i,k)`（相机 i、3D 点 p、原始像素 (u_obs,v_obs)）：
  `X_cam = R_i (X_p − c_i)`（R_i = exp([δ_i]_×) R0_i，root δ=0；X_cam.z 数值下限 1e-4）；
  `x=X_cam.x/z, y=X_cam.y/z, r²=x²+y², d=1+k_i r²`；
  `u=f_i x d + cx_i, v=f_i y d + cy_i`（主方案 f_i 固定为 recon pinhole 值；f+k 变体 f_i=f0_i(1+df_i)）；
  `r = (u−u_obs, v−v_obs) ∈ R²`。
- **解析雅可比**：令 `a11=d+2k x², a12=2k xy, a22=d+2k y²`，
  `∂(u,v)/∂(x,y) = f[[a11,a12],[a12,a22]]`，`∂(x,y)/∂X_cam = (1/z)[[1,0,−x],[0,1,−y]]`，故 `Jp = f·M·(1/z)[[1,0,−x],[0,1,−y]]`（2×3）；
  `∂(u,v)/∂X_p = Jp R_i`，`∂/∂c_i = −Jp R_i`，`∂/∂δ_i = Jp·(−[w]_× J_l(δ_i))`；
  `∂(u,v)/∂k_i = (f x r², f y r²)`；`∂(u,v)/∂df_i = (f0_i x d, f0_i y d)`。稀疏 CSR 装配，经 FD 验证（§2.3）。
- **变量/参数**：主方案 comp0 6,063 参数（自由中心 26 + 点 6,000 + 非根旋转 27 + k 10），comp1 6,056（23+6,000+24+9）；shared k 为 6,054/6,048；f+k 为 6,073/6,065；冷启动同样 6,063/6,056。gauge 固定（root c=0、gauge 坐标固定于 TA 初值、root 旋转固定），与 pinhole 基线共享同一 gauge 定义。
- **优化器/约束**：`scipy.optimize.least_squares(method='trf', loss='soft_l1', f_scale=4.0, x_scale='jac', max_nfev=50, xtol=ftol=gtol=1e-7, bounds=(lb,ub))`；仅 k 施加 `[−1,1]` 盒约束（f+k 变体 df∈[−0.5,0.5]）；无正则项、无网格搜索、无 outlier 二次剔除。
- **初值**：主/shared/f+k 从 pinhole `BA_jointR` 解热启动（k=0），冷启动从 pinhole `BA_fixedR`（C,X）与 RA 旋转出发。

---

## 5. 优化收敛、重投影误差与参数结果（预注册 50 次预算）

### 5.1 各分量优化汇总

| 变体 / 分量 | npts / nobs / nparams | success / status / nfev(njev) | cost 初→末（scipy 差） | 观测中位 前→后 (px) | 观测 RMS 前→后 (px) | 轨迹 RMS 前→后 (px) | min depth 后 | k 范围 / max\|k\| / 碰界 | 相对初值中心位移 RMS / max | 非根旋转变化中位 / max (°) | 耗时 (s) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **pinhole jointR** comp0（基线） | 2000 / 10097 / 6053 | True / 2 / 17(14) | 23,304.222→8,617.349 (0) | 0.988→0.612 | 2.731→1.772 | 2.854→1.777 | 0.6634 | — | — | — | 0.56 |
| **pinhole jointR** comp1（基线） | 2000 / 8691 / 6047 | True / 2 / 23(22) | 27,905.681→11,506.093 (0) | 1.503→0.532 | 3.348→2.518 | 3.242→2.421 | 1.0097 | — | — | — | 0.51 |
| **radial per-image k（主）** comp0 | 2000 / 10097 / 6063 | **False / 0 / 50(50)** | 8,617.349→**8,582.496** (0) | 0.612→**0.611** | 1.772→**1.770** | 1.777→**1.775** | 0.6651 | [−0.0112,+0.0142] / 0.0142 / 0 | 0.0015 / 0.0024 | 0.024 / 0.088 | 1.01 |
| **radial per-image k（主）** comp1 | 2000 / 8691 / 6056 | **False / 0 / 50(50)** | 11,506.093→**11,092.234** (0) | 0.532→**0.469**（−11.8%） | 2.518→**2.492** | 2.421→**2.396** | 0.9985 | [−0.0952,−0.0669] / 0.0952 / 0 | 0.0052 / 0.0081 | 0.165 / 0.324 | 0.96 |
| radial shared k comp0 | 2000 / 10097 / 6054 | True / 2 / 18(18) | 8,617.349→8,608.756 (0) | 0.612→0.612 | 1.772→1.773 | 1.777→1.778 | 0.6638 | 共享 k=**+0.00543** / 0 | 0.0006 / 0.0012 | 0.027 / 0.052 | 0.32 |
| radial shared k comp1 | 2000 / 8691 / 6048 | **False / 0 / 50(50)** | 11,506.093→11,114.388 (0) | 0.532→0.474 | 2.518→2.494 | 2.421→2.398 | 0.9997 | 共享 k=**−0.07978** / 0 | 0.0060 / 0.0089 | 0.217 / 0.327 | 0.90 |
| radial per-image f+k comp0 | 2000 / 10097 / 6073 | **False / 0 / 50(50)** | 8,617.349→8,564.855 (0) | 0.612→0.612 | 1.772→1.768 | 1.777→1.773 | 0.6614 | [−0.0218,+0.0170] / 0.0218 / 0；f_ratio [0.9954,1.0036] | 0.0021 / 0.0047 | 0.024 / 0.064 | 1.09 |
| radial per-image f+k comp1 | 2000 / 8691 / 6065 | **False / 0 / 50(50)** | 11,506.093→10,928.280 (0) | 0.532→**0.441**（−17.1%） | 2.518→2.479 | 2.421→2.383 | 1.0022 | [−0.1164,−0.0832] / 0.1164 / 0；f_ratio [0.9830,0.9971] | 0.0070 / 0.0111 | 0.278 / 0.469 | 1.26 |
| radial per-image k 冷启动 comp0 | 2000 / 10097 / 6063 | **False / 0 / 50(47)** | 23,304.222→8,589.275 (0) | 0.988→0.612 | 2.731→1.769 | 2.854→1.774 | 0.6615 | [−0.0035,+0.0213] / 0.0213 / 0 | 0.0954 / 0.2560 (vs fixedR) | 0.914 / 8.228 | 1.47 |
| radial per-image k 冷启动 comp1 | 2000 / 8691 / 6056 | **False / 0 / 50(50)** | 27,905.681→11,091.450 (0) | 1.503→0.464 | 3.348→2.492 | 3.242→2.397 | 0.9840 | [−0.1048,−0.0813] / 0.1048 / 0 | 0.0426 / 0.0616 (vs fixedR) | 1.617 / 2.274 | 1.05 |

- 所有径向运行：有限值、全部选中观测深度 >0、gauge 误差 0、root 中心误差 0、root 旋转变化 0、与 `robust_cost_soft_l1` 完全一致（差 0.0）、k/f 无碰界、cost 均下降；**唯一未满足预注册收敛条件的是 `success=True`**：8 个径向分量中 7 个 `status=0`（到 50 次上限；仅 shared comp0 18 次 `ftol` 收敛），说明 50 次预算对径向模型不足以走完平坦谷底的尾段（详见 §7 事后诊断）。
- 重投影观察：comp1（ET 场景）中位残差下降明显（per-image k −11.8%、f+k −17.1%），而 obs RMS 几乎不变（2.518→2.492/2.479），因为 RMS 由 `soft_l1` 保留的少数大残差观测主导（后验 max ~60 px，<4 px 约 97%）；comp0 中位/RMS 几乎不变（k≈0，径向畸变已在 pinhole K/位姿中被吸收）。
- 逐图 k（主方案，前 9 位小数见 results JSON）：comp0 another_ET — 001:+0.01421, 002:+0.00716, 003:+0.00930, 004:−0.00248, 005:+0.00983, 006:+0.00340, 007:−0.00370, 008:+0.00319, 009:−0.00799, 010:−0.01121；comp1 ET — 000:−0.07921, 001:−0.08964, 002:−0.06692, 003:−0.07295, 004:−0.08247, 005:−0.09515, 006:−0.07501, 007:−0.08292, 008:−0.08404。ET 场景 k 高度一致为负（中位 −0.0825），another_ET 接近 0（中位 +0.0033）——与两场景来自各自 COLMAP pinhole 分层重建、pinhole f 已吸收不同径向尺度有关。
- 冷启动 per-image k 在 comp0 收敛到不同局部解（k 符号翻正、metric 更高但 ET 中心变差，见 §6），说明 comp0 的径向/位姿耦合有多个近等价盆地。

---

## 6. 评估：中心误差、旋转/方向误差与 metric（GT 仅评估）

### 6.1 相机中心误差（逐 GT 场景 Umeyama 相似对齐）

| 方法 | 范围 | n | abs median (m) | abs RMS (m) | rel median | rel RMS |
|---|---|---:|---:|---:|---:|---:|
| EXP-034 非线性 TA 基线（复现） | 整体 | 19 | 0.1640 | 0.2553 | 3.750% | 6.239% |
| pinhole BA_fixedR（复现） | 整体 | 19 | 0.1279 | 0.1713 | 3.166% | 4.194% |
| **pinhole BA_jointR（EXP-035 基线，复现）** | 整体 | 19 | **0.0306** | **0.0491** | **0.781%** | **1.160%** |
| **radial per-image k（主，50 次）** | 整体 | 19 | 0.0329（−7.36%） | 0.0464（+5.50%） | **0.746%**（+4.40%） | **1.096%**（+5.53%） |
| radial shared k | 整体 | 19 | 0.0349（−13.96%） | 0.0478（+2.64%） | 0.797%（−2.14%） | 1.133%（+2.38%） |
| radial per-image f+k | 整体 | 19 | 0.0351（−14.66%） | **0.0416**（+15.25%） | 0.797%（−2.10%） | **0.995%**（+14.26%） |
| radial per-image k 冷启动 | 整体 | 19 | 0.0347（−13.35%） | 0.0482（+1.82%） | 0.797%（−2.06%） | 1.132%（+2.44%） |
| pinhole BA_jointR | another_ET | 10 | 0.0280 | 0.0385 | 0.714% | 0.981% |
| **radial per-image k（主）** | another_ET | 10 | 0.0282（−0.51%） | **0.0362** | 0.717%（ratio 1.005） | **0.923%**（ratio 0.940） |
| radial shared k | another_ET | 10 | 0.0289 | 0.0388 | 0.737%（ratio 1.032） | 0.988%（ratio 1.007） |
| radial per-image f+k | another_ET | 10 | 0.0327 | 0.0372 | 0.833%（ratio 1.167） | 0.949%（ratio 0.967） |
| radial per-image k 冷启动 | another_ET | 10 | **0.0244** | **0.0346** | **0.623%**（ratio 0.872） | **0.882%**（ratio 0.899） |
| pinhole BA_jointR | ET | 9 | 0.0355 | 0.0587 | 0.805% | 1.332% |
| **radial per-image k（主）** | ET | 9 | 0.0383（−7.99%） | 0.0556 | 0.870%（ratio 1.080） | 1.261%（ratio 0.947） |
| radial shared k | ET | 9 | 0.0427（−20.38%） | 0.0562 | 0.970%（ratio 1.204） | 1.275%（ratio 0.957） |
| radial per-image f+k | ET | 9 | 0.0351（+1.04%） | 0.0460 | 0.797%（ratio 0.990） | 1.044%（ratio 0.784） |
| radial per-image k 冷启动 | ET | 9 | 0.0457（−28.60%） | 0.0598 | 1.036%（ratio **1.286**） | 1.357%（ratio 1.019） |

- 括号内为相对 pinhole `BA_jointR` 的 reduction（正=误差降低；负=变差）。主方案：整体 abs median 变差 7.36%、abs RMS 改善 5.50%、rel median 改善 4.40%、rel RMS 改善 5.53%；两个场景 abs median 均未改善（another_ET −0.5%、ET −8.0%），未达预注册 `center_improved`（整体两项均需 ≥10%，或单场景 ≥20% 且另一场景 ratio ≤1.25）。f+k 的 abs RMS/rel RMS 改善最大（+15.3%/+14.3%），但整体 abs median 变差 14.7%、another_ET 变差 16.7%，同样未达。
- 逐图绝对中心误差（m，pinhole jointR → radial 主 → f+k）节选：`another_et001` 0.0571→0.0471→0.0550、`another_et006` 0.0672→0.0653→0.0636、`another_et008` 0.0102→0.0075→0.0044、`et000` 0.0285→0.0329→0.0507、`et002` 0.0355→0.0622→0.0351、`et004` 0.0598→0.0312→0.0784、`et007` 0.0981→0.0846→0.0327、`et008` 0.0880→0.0832→0.0477。主方案在 19 张中 10 张改善、9 张变差，最大绝对误差 0.0981→0.0846 m。

### 6.2 全局旋转误差与隐含中心方向误差（GT eval only，逐场景 Kabsch 对齐）

| 方法 | 旋转误差 中位 / mean / p90 / max (°) | 中心边世界方向误差 中位 / p90 / max (°) |
|---|---|---|
| RA 基线（EXP-033/035） | 1.481 / 1.755 / 2.063 / 7.295 | 1.583 / 4.149 / 5.447 |
| **pinhole BA_jointR（基线）** | **0.304 / 0.338 / 0.465 / 0.809** | **0.611 / 1.751 / 5.041** |
| radial per-image k（主） | 0.308 / 0.370 / 0.588 / 0.913 | 0.713 / 1.686 / 4.625 |
| radial shared k | 0.324 / 0.373 / 0.613 / 0.929 | 0.589 / 1.787 / 4.653 |
| radial per-image f+k | 0.323 / 0.382 / 0.621 / 0.954 | 0.687 / 1.377 / 2.607 |
| radial per-image k 冷启动 | 0.463 / 0.542 / 0.986 / 1.496 | 0.638 / 1.776 / 4.969 |

- 径向 BA 从 pinhole jointR 出发只带来很小的旋转改动（主方案非根旋转变化中位 0.024°/0.165°，最大 0.088°/0.324°；冷启动从 fixedR 则中位 0.914°/1.617°）；全局旋转误差中位 0.304°→0.308–0.463°，没有进一步改善；主方案边方向中位略变差（0.611°→0.713°），shared k 略好（0.589°），f+k p90/max 最小（1.377°/2.607°）。

### 6.3 ETs-only metric（`third_party/metric.py::score`，临时过滤 GT/threshold 后清理）

提交均为 GT-free 标签 `cluster0`(10 图)/`cluster1`(9 图)/`outliers`(3 图 NaN)，19 行有效位姿；`metric.score` 与显式 breakdown 交叉校验全部一致（差 0.0）；`max|c−(−R^T t)|≤1.33e-15`。

| 方法 | score | mAA | clusterness | A / 52 | Δscore (pp) | ΔmAA (pp) | another_ET 命中（0.002/0.005/0.008/0.01/0.02/0.04，beyond） | ET 命中（同左，beyond） |
|---|---:|---:|---:|---:|---:|---:|---|---|
| EXP-034 非线性 TA（复现） | 3.7736% | 1.9231% | 100% | 1 | — | — | [2,3,3,3,3,3] →0 | [1,1,3,3,3,4] →1 (0.04) |
| pinhole BA_fixedR（复现） | 10.9091% | 5.7692% | 100% | 3 | — | — | — | — |
| **pinhole BA_jointR（EXP-035 基线）** | **34.9206%** | **21.1538%** | **100%** | **11** | 基准 | 基准 | [3,3,3,4,6,7] →8 | [1,3,3,3,4,5] →3 |
| **radial per-image k（主）** | **40.0000%** | **25.0000%** | **100%** | **13** | **+5.0794** | **+3.8462** | [3,4,4,5,6,7] →10 | [3,3,3,3,4,5] →3 |
| radial shared k | 42.4242% | 26.9231% | 100% | 14 | +7.5036 | +5.7692 | [1,3,3,4,6,7] →8 | [3,4,4,4,5,5] →6 |
| radial per-image f+k | 44.7761% | 28.8462% | 100% | 15 | +9.8555 | +7.6923 | [3,4,4,4,5,8] →9 | [3,3,4,4,4,6] →6 |
| radial per-image k 冷启动 | 44.7761% | 28.8462% | 100% | 15 | +9.8555 | +7.6923 | [3,4,4,5,7,8] →12 | [3,3,3,3,4,5] →3 |
| COLMAP pinhole 基线（EXP-001，参考，未重跑） | 42.42% | 26.92% | 100% | — | — | — | — | — |
| COLMAP simple-radial（EXP-023 均值，参考，未重跑） | 61.94% | 44.87% | 100% | — | — | — | — | — |

- 指标口径：阈值 `[0.002,0.005,0.008,0.01,0.02,0.04]`、`skip_top_thresholds=2`（mAA 只统计 0.008/0.01/0.02/0.04 四个阈值超出 `to_dec=3` 的命中）、分母 `4×[(9−3)+(10−3)]=52`，单次命中步长 1/52=1.9231%；`score = 2·mAA·clusterness/(mAA+clusterness)`。
- **相对基线的变化**：主方案 A 11→13（another_ET 在 0.005/0.008/0.01 各多 1 张命中，beyond 8→10；ET 仅 0.002 命中 1→3 但该阈值被 skip_top 跳过，beyond 仍 3），score +5.08 pp、mAA +3.85 pp，clusterness 保持 100%。shared k 靠 ET 命中提升（beyond 3→6），f+k 两场景都提升（another 9、ET 6），冷启动主要靠 another_ET（beyond 12）但 ET 退化且中心 ET 变差 28.6%。
- **Horn 三点子集 vs Umeyama 全场景对齐**：mAA 来自 metric 默认的 `register_by_Horn` 逐阈值最佳三点子集对齐；主方案在 Umeyama 全局对齐下 another_ET 命中 `[0,0,1,2,4,6]`（0.008 m 1 张、0.01 m 2 张为新增微小命中，0.02 m 4、0.04 m 6）、ET `[0,0,0,0,0,5]`，说明改善主要是阈值 0.005–0.01 附近的局部相机子集对齐变好，而非全场景尺度/形状的系统性大改善。
- **与 COLMAP 对比**：主方案 40.00%/25.00%/100% 较 EXP-035（34.92%/21.15%）更接近但仍略低于 COLMAP pinhole（42.42%/26.92%）；次方案 shared k 的 mAA（26.92%）与 COLMAP pinhole 持平、score 42.42% 持平；f+k 与冷启动的 44.78%/28.85% 已超过 COLMAP pinhole 参考（+2.36 pp score / +1.93 pp mAA），但均远低于 COLMAP simple-radial 的 61.94%/44.87%（差 17.2–21.7 pp score、16.0–18.9 pp mAA）。
- 评估对照：EXP-035 pinhole jointR 存档 metric 与本次复现逐位一致；本次未重跑 COLMAP pipeline，pinhole/simple-radial 参考取自 `EXPERIMENT_LOG.md`（EXP-001、EXP-023 均值）。

---

## 7. 事后收敛诊断（post-hoc，非预注册，不改变 verdict/主输出）

由于预注册 50 次预算下 8 个径向分量有 7 个 `status=0`，另写独立诊断脚本 `EXP-036_posthoc_diag.py`（只读复用同一数据/RA/TA/轨迹/pinhole jointR 初值与同一 `RadialBAModel`/loss/tol/bounds/x_scale），仅把 `max_nfev` 放宽到 **400**，输出到 `EXP-036_posthoc_convergence.json` / `EXP-036_posthoc_analysis.log`（耗时 24.5 s，临时文件已清理）。**该诊断不替换 §5–§6 的预注册结果，也不用于重算正式 submission。**

| 变体（extended budget 400） | comp0：success/status/nfev，cost | comp1：success/status/nfev，cost | 整体 abs median / abs RMS / rel median / rel RMS | score / mAA / cluster（A） | 相对 pinhole jointR 中心 reduction（rel med / rel RMS） |
|---|---|---|---|---|---:|
| **radial per-image k（主）** | True / 2 / **75**，8582.428（50 次时 8582.496） | True / 2 / **203**，11075.223（50 次时 11092.234） | 0.0335 / 0.0472 / 0.761% / 1.114% | **40.0000% / 25.0000% / 100%**（13/52） | −2.5% / −4.0%（abs med 变差 9.3%、abs RMS 改善 3.9%） |
| radial shared k | True / 2 / 18，8608.756 | True / 2 / **286**，11104.537 | 0.0375 / 0.0483 / 0.852% / 1.144% | **42.4242% / 26.9231% / 100%**（14/52） | −9.1% / −1.4%（中心更差） |
| radial per-image f+k | True / 2 / **143**，8564.590 | **False / 0 / 400**，10894.374（仍缓降） | **0.0296 / 0.0404 / 0.673% / 0.968%** | **49.2754% / 32.6923% / 100%**（17/52） | **+13.8% / +16.6%**（abs med +3.4%、abs RMS +17.7%） |

- 主方案在 75/203 次迭代后 `ftol` 收敛，cost 仅比 50 次时再降 0.001%/0.15%，metric 与 50 次结果**完全相同**（40.0000%/25.0000%，A=13/52），中心误差与 50 次同量级（abs median 0.0335 vs 0.0329、abs RMS 0.0472 vs 0.0464）。因此“**50 次 cap 导致 `ba_converged=False`**”是预注册 verdict=negative 的技术原因之一，但即使放宽预算收敛，主方案仍不满足 `center_improved`，不可能达到预注册 positive（最多 partial）。
- f+k 在更长预算下继续降低 comp1 残差（cost 11,506→10,894，ET 观测中位 0.532→0.438 px、f_ratio 0.976–0.990、k≈−0.10..−0.12），且中心误差首次出现较全面改善（rel median 0.781%→0.673%、rel RMS 1.160%→0.968%、abs RMS 0.0491→0.0404；ET rel median 0.805%→0.673%、rel RMS 1.332%→0.989%；another_ET rel RMS 0.981%→0.949% 但 rel median 0.714%→0.835% 变差），metric 升至 49.2754%/32.6923%/100%（A=17/52），已超 COLMAP pinhole 参考但仍低于 COLMAP simple-radial。注意：该结果为 **post-hoc + 次方案（per-image f+k）+ comp1 在 400 次仍未收敛**，只能作为“焦距与径向耦合可能继续改善 ET 场景几何/中心”的探索性信号，不能替代预注册结论。

---

## 8. 预注册判据核对

| 判据 | 预注册定义（摘要） | 主方案 radial per-image k | 次方案（shared / f+k / 冷启动） |
|---|---|---|---|
| `sanity_reproduction` | 方向/公式/合成 radial BA/等价性/全部解析雅可比 + RA/TA/metric/轨迹/pinhole BA 复现 | ✅ 全部通过（公式 5.68e-14 px；雅可比 max 4.52e-9；RA 差 0°；TA 4.96e-10；tracks 计数逐项相等；pinhole BA 中心/旋转 ≤4.95e-10、metric 逐位一致） | ✅ 同左 |
| `radial_ba_converged` | 两分量 success=True、cost 降、obs RMS & track RMS 均降、深度正、gauge/root 零误差、|k|≤1、nfev≤50 | ❌ **False**：两分量均 cost 下降、RMS 下降、深度正、gauge/root=0、k 无碰界，但 `success=False status=0 nfev=50`（触上限） | ❌ 全部 False：shared comp0 True(18)、comp1 status=0(50)；f+k 两分量 status=0(50)；冷启动两分量 status=0(50) |
| `center_improved` | 整体 abs median 降 ≥10% 且 abs RMS 降 ≥10%，或单场景 abs/rel median 降 ≥20% 且另一场景 rel median ratio ≤1.25 | ❌ **False**：abs median +7.36%（变差）、abs RMS −5.50%（改善不足 10%）；场景 abs median 均变差（another_ET −0.51%、ET −7.99%）；overall_sig=False、scene_sig=False | ❌ shared：abs med 变差 14.0%、abs RMS 改善 2.6%；f+k：abs med 变差 14.7%、abs RMS 改善 15.3% 但非单场景 ≥20%；冷启动：abs med 变差 13.4%、ET ratio 1.286>1.25 |
| `metric_improved` | clusterness=100% 且 mAA>21.1538% 或 score>34.9206% | ✅ **True**：40.0000%/25.0000%/100%，A=13/52（+5.08/+3.85 pp） | ✅ 全部 True：shared 42.42/26.92/100（14/52）；f+k 44.78/28.85/100（15/52）；冷启动 44.78/28.85/100（15/52） |
| `positive` | 以上四项全满足 | ❌ **False**（conv❌、center❌、metric✅） | ❌ 全部 False |
| `partial` | sanity+converged 满足且有正改善但未全达 | ❌ False（converged 不满足） | ❌ 全部 False |
| **verdict（with sanity）** | — | **negative（未达预注册正判据）** | shared / f+k / 冷启动 均 **negative**；`secondary_positive_with_sanity=[]` |
| **overall_verdict** | 由主方案决定 | **negative** | — |

- 说明：这里的 `negative` 是**严格按预注册合取判据**（尤其 `success=True` 与中心误差阈值）得到的形式结论，**不等于径向 BA 发散或完全无效**：所有径向变体 cost 下降、重投影不恶化（comp1 中位明显改善）、深度/gauge 健康、metric 全部提升且 clusterness 100%；但主方案未在 50 次预算内达到 scipy 收敛标志，且未降低中心误差 median。按任务要求如实记录，**未在查看真实结果后修改阈值、判据、max_nfev 或重跑刷分**；post-hoc 延长预算仅作诊断列于 §7。

---

## 9. 诊断、异常、透明开发记录与局限

1. **为什么径向 BA 只小幅改善重投影与中心**：
   - 输入 pinhole K 来自同一批 matches 的 COLMAP pinhole BA 重建（`recon_pinhole`，逐图 f 已优化），其焦距与位姿/点已吸收大部分低频径向畸变：comp0（another_ET，360×640，f≈540）残差里几乎无残余径向分量，k≈±0.01、重投影/中心几乎不动；comp1（ET，480×640，f≈722）有系统性负 k≈−0.08，使 ET 观测中位残差 0.532→0.469 px（−11.8%）、cost 降 3.6%，但 RMS 由少数大残差观测主导（soft_l1 保留），仅降 1%。
   - k 与位姿/深度/焦距强耦合，新增自由度主要重新分配同一批 2000 tracks 的残差：20 个 k 参数（10+9）相对 18,788 观测很少过拟合风险，但 comp1 平坦谷底使 ftol=1e-7 需要 >50 次迭代（事后 75/203 次才收敛），comp0 存在多个近等价局部盆地（冷启动 k 符号翻正、metric 更高但 ET 中心变差 28.6%）。
   - 中心误差评估用 Umeyama 对齐（去相似变换），metric 用 Horn 最佳三点子集（允许局部相似对齐）——径向 k 对相机中心形状只做毫米到厘米级微调（主方案中心位移 RMS 0.0015/0.0052），Horn 三点子集在 0.005–0.02 m 阈值上命中数增加（A 11→13/15），但全局中心 median 没有同步改善（主方案整体 abs median +7.4%）。
2. **metric 离散性与阈值**：阈值 0.002–0.04 m 极严（场景 RMS ~4 m 的 0.05%–1%），1 个阈值命中即 1.9231 pp mAA；主方案 +2 个命中中 another_ET 0.005/0.008/0.01 的变化即贡献 most，须结合 Umeyama 全局命中（仅新增 another_ET 0.008 m 1 张、0.01 m 2 张）谨慎解读，不能声称度量级定位显著改善。
3. **SIMPLE_RADIAL 校验的透明说明**：公式/符号/参数顺序经 pycolmap 3.11.1 实测确认（不是假设）；合成 radial BA 的 scipy `success` 因微小平坦谷底（ftol=1e-7，需 ~198 次）在 50 次为 False，但 cost 降至噪声底（RMS 0.188 px vs 0.2 px 噪声）、k 最大误差 0.0087、中心/旋转误差均显著下降，故 `passed` 以“预算内到达噪声底并恢复 k/位姿”判定并单独记录 scipy flag；实现期初版合成 sanity（4 相机 30 点）因要求 `success=True` 在 50 次 cap 下失败两次（均发生在任何真实数据计算之前），随后改为 5 相机 36 点出图内筛选合成测试后才运行真实数据；所有真实数据结果来自**单次干净完整运行**（11:28:51–11:29:04 UTC，脚本 sha256 前后一致 `13cb943e…`）。
4. **收敛与预算限制**：主脚本为与 EXP-035 严格同预算采用 `max_nfev=50`，这是 7/8 径向分量 `status=0` 的直接原因；事后诊断证明延长到 400 可使主方案收敛且 metric 不变（40.00/25.00），但 f+k 的 comp1 在 400 次仍未收敛、且该变体为次方案/post-hoc，结论仅作探索。若后续批准新实验，可预注册更大预算（如 ≥300）与 per-image f+k、并用多初值/更好参数化（如焦距-径向解耦、共享/分层先验）验证；本次未擅自调整。
5. **模型/数据局限**：
   - 仅 `SIMPLE_RADIAL`（1 个 k、fx=fy、主点固定中心）；未测 `RADIAL`（k1,k2）、切向畸变、主点/长宽比自由、shared f（跨多分辨率 ETs 不合适，EXP-028 已显示 shared 在 ETs 劣化）。
   - `f` 与 `k` 的耦合：主方案固定 f 于 recon pinhole 值，k 同时承担残余畸变与 f 误差补偿；f+k 放宽后中心 RMS 改善更大但 k/f 漂移空间也更大（still |df|≤0.5，实际仅 0.976–1.004 倍）。
   - 仍只用两个 2-core 分量的 56 条可靠边上 2000 tracks/分量（18,788 obs）与冲突感知贪心轨迹，未纳入被过滤边或全部 12,617 有效点；未做二次 outlier 剔除/重加权。
   - K 循环性：recon pinhole K 来自同批 matches 的 COLMAP 重建；径向 k 是在其上的局部修正，不是独立标定。COLMAP simple-radial 参考使用全量 4096 特征匹配 + 增量 SfM + 逐图 free f/k + 多轮 BA，口径强于本轻量 BA，直接分数对比需谨慎。
   - metric 参考值来自历史日志（EXP-001、EXP-023），本次未重跑 COLMAP；仅在 ETs 公开训练集上实验，未提交 Kaggle。

---

## 10. 资源、清理与完整性

| 项目 | 数值 |
|---|---|
| 环境 | Python 3.10.20、Windows-10-10.0.19045-SP0、numpy 2.2.6、cv2 4.13.0、scipy 1.15.3、h5py 3.12.1、pycolmap 3.11.1、psutil 7.2.2；`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`OPENBLAS/NUMEXPR=4`、`cv2.setNumThreads(4)`；CPU only（16 逻辑核宿主，单进程 4 线程限制） |
| 主脚本总 wall | **13.25 s**（UTC 11:28:51→11:29:04；脚本 started/finished UTC 记录；`script_sha256_at_start == script_sha256_at_end == 13cb943e…`） |
| 阶段耗时 | sanity 0.187 s；load data 0.041 s；Stage A 0.573 s；Stage B RA 0.076 s；baseline TA 0.025 s；baseline eval 0.063 s；tracks+triangulation 1.255 s；pinhole BA (fixedR+jointR) 1.816 s；pinhole eval 0.168 s；radial BA：per-image k 2.025 s、shared k 1.270 s、per-image f+k 2.403 s、冷启动 per-image k 2.568 s；radial eval 0.429 s；cleanup 0.000 s |
| CPU / 内存（psutil 0.1 s 采样，122 samples） | 进程 CPU 平均 **99.15%**（≈1 核）、峰值 **116.4%**；系统 CPU 平均 13.15%、峰值 31.0%；CPU user 11.578 s + sys 1.672 s；RSS 峰值 **173.94 MB**（均值 147.63 MB），峰值工作集 176.66 MB；无 GPU |
| 清理 | `EXP-036_tmp` 已删除不存在；主脚本清理 `gt_ETs.csv`、`th_ETs.csv` 2 文件共 **5,559 B**；开发期临时文件 `EXP-036_probe.py`、`EXP-036_inspect.py`、两份 console 日志已在报告前删除；保留事后诊断脚本/JSON/日志（小文件，共 ~34 KB）作为审计证据；无大临时文件保留 |
| 完整性 | 受保护目标 150 文件（`work/featureout` 全部、`data` 全部、`run_local.py`、`third_party`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION}.md`）前后 size/mtime_ns/sha256 全一致（added=[] removed=[] changed=[]）；额外只读目标（EXP-033 4 产物、EXP-034 8 产物、EXP-035 10 产物、既有 `__pycache__`）共 24 文件亦全一致，总 174 文件 `all_unchanged=True`；`EXPERIMENT_LOG.md` 脚本运行期间未改动（`experiment_log_untouched_by_script=True`），脚本结束后仅追加 EXP-036 一行 |
| 源数据哈希 | ETs keypoints `a5b3f9aca75e…`、matches `022876f4ae21…`（与 EXP-033/034/035 一致）；参考脚本 sha256：EXP-033 `732782ab…`、EXP-034 `e735629c…`、EXP-035 `e7baa8af…` 与记录一致 |
| 事后诊断 | `EXP-036_posthoc_diag.py` 独立运行 24.51 s（3 变体 × 2 分量，max_nfev=400），清理 `EXP-036_tmp` 6 个临时文件（gt/th 与 4 个临时 submission CSV），tmp 目录已删除；不修改 EXP-036 主输出 |

---

## 11. 产出文件与复现

产物（`work/experiments/`，均为 `EXP-036_*`）：

- `EXP-036_radial_ba.py`（120,461 B；sha256 `13cb943ef17f91f73536220f9e59d13e970f6014bc09ef48bd6406462917632e`）：主实验脚本（预注册、pycolmap SIMPLE_RADIAL 校验、合成 radial BA、`RadialBAModel` 解析稀疏雅可比、EXP-033/034/035 只读复用与复现、4 个径向变体、评估/metric、清理/完整性）。
- `EXP-036_preregistration.json`（9,762 B；sha256 `4a5b04f2c9c7089b9f29f622e9524bf8727fddf31f735d71c6f1a1847e6540f8`）：运行前落盘的假设/固定配置/判据。
- `EXP-036_results.json`（334,020 B；sha256 `260fa1550f38ca6d6dc847f88aae9a3c50df51776e163b6fa0aef3cd8edb81ad`）：结构化结果（meta/sanity/RA 复用/基线复现/轨迹/各 BA 变体/评估与 metric/对比/判据/资源/清理/完整性）。
- `EXP-036_analysis.log`（25,194 B；sha256 `3b02c1e77bf3de030840e5e43278dbb20488c14f6b6795f96c6ab6ebfba5e158`）：完整运行日志。
- `EXP-036_submission.csv`（3,795 B；sha256 `ab0dc540a2c6d601451cab31cf486c4c1495f8893eb51a6d20d0fd9ef334d937`）：**主方案 radial per-image k** 本地提交（19 有效 + 3 outliers NaN，GT-free cluster0/cluster1 标签）。
- `EXP-036_submission_pinhole_jointR.csv`（3,795 B；sha256 `fd63d2c021c87230c57faeee04b7f18100508c135a8ac6cd5d13a55b1a8a2a1e`，与 EXP-035 jointR 提交相同）：pinhole 基线复现。
- `EXP-036_submission_pinhole_fixedR.csv`（3,796 B；sha256 `bac1272fac8f34613186eb4b64e7d8089bfb8ad97d45ee479cf7c7e3912bce90`，与 EXP-035 提交相同）：pinhole fixedR 复现。
- `EXP-036_submission_baseline.csv`（3,794 B；sha256 `1b2b70630d53e190fbe2c36042f00c1b94ce0d1bd4ec18ef45c8fcab779d0135`，与 EXP-034/035 baseline 相同）：EXP-034 非线性 TA 基线复现。
- `EXP-036_submission_shared_k.csv`（3,795 B；sha256 `694ae57c57197249de9d427ba0440e7456b263c4ba2dd11083eb0f49947bbc18`）：shared k 次方案。
- `EXP-036_submission_fk.csv`（3,795 B；sha256 `dd7bc595cafe96b944e6c04206fe8ea90f25cd0d8a6d7e883d3fb395e6c242c8`）：per-image f+k 次方案。
- `EXP-036_submission_cold_fixedR.csv`（3,795 B；sha256 `9b41ebd0e8727482b3017b52c3f8d2474e3a92ea6722ed1ea6b82dd269335dfa`）：冷启动 per-image k 次方案。
- `EXP-036_posthoc_diag.py`（16,543 B；sha256 `3c6d8cb772e8c21521cb2030509301beb7866bd054649dad2b4af147d7b4c5bd`）、`EXP-036_posthoc_convergence.json`（11,521 B；sha256 `6288adee79edb12d28b7005dce388b771f81f1703c60fceef1dfe01472ee4e91`）、`EXP-036_posthoc_analysis.log`（5,814 B；sha256 `06c8be80afcf4f2134e17dce0859ced4a34aef25651102af81f66023bfda0f91`）：事后收敛诊断（非预注册，不改变 verdict）。
- `EXP-036_report.md`：本报告。
- `learning/experiments/EXPERIMENT_LOG.md`：脚本结束后追加 EXP-036 一行（状态“已完成，结果待讲解”）。

复现命令（项目根目录 PowerShell；纯 CPU；主脚本约 13 s，事后诊断另约 25 s）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& tools\run_env.ps1 -u work\experiments\EXP-036_radial_ba.py
# optional post-hoc convergence diagnostic (not pre-registered):
& tools\run_env.ps1 -u work\experiments\EXP-036_posthoc_diag.py
```

---

## 12. 一句话结论

在 EXP-035 完全复现的 ETs pinhole jointR 基线（34.9206%/21.1538%/100%，中心 rel median 0.78%/rel RMS 1.16%）上加入经 pycolmap 校验的 SIMPLE_RADIAL per-image k 径向畸变参数并联合优化中心/旋转/3D 点：**预注册主方案（固定 f/cx/cy、k 初值 0、|k|≤1、max_nfev=50）未达正判据（verdict negative）**——两分量虽降低 cost 并改善 ET 场景中位重投影（0.532→0.469 px）与 metric 至 **40.0000%/25.0000%/100%**（A=13/52，+5.08 pp score/+3.85 pp mAA，clusterness 保持 100%），但都在 50 次触上限（status=0），且中心 abs median 0.0306→0.0329 m 略变差（abs RMS 0.0491→0.0464 m 改善 5.5%）；次方案 shared k 42.42%/26.92%/100%、per-image f+k 44.78%/28.85%/100%（abs RMS 0.0416 m，+15.3%）超过或持平 COLMAP pinhole 参考 42.42%/26.92% 但仍远低于 COLMAP simple-radial 61.94%/44.87%；事后放宽预算至 400 证明主方案 75/203 次收敛后 metric 不变（40.00/25.00%），而 f+k 进一步升至 49.28%/32.69%/100%（中心 rel RMS 0.968%）但 comp1 仍未收敛、仅作探索信号；总 wall 13.25 s、RSS 173.9 MB、受保护/只读 174 文件前后一致、未提交 Kaggle。