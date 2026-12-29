# EXP-051 报告：SBW 自实现 Global SfM 与 COLMAP simple-radial 的系统差距剖析（ETs，诊断实验）

- 状态：**已完成，结果待讲解**（`verdict = diagnostic_complete`）
- 日期：2026-12-23（最终干净运行 UTC `2026-12-23T09:04:26Z` → `2026-12-23T09:06:12Z`）
- 数据：ETs（22 图；2 个 GT 场景 `another_ET` 10 图、`ET` 9 图；3 张离群图；19 有效 GT 场景相机）
- 运行环境：纯 CPU 4 线程（`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`、`cv2.setNumThreads(4)`；COLMAP 每个 attempt 独立子进程，`match_exhaustive` 显式 `SiftMatchingOptions(num_threads=4)`，mapper `num_threads=4`）；无 GPU、无外部权重、无 Kaggle 提交
- 预注册：`work/experiments/EXP-051_preregistration.json`（12,567 B；sha256 `ef6453c5fe854db9b2797f47bca8067d77c15522b53c0e6e610a460b35f84afb`；在任何 COLMAP mapping/SBW 计算前写入，运行起止一致）
- 脚本：`work/experiments/EXP-051_sbw_vs_colmap_diag.py`（113,085 B；sha256 `42bb371b2af5ae740f1a475bf98391175f096e7e57e918a17e4d2e6d73ac75e0`，运行起止一致）
- 本报告为**诊断**实验：不以分数提升论成败，不修改 COLMAP/SBW 参数，不把 COLMAP 当 GT；GT labels/thresholds 仅用于官方 `metric.py` 评分、连续中心/旋转误差评估、Horn 命中诊断、低支持目标组标注与存档核对；**COLMAP 建库/RANSAC/目测参数、SBW 均不使用 GT**。
- 总 wall：**106.32 s（1.77 min，在 6–9 min 目标内）**；父进程 CPU 均值 2.96% / 峰值 100.3%（子进程 worker 未计入父进程采样，见 §8）；RSS 均值 110.03 MB / 峰值 114.63 MB（Peak WSet 114.64 MB）
- 预注册判定：**`diagnostic_complete`**（基线核对通过、3/3 预注册 COLMAP fresh attempts 有效且完整评测、三方同图像集合对比完整、所有 branch/异常如实记录、临时大文件已清理、受保护/源文件与只读存档 381 文件前后哈希/mtime 完全一致）

---

## 0. 核心结论

1. **基线/存档核对全部通过（0 mismatch）**：
   - 12 个存档提交 CSV（C1 det + 5 seeds、SBW det + 5 seeds）sha256 全部匹配；按 `third_party/metric.py` 官方口径重算 score/mAA/clusterness/A 与存档差 **0.0**（score/mAA 精确相等，中心/相对误差差 ≤2.81e-9 m / ≤7.92e-10，旋转中位差 ≤2.75e-6°；逐相机存档字段检查 8/12 个成员 max diff abs 6.34e-9 m、rel 1.62e-9、rot 7.37e-6°）。
   - 5-seed 均值与 EXP-049 存档一致（SBW score **55.0482±3.8904%**、mAA **38.0769±3.7290%**、A 19.8、relRMS **0.7938±0.0441%**；C1 53.0197±3.6091% / 36.1538±3.3086% / A 18.8 / relRMS 0.8136±0.0463%）；legacy 3-seed 均值与 EXP-048 一致；4-run/5-run GT-free spread 重算与 EXP-048/049 存档最大差 3.75e-7 mm / 4.41e-8 pct / 3.76e-8°。

2. **COLMAP simple-radial 3 次独立 fresh 尝试全部有效（无重试/无失败）**，每图独立相机 22 台（model 2 `SIMPLE_RADIAL`，初始 `[f=1.2·max(W,H), W/2, H/2, 0.1]`），每次新 DB + 新 RANSAC（`num_threads=4`）+ 新 mapping（默认选项 + `min_model_size=3, max_num_models=25, num_threads=4`）：
   - 3 次均返回 **1 map**，自定义图聚类 auto 均 `threshold=74, scenes=2, outliers=3, modularity≈0.4736–0.4739`；map 注册 **21 / 20 / 21** 张（含 2/1/3 张离群图），主提交（run_local 等价 `overwrite` 池化 + auto 聚类标签）有效 GT 场景位姿 **19 / 19 / 18** 张（attempt3 缺 `et_et008.png`）；secondary「仅最大 map」三次均与主提交逐项相同（因均只有 1 map）。
   - 官方 metric（cluster 均 100%）：
     - attempt1：**63.1579% / 46.1538%（mAA）/ A=24/52**（ET beyond 8，another_ET beyond 16）
     - attempt2：**55.5556% / 38.4615% / A=20/52**（ET beyond 3，another_ET beyond 17）——低分支
     - attempt3：**63.1579% / 46.1538% / A=24/52**（ET beyond 8，another_ET beyond 16；18 个 GT 相机但 A 仍 24）
     - 3-attempt 均值：score **60.6238±3.5838%**、mAA **43.5897±3.6262%**、A 22.667；连续 absMed 22.060 mm / absRMS 34.675 mm / relMed 0.5252% / relRMS 0.8416% / rotMed **0.1508°**。
   - 核对历史 simple-radial 范围：历史 8 次（EXP-023/025/027）分数 49.28–64.94、fresh DB EXP-027 均值 58.51±8.20 / 41.67±8.01；本次 3 次 55.56–63.16、均值 60.62/43.59，落在历史区间内，**无损坏/异常**；与 EXP-025（60.40/43.27）接近，低于 EXP-023 固定 pristine DB 均值（61.94/44.87）但高于 EXP-027 fresh 均值（58.51/41.67）。三次均出现少量/中等 LM 线性求解失败日志（50/33/3 行），但均正常收敛并完整注册，属历史同类现象。

3. **Q1（是否存在真实连续中心/旋转优势）——旋转优势稳健且大；中心优势依赖分支、非均匀且 3 次均值并不全面优于 SBW**：
   - **旋转**：COLMAP 三次 rotMed **0.1287° / 0.1764° / 0.1473°**（均值 0.1508°），显著低于 SBW det 0.3282°（−54%，约 2.2×）与 SBW 5-seed 均值 0.3554°（−58%，约 2.4×），也低于 C1 det 0.2996° / C1 5-seed 0.3566°；per-scene 与逐相机（几乎全部相机）一致更优。注意 mAA 只用中心，不含旋转，因此该真实旋转优势并不直接进入 metric。
   - **中心**：COLMAP 高分支 attempt1/3 的 relRMS 0.7524% / 0.7778% 优于 SBW det 0.8610%（约 −12.6% / −9.7% 相对），且 attempt1 也优于 SBW 5-seed 全 19 均值 0.7938%；但低分支 attempt2 relRMS **0.9947%**（ET 场景 1.171%，A=20）明显更差，且 attempt3 缺 `et_et008`。在**三次共有的 18 个 GT 相机**上配对比较：COLMAP 3-attempt 均值 relRMS **0.8569%** vs SBW det **0.8267%**（COLMAP 差 3.7%）、SBW 5-seed **0.7685%**（差 11.5%）；absMed 20.96 mm 优于 SBW det 23.64 mm、略差于 SBW 5-seed 20.74 mm；rotMed 0.1447° 远优于 0.2784°/0.3254°。
   - **逐相机**：COLMAP 大幅改善高支持/特定相机 `an001`（55.7→26.1 mm）、`an003`（47.6→20.6）、`an007`（32.2→17.3）、`an009`（39.4→29.2）、`et004`（69.8 det→46.2 均值，但三次 36.1/92.2/10.2 波动巨大）、`et008`（54.5→34.0，仅 2 次）；但系统性变差 `an006`（57.0→79.5，三次一致 79–80 mm）、`et005`（22.4→46.1）、`et002`（21.2→36.1）、`an010`（24.1→29.7）、`et000`（25.9→28.3）。**低支持目标组 6 相机**：COLMAP 均值 abs **30.30 mm** vs SBW det 34.09 / SBW 5-seed **28.53** / C1 5-seed 30.36（三次 24.64/46.34/19.90 mm）→ COLMAP 相对 SBW 5-seed 目标组并不占优（+6.2%），但旋转远优（0.201° vs 0.429°）。

4. **Q2（metric 差距中 Horn 离散/阈值边界占多少）——metric 差值按定义等于离散 beyond-hit 数差，但命中集合极不稳定；存在明显离散/三元组贡献，不能把 +1 hit 视作 1.923pp 的真实几何提升**：
   - COLMAP 3-attempt 均值 vs SBW det：score +3.0896pp / mAA +3.2051pp = ΔA **+1.667 hits**（逐次 +3/−1/+3）；vs SBW 5-seed 均值：+5.5756pp / +5.5128pp = ΔA **+2.867 hits**。ETs 全局 1 hit = 1.9231pp，ΔmAA 与整数 ΔA 严格对应。
   - 但 Horn 诊断（EXP-047 口径，跨方法先用 GT-free 逐场景 Umeyama 把 COLMAP 对齐到 SBW/C1 世界系再比较）显示：每个 COLMAP attempt vs SBW det 或 C1 det 的 **2 场景 × 6 阈值 = 12/12 个最佳三元组全部切换**；beyond 阈值上交叉相机事件 **19–27 次/对**（唯一相机 10–13 个/19）；两个方向均有大量交叉（如 attempt1 vs SBW：12 out→in、9 in→out），净 ΔA 只是大量正反跨越的残差；按反事实分解，约 **40–55% 的交叉事件由 Horn 变换/模型变化主导幅度**（其余由相机几何变化主导），说明阈值边界/三元组选择占比可观。
   - **连续几何 vs Horn 命中出现明确背离**：`ET` 场景 SBW det beyond 12 → COLMAP attempt1/2/3 为 8/3/8，但 robust 连续中心 ET relRMS 为 SBW det 0.8276% → COLMAP 0.6773%（更好）/ 1.1714%（更差）/ 0.7091%（与 SBW 5-seed 均值 0.7100% 几乎相同）；attempt1/3 在 ET 连续中心不差甚至更好，却少 3–4 个 Horn beyond 命中。另一方面 `another_ET` COLMAP beyond 16/17/16 vs SBW det 9（+6~+8 hits），对应其连续 relRMS 0.803–0.829% 优于 SBW det 0.890% / 5-seed 0.858%；该场景命中提升有真实几何支撑，但 ET 命中下降更多是 Horn 相似变换/三元组/阈值放置的离散效应。综合：COLMAP 相对 SBW 的**旋转精度提升是真实的**，中心在另一个组分/部分相机有真实改善，但 **3-attempt 相对 SBW det 的 +3.1/+3.2pp metric 均值差不能主要归因于整体中心 RMS 提升**；它是「高分支 another_ET 命中增益 + ET 命中阈值损失 + 12/12 三元组切换 + 分支离散」共同结果，其中离散 Horn/阈值边界占相当大比重。COLMAP 相对 SBW 5-seed 的 +5.6pp 均值差同样不能解读为 5.6pp 真实几何提升。

5. **Q3（内参/轨迹/点/重投影/分支关联）**：
   - **内参与径向参数几乎等价，不是差距来源**：COLMAP 每次 per-image 独立 `SIMPLE_RADIAL`（19 GT 相机）：`f/f0`（f0=1.2·max(W,H)）中位 0.728–0.730、范围 0.709–0.886；`k` 范围 −0.151…+0.023、中位 ≈0；`cx/cy` 严格固定 W/2,H/2（与 `ba_refine_principal_point=False` 一致）。SBW det 最终 f（由 pinhole 初始 Kinfo × f_ratio）中位 555.7 px、`f/f0` 中位 0.7235（0.6965–0.908）、`k` [−0.1313,+0.0181]；5 seeds 范围一致（`k` min −0.146、max +0.0166；`f/f0` 中位 0.721–0.724）；SBW cx/cy 同样固定在中心（偏差 0.0）。两者每图自由度结构相同（per-image f+k，主点固定），实际 f/k 分布高度重叠；COLMAP 离群图相机有轻度漂移（如 attempt2 `outliers_out_et001` f_ratio 0.2998，刚低于 0.3 极端阈值；其余离群图 f_ratio 0.336–1.155、|k|≤0.414），但 GT 19 相机稳定。
   - **轨迹/点/观测密度差异大**：COLMAP 每次 1 map 重建 **4,994–7,547 个 3D 点、31,519–42,037 个观测**（其中离群图观测仅 48–122 个，0.2–0.4%；即 GT19 场景观测 31,471–41,948），track 长度中位 4–5、mean 5.57–6.31、p90 11–13、max 38–40；单图观测数中位 1,597–2,400、min 598–669、max 2,905–2,912。SBW 固定每分量 2000 tracks（总 **4,000 tracks**）、**18,788 obs**（det；5 seeds 15,688–15,866）、track 长度 3–9（中位 4–5、mean 4.35–5.05），每图 obs min 161/539、med 1205/1072、max 1585/1224。COLMAP 观测数约为 SBW 的 **1.7–2.2×**、点数约 **1.25–1.89×**（低分支 4994 点仍为 SBW tracks 的 1.25×；高分支 7547/5238 为 1.31–1.89×）。
   - **重投影尾部分布不同**：COLMAP 重建后（RANSAC + `filter_max_reproj_error=4px` 等过滤）观测残差被截尾在 **max≈3.97–4.00 px、RMS 1.27–1.38 px、median 0.72–0.85 px、p90 2.22–2.39 px**（无 >8px 观测）；SBW 采用 `soft_l1 f_scale=4px` + V2/SBW 软权重保留全部观测：det 未加权 obs RMS 1.90/2.65 px（两分量）、median 0.42–0.61 px、p90 1.55–1.60 px、**max 65.6/68.2 px**、>8px 观测 0.44%/1.13%；加权 obs RMS 1.23/1.38 px。即 SBW 中位残差更低但尾部很重，COLMAP 中位略高但尾部被严格截断/剔除。
   - **关联与限度**：内参自由度/主点不构成差异；COLMAP 的「更多 tracks/观测（1.7–2.2×）+ 有界残差（≤4px）+ 每图独立内参 + 增量 local/global BA + 两视图 RANSAC 验证」与更优旋转、较高分支中心相关。但仅 3 次 mapping 分支，点/观测数量与分数并非单调（attempt3 仅 5238 点却 A=24/score 63.16；attempt2 4994 点/ET 差而低分；此前未计入的失败运行曾出现 7600 点全注册 64.94 的另一种高分支），且映射分支随机性（注册数 20–22、低分支 ET 退化）本身主导方差；因此不能由本实验断言「点更多」是因果主因。

6. **下一算法方向（1–2 个可证伪、单变量，未在本实验实现）**：
   - **方向 D1（观测/轨迹密度）**：保持自实现 sqc radial BA、S1–S3、V2/SBW 权重、loss/优化器/边界完全不变，仅把每分量固定 top-2000 tracks 改为更大固定预算（如 4000/分量）或全质量合格池（不改变相机模型/损失/权重公式），先做预注册 det+多 seed。**可证伪预测**：若 COLMAP 优势主要来自 2× 左右观测密度，扩大轨迹预算应使 relRMS/absRMS 与低支持目标组跨 seed spread 改善（或至少连续中心/收敛不劣且 Horn 命中/多 seed 均值提升）；若无改善或 S4 退化/不收敛，则密度不是主要矛盾（同时检验暴露 SBW 权重缩放与更大轨道的交互）。
   - **方向 D2（有界残差尾部处理）**：保持相同轨迹池与 SBW 权重/相机模型不变，仅将「soft_l1 全观测保留 + 软权重」改为「S3 后对残差 >4px 的观测硬剔除（留 ≥2 obs/track，不删整条 track 若仍 ≥2）再以相同 S4 预算重优化」，或对照 4px vs 当前 8px 阈值（单变量 4px 截尾/硬剔除；历史 EXP-039/040 B1 为 8px 硬剔除且 cap800 未收敛，本方向不同）。**可证伪预测**：若 COLMAP 的截尾低重投影尾部（max≤4px）是中心/分支稳定的关键，4px 截尾应降低极端相机误差尾与 relRMS 并提升跨 seed/重复稳定性；若指标/中心不改善或退化，则尾部残差不是主因（也验证 `低残差 ≠ 更高 GT 精度` 的既有教训）。
   - 不建议优先改内参/径向模型：两者 per-image f+k 分布已高度一致；分支稳定性/多起点属于另一可检验方向（如多分支共识/选择），但本实验更建议先做 D1/D2 这两个与 Q3 直接对应的单变量检验。

---

## 1. 问题、预注册口径与假设

### 1.1 目标问题
- **Q1**：COLMAP simple-radial 相对 SBW 是否存在真实连续相机中心/旋转误差优势？幅度多大、集中在哪些相机？
- **Q2**：metric（score/mAA）差距中有多少来自离散 Horn 命中/三元组/阈值边界，而非连续几何？
- **Q3**：COLMAP 优势关联哪些因素：内参自由度/径向参数（f,k,cx,cy）、轨迹/点筛选与密度、观测数、重投影质量，还是 mapping 初始分支？
- 给出 1–2 个可证伪、单变量的下一算法实验方向（不实现新算法）。

### 1.2 固定评估口径（与 EXP-043/044/048/049 一致）
- **官方 metric**：`third_party/metric.py::score` full 口径 `inl_cf=0, strict_cf=-1, skip_top_thresholds=2, to_dec=3, combo=harmonic`；ETs 每场景 6 阈值 `[0.002,0.005,0.008,0.01,0.02,0.04] m`，只用后 4 个阈值并各减 3（`to_dec=3`），全局分母 `4×(9−3+10−3)=52`，**1 个 beyond hit = 1.9231 pp mAA**；clusterness 为 best user scene 的匹配数/用户场景大小（纯度），漏注册不扣纯度。另用 `metric_breakdown` 逐场景精确重算并与 `metric.score` 交叉校验（全部一致）。
- **连续中心误差（GT eval-only）**：按 GT 场景分别对估计相机中心做 Umeyama 相似对齐（吸收全局旋转/平移/尺度），与 GT 中心比较；报告整体/逐场景/逐相机的 abs median/RMS（mm）与相对 median/RMS（abs / 该 GT 场景中心 RMS 半径）。
- **旋转误差（GT eval-only）**：按 GT 场景对 world→camera 旋转做 chordal Kabsch 右乘 gauge 对齐，geodesic 角度误差（median/RMS，逐场景/逐相机）。
- **同图像集合**：19 个有效 GT 场景相机；attempt3 缺 `et_et008.png`，同时报告其自身 18 相机结果与 **三 attempt 共有 18 相机配对**结果（避免「少相机反而 RMS 更好」的偏差）；逐相机/分组/低支持目标组（EXP-049 固定 6 相机 `an008/an009/an010/et000/et003/et004`）在可用集合上比较并注明。
- **GT-free 跨解 spread**：逐分量 Umeyama Sim(3) 对齐到公共参考 = EXP-041 C1 det CSV 位姿（4-run replay 用各自 det 参考），中心 spread = 逐相机对齐后坐标 RMS 离散 / 参考场景 RMS 半径，旋转 spread = 对齐旋转 `R→R Qᵀ` 后相对首个解的 geodesic RMS；SBW/C1 5-seed spread 已按存档复算校验。
- **Horn 诊断（EXP-047 扩展）**：对每对（COLMAP attempt vs SBW det / C1 det）逐场景：先仅用共同相机中心做 GT-free Umeyama 把 COLMAP 对齐到参考方法世界系（保证反事实同坐标系；验证对齐后 COLMAP 独立 Horn 残差不变，max gap ≤2.4e-14 m），再 `metric.register_by_Horn` 复算每阈值最佳三元组、命中、变换与逐相机残差；记录 12 个 scene×threshold 三元组切换、beyond 阈值交叉事件（方向、Horn 残差 A/B、三元组 A/B、变换相对尺度/旋转差、反事实 `T_A·u_A`、`T_A·u_B`（仅 B 位姿）、`T_B·u_A`（仅 B Horn 变换）、`T_B·u_B`、相机 GT abs/rel/rot 误差、对齐后位姿位移）。

### 1.3 COLMAP simple-radial 协议（运行前固定，无调参）
- 每次 attempt 全新目录 `EXP-051_tmp/colmap_attempt{r}_try{tr}/` 与全新 `colmap.db`：`h5_to_db.add_keypoints(db, work/featureout/ETs, data/raw/train/ETs, "", "simple-radial", False)` + `add_matches`（只读引用 h5，未触碰源 `work/featureout/ETs/colmap.db`/`colmap_rec_aliked`）。
- 验证：`pycolmap.match_exhaustive(db, sift_options=SiftMatchingOptions(num_threads=4))`，其余默认。
- Mapping：`pycolmap.IncrementalPipelineOptions()` 默认 + `min_model_size=3, max_num_models=25, num_threads=4`；每 attempt 独立子进程隔离；预注册 **3 次 fresh attempts**（若 worker 失败记录并在新 DB 上最多重试同 index 一次；实际 0 失败、0 重试）。
- 主提交规则 = run_local 等价：按返回 maps 顺序 `map_selection=overwrite` 池化所有注册图位姿，未注册写出 `outliers` NaN；在最终 DB 上执行 run_local `compute_graph_clusters_auto` 等价逻辑（`min_modularity=0.35, min_threshold=30, max_threshold=500`）给注册图赋 GT-free cluster 标签（不在大分量的注册图按 run_local 同样写 outliers NaN）。Secondary 对照「仅最大 map」同步评分；本次三次均只有 1 map，二者完全相同。
- 记录每个 map 的相机参数、注册图、points3D、track 长度、观测数、独立按 SIMPLE_RADIAL 投影公式重算的逐观测残差（与 `Point3D.error`/`compute_mean_reprojection_error` 分开记录）、DB tvg 非零对/内点、LM 线性求解失败日志行数、耗时。

### 1.4 预注册判定
- `diagnostic_complete` 需全部满足：基线核对通过；≥2（预注册 3）COLMAP attempts 有效评测；三方同集合对比完整；模型/数据层对比完整；Q1–Q3 回答与 1–2 方向；tmp 清理且受保护/源文件哈希与 mtime 前后一致。否则 `incomplete_partial` 并如实报告原因。**不以分数提升为成功标准。**

---

## 2. 基线与评估口径核对（全部通过）

| 成员（来源 CSV） | sha256 前 16 | 官方 metric（score/mAA/cluster%, A/52） | absMed / absRMS (mm) | relMed / relRMS (%) | rotMed (°) | 判定 |
|---|---|---|---:|---:|---:|---|
| C1 det（EXP-041） | `4087ba46ed20111c` | 57.5342 / 40.3846 / 100，A=21 | 25.166 / 36.090 | 0.5710 / 0.8717 | 0.2996 | ✅ |
| C1 101 | `6615eddfe7095837` | 57.5342 / 40.3846 / 100，A=21 | 21.560 / 30.523 | 0.4987 / 0.7496 | 0.3220 | ✅ |
| C1 202 | `5817429894a3a895` | 51.4286 / 34.6154 / 100，A=18 | 27.370 / 32.806 | 0.6230 / 0.7917 | 0.3437 | ✅ |
| C1 303 | `5d3040cec4793b54` | 55.5556 / 38.4615 / 100，A=20 | 21.322 / 33.479 | 0.5162 / 0.8243 | 0.2837 | ✅ |
| C1 404（EXP-049） | `169d6fbffcc0ce67` | 47.0588 / 30.7692 / 100，A=16 | 25.278 / 37.161 | 0.5735 / 0.8913 | 0.4117 | ✅ |
| C1 505 | `574f52bb15907edd` | 53.5211 / 36.5385 / 100，A=19 | 24.826 / 33.497 | 0.6093 / 0.8111 | 0.4221 | ✅ |
| SBW det（EXP-048） | `81271fd4a5b0bb8f` | 57.5342 / 40.3846 / 100，A=21 | 24.953 / 35.674 | 0.5887 / 0.8610 | 0.3282 | ✅ |
| SBW 101 | `63730a19cad44b4a` | 61.3333 / 44.2308 / 100，A=23 | 20.745 / 29.915 | 0.4707 / 0.7337 | 0.3182 | ✅ |
| SBW 202 | `e0b894dd808a71f1` | 53.5211 / 36.5385 / 100，A=19 | 26.025 / 31.699 | 0.6183 / 0.7660 | 0.3511 | ✅ |
| SBW 303 | `1474d78513acc286` | 55.5556 / 38.4615 / 100，A=20 | 22.978 / 32.956 | 0.5213 / 0.8107 | 0.2645 | ✅ |
| SBW 404（EXP-049） | `080f13fce5d03351` | 49.2754 / 32.6923 / 100，A=17 | 24.518 / 36.030 | 0.5563 / 0.8649 | 0.4147 | ✅ |
| SBW 505 | `b2e6fc67bb562dd6` | 55.5556 / 38.4615 / 100，A=20 | 24.848 / 32.774 | 0.6112 / 0.7935 | 0.4283 | ✅ |

- 12/12 CSV sha256 与存档匹配；`EXP-048_submission_C1_det_repro.csv` 与 EXP-041 C1 det sha 相同；官方 `metric.score` 与 breakdown 交叉校验 12/12 通过（score/mAA/clusterness/A 与存档差 **0.0**）；`abs_med/abs_rms/rel` 最大差 2.81e-9 m / 7.92e-10；`rot_median` 最大差 2.75e-6°。
- 逐相机存档字段检查（存档含 `per_camera` 的 8 个成员：SBW det/101/202/303/404/505、C1 404/505）全部通过：最大差 abs 6.34e-9 m、rel 1.62e-9、rot 7.37e-6°（C1 det/legacy 3 seeds 的 EXP-041 JSON 无 `per_camera` 字段，已核对其整体中心/旋转与 CSV 一致）。
- 5-seed 均值核对：SBW score 55.0482 vs 存档 55.0482（差 <1e-9）、mAA 38.0769、relRMS 0.79376226% vs 0.79376227%（差 2.4e-9 pp）、absMed 23.82291 vs 23.82291 mm（差 3.0e-7 mm）；C1 5-seed 53.0197 / 36.1538 / relRMS 0.8136%、absMed 24.07090 mm（差 6.4e-7 mm）；std 与存档一致。
- GT-free spread 复算：EXP-048 C1 4-run 差 0；SBW 4-run 差 3.75e-7 mm / 4.41e-8 pct / 3.76e-8°；EXP-049 C1/SBW 5-run 差 0（浮点 5.6e-17）；C1 det 场景尺度 comp0 0.852254 m / comp1 0.771600 m。

---

## 3. COLMAP simple-radial 3 次独立 fresh attempt

### 3.1 构建、RANSAC、mapping、注册与聚类

| attempt | DB 构建 (s) | RANSAC (s) | mapping (s) | maps | 注册图（map 内，含离群） | 主提交 GT 位姿 | 缺失 GT 相机 | tvg 非零对 / 内点 | 图聚类 auto | LM 失败行 |
|---:|---:|---:|---:|---:|---|---:|---|---:|---|---:|
| 1 | 0.176 | 0.174 | 16.785 | 1 [21 图，7547 点] | 21/22（19 GT +2 离群） | 19/19 | 无 | 143 对 / 68,023 | thr=74, 2 场景, 3 outliers, mod 0.4738 | 50 |
| 2 | 0.180 | 0.169 | 43.089 | 1 [20 图，4994 点] | 20/22（19 GT +1 离群） | 19/19 | 无 | 143 对 / 68,024 | thr=74, 2 场景, 3 outliers, mod 0.4739 | 33 |
| 3 | 0.171 | 0.174 | 40.206 | 1 [21 图，5238 点] | 21/22（18 GT +3 离群） | 18/19 | `et_et008.png` | 144 对 / 68,050 | thr=74, 2 场景, 3 outliers, mod 0.4737 | 3 |

- 所有 attempt 均一次成功（无 worker 失败/重试）；worker wall 17.86 / 44.08 / 41.19 s。每 worker 日志均仅 4 个 `Creating SIFT CPU feature matcher`（`num_threads=4` 生效），无 Aborted/Check failed。
- 初始 DB 检查：22 相机 model 2 `SIMPLE_RADIAL`、每图独立、初始 `[1.2·max(W,H), W/2, H/2, 0.1]`（`h5_to_db` 默认先验，22 图 5 种分辨率）；DB build/import 无异常。mapping 后 tvg 与 RANSAC 后完全相同（未重写 tvg）。
- 三次均 1 个 map，secondary「仅最大 map」与主提交逐项相同（score/A/poses 全都一致）；主提交格式 22 行（19/19/18 有效位姿 + 3/3/4 个 `outliers` NaN），全部通过 `metric.read_csv` 与官方评分。图聚类 auto 在三次均输出 `threshold=74, scenes=2, outliers=3, modularity≈0.4736–0.4739`（10 图 `another_ET` + 9 图 `ET`，3 张离群图不在大分量所以即便被注册也按 run_local 语义写为 outliers）。attempt3 的 `et_et008` 确实不在 map 中（18 GT + 3 离群 = 21 图），因此该行写为 NaN；auto 聚类标签在 DB 全部图上计算（10 图 `another_ET` + 9 图 `ET`），只在已注册且有标签的图上赋场景，clusterness 仍 100%（missing 不扣纯度，mAA 分母仍固定 52）。

### 3.2 每次 metric、Horn 命中与连续误差（GT eval-only）

| attempt | score% | mAA% | cluster% | A/52 | 逐场景 beyond（ET / another_ET） | ET hits（6 阈值） | another_ET hits（6 阈值） | absMed / absRMS (mm) | relMed / relRMS (%) | rotMed / rotRMS (°) | n_est |
|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| 1 | **63.1579** | **46.1538** | 100 | 24 | 8 / 16 | 1,3,3,4,5,8 | 3,5,6,6,7,9 | 23.893 / 30.976 | 0.5435 / 0.7524 | 0.1287 / 0.1389 | 19 |
| 2 | **55.5556** | **38.4615** | 100 | 20 | 3 / 17 | 1,2,3,3,4,5 | 3,5,6,6,8,9 | 23.043 / 42.256 | 0.5417 / 0.9947 | 0.1764 / 0.2477 | 19 |
| 3 | **63.1579** | **46.1538** | 100 | 24 | 8 / 16 | 2,3,4,4,5,7 | 3,4,6,6,7,9 | 19.244 / 30.793 | 0.4903 / 0.7778 | 0.1473 / 0.1522 | 18 |
| **均值±std(ddof=0)** | **60.6238±3.5838** | **43.5897±3.6262** | 100 | 22.67 | — | — | — | 22.060±2.021 | 0.5252 / 0.8416 | 0.1508 / 0.1797 | — |

- 分场景连续误差（自身估计集合）：
  - attempt1：ET n=9 relMed/relRMS 0.5435/0.6773%，rotMed 0.0956°；another_ET n=10 0.4947/0.8141%，rotMed 0.1632°。
  - attempt2：ET n=9 1.1506/**1.1714%**（ET 尾部差），rotMed 0.2262°；another_ET n=10 0.4638/**0.8031%**，rotMed 0.1556°。
  - attempt3：ET n=8 0.4606/0.7091%，rotMed 0.1265°；another_ET n=10 0.4903/0.8287%，rotMed 0.1655°。
- 分支核对：attempt1/3 为高分支（score 63.16/46.15，A=24）；attempt2 为低分支（55.56/38.46，A=20；ET 场景 relRMS 1.17%、ET beyond 仅 3）。三次分数 55.56–63.16 全在历史 simple-radial 实际出现范围内（历史 8 次 49.28–64.94；EXP-023 固定 pristine 3 次 61.33/63.16/61.33 均值 61.94±1.05；EXP-025 61.33/59.46 均值 60.40；EXP-027 fresh 3 次 49.28/64.94/61.33 均值 58.51±8.20）；本次 3 次均值 60.62/43.59 落在历史分布中，结构完整、无损坏（每个 attempt 均 1 map、图聚类正常、GT 场景 18–19/19 注册）。与历史某次随机分支不要求一致，本次未挑分支（3 次按预定全部报告）。

### 3.3 内参/点/观测/重投影（逐 attempt，GT19 仅限有效提交相机统计）

| attempt | 有效 GT 相机 | f_px 中位（范围） | f/f0 中位（范围） | k 中位（范围） | cx/cy 偏离中心 | points3D | 观测数（GT19 / 全部） | track len 中位/mean/p90/max | 观测残差 median / RMS / p90 / max (px) | track RMS 中位/RMS |
|---:|---:|---|---|---|---|---:|---|---|---|---|
| 1 | 19 | 559.54 (544.3–679.9) | 0.7286 (0.7087–0.8853) | −0.0005 (−0.1335–+0.0207) | 0 / 0 px | 7,547 | 41,948 / 42,037 | 4 / 5.57 / 11 / 40 | 0.724 / 1.274 / 2.219 / 3.97 | 0.657 / 1.029 |
| 2 | 19 | 560.56 (545.6–672.7) | 0.7299 (0.7104–0.8760) | +0.0006 (−0.1514–+0.0230) | 0 / 0 px | 4,994 | 31,471 / 31,519 | 5 / 6.31 / 13 / 38 | 0.854 / 1.385 / 2.387 / 4.00 | 0.831 / 1.152 |
| 3 | 18 | 558.87 (544.3–680.3) | 0.7277 (0.7087–0.8859) | +0.0007 (−0.1265–+0.0215) | 0 / 0 px | 5,238 | 32,007 / 32,129 | 5 / 6.13 / 12 / 39 | 0.800 / 1.329 / 2.286 / 4.00 | 0.763 / 1.094 |

- 离群图相机（不计入 GT 指标，仅诊断）：attempt1 注册 2 个离群图相机（f/f0 1.155、0.336；k −0.414、−0.123）；attempt2 注册 1 个离群图相机 `outliers_out_et001`（f/f0 0.2998 刚低于 0.3 历史极端阈值，k −0.058）；attempt3 注册 3 个离群图相机（f/f0 0.444–1.139，k −0.184…−0.044）。本次 GT 19 相机无发散，所有 `f/f0` 0.709–0.886、|k|≤0.151；离群图相机仅轻度/边界漂移，未出现历史 EXP-023/027 中 k 达 1e4 量级的极端值（属于随机分支差异）。
- 残差为脚本按 COLMAP SIMPLE_RADIAL 公式独立重算的逐观测像素误差（已用 `Camera.img_from_cam` 验证公式一致）；`pycolmap` 的 `compute_mean_reprojection_error`（=点误差字段均值）为 0.7595/0.8740/0.8268，数值量级不同但趋势一致（COLMAP 内部字段为 point error；报告采用独立重算的观测级 RMS/median 便于与 SBW 观测 RMS 比较）。

---

## 4. 三方系统对比（SBW/C1 vs COLMAP）

### 4.1 Metric 汇总

| 方法 | score% | mAA% | cluster% | A/52 | absMed (mm) | absRMS (mm) | relMed (%) | relRMS (%) | rotMed (°) | rotRMS (°) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 det | 57.5342 | 40.3846 | 100 | 21 | 25.166 | 36.090 | 0.5710 | 0.8717 | 0.2996 | 0.3450 |
| SBW det | 57.5342 | 40.3846 | 100 | 21 | 24.953 | 35.674 | 0.5887 | 0.8610 | 0.3282 | 0.3529 |
| C1 5-seed 均值 | 53.0197 | 36.1538 | 100 | 18.8 | 24.071 | 33.493 | 0.5641 | 0.8136 | 0.3566 | — |
| **SBW 5-seed 均值** | **55.0482** | **38.0769** | 100 | **19.8** | 23.823 | 32.675 | 0.5555 | 0.7938 | 0.3554 | — |
| COLMAP attempt1 | **63.1579** | **46.1538** | 100 | **24** | 23.893 | 30.976 | 0.5435 | 0.7524 | 0.1287 | 0.1389 |
| COLMAP attempt2 | 55.5556 | 38.4615 | 100 | 20 | 23.043 | 42.256 | 0.5417 | 0.9947 | 0.1764 | 0.2477 |
| COLMAP attempt3 | **63.1579** | **46.1538** | 100 | **24** | 19.244 | 30.793 | 0.4903 | 0.7778 | 0.1473 | 0.1522 |
| **COLMAP 3 次均值** | **60.6238±3.5838** | **43.5897±3.6262** | 100 | **22.67** | 22.060±2.021 | 34.675±5.361 | 0.5252 | 0.8416 | **0.1508** | 0.1796 |
| COLMAP 3 次均值（配对共有 18 相机） | — | — | — | — | 20.960 | 34.009 | 0.5299 | **0.8569** | **0.1447** | 0.1703 |
| 参照：SBW 5-seed（配对 18 相机） | — | — | — | — | 20.735 | 30.378 | 0.5233 | **0.7685** | 0.3254 | 0.3696 |
| 参照：SBW det（配对 18 相机） | — | — | — | — | 23.642 | 32.717 | 0.5957 | **0.8267** | 0.2784 | 0.3220 |
| 历史 COLMAP simple-radial（EXP-023 固定 DB 3 次） | 61.94±1.05 | 44.87±1.11 | 100 | — | — | — | — | — | — | — |
| 历史 COLMAP simple-radial（EXP-027 fresh DB 3 次） | 58.51±8.20 | 41.67±8.01 | 100 | — | — | — | — | — | — | — |

- 差距量（COLMAP 3-attempt 均值 − SBW det）：score **+3.0896pp**、mAA **+3.2051pp**（ΔA=+1.667 hits）；rotMed **−0.1774°**（约 −54%）；配对共有 18 相机 relRMS **+0.0302pp（COLMAP 更差 3.7%）**、absRMS +1.29 mm（更差）、absMed −2.68 mm（更好）、relMed −0.0658pp（更好）。
- 差距量（COLMAP 3-attempt 均值 − SBW 5-seed 均值）：score **+5.5756pp**、mAA **+5.5128pp**（ΔA=+2.867 hits）；rotMed **−0.2046°**（−58%）；配对 18 相机 relRMS **+0.0884pp（COLMAP 更差 11.5%）**、absRMS +3.63 mm（更差）、absMed +0.225 mm（略差）、relMed +0.0066pp（略差）。
- 与历史 61.94/44.87 的 6.9/6.8pp 差相比：本次 fresh COLMAP 3 次均值 60.62/43.59 距 SBW det 3.09/3.21pp、距 SBW 5-seed 5.58/5.51pp；历史固定 pristine DB 高分 61.94 高于本次 fresh 均值，提示「历史参考分数」本身含固定 DB/分支选择因素，应同时看分布（本次三次 55.56–63.16 已在历史区间内）。

### 4.2 Horn 命中与三元组/阈值边界诊断（EXP-047 口径）

每对比较（先 GT-free Umeyama 将 COLMAP 对齐到参考方法世界系；对齐后 COLMAP 自身 Horn 残差 vs 独立计算最大差 ≤2.4e-14 m）：

| 比较对 | A 总量（参考） | B 总量（COLMAP） | ΔA（B−A） | 12 个 scene×thr 三元组切换 | 交叉事件数 | 唯一交叉相机数 | 方向 out→in / in→out | 主导幅度：Horn / Pose（事件数） | 交叉相机 GT abs 方向一致 |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| att1 vs SBW det | 21 | 24 | **+3** | 12/12 | 21 | 12/19 | 12 / 9 | 10 / 11 | 15/21 |
| att2 vs SBW det | 21 | 20 | **−1** | 12/12 | 27 | 13/19 | 13 / 14 | 11 / 16 | 23/27 |
| att3 vs SBW det（共有 18 相机） | 20* | 24 | **+4***（官方 +3） | 12/12 | 24 | 10/18 | 14 / 10 | 7 / 17 | 20/24 |
| att1 vs C1 det | 21 | 24 | +3 | 12/12 | 19 | 12/19 | 11 / 8 | 7 / 12 | 13/19 |
| att2 vs C1 det | 21 | 20 | −1 | 12/12 | 25 | 12/19 | 12 / 13 | 11 / 14 | 21/25 |
| att3 vs C1 det（共有 18 相机） | 20* | 24 | +4*（官方 +3） | 12/12 | 22 | 10/18 | 13 / 9 | 5 / 17 | 18/22 |

\* attempt3 缺 `et_et008`，共有 18 相机上 SBW/C1 det 少 1 个 beyond 命中（官方 A=21、共有 A=20）；官方 COLMAP A=24 vs SBW det 官方 A=21 为 +3，共有集合差为 +4。所有配对均发生 **全部 12 个场景×阈值最佳三元组切换**（如 attempt1 vs SBW：ET 0.04m 三元组 `et003/et005/et008 → et000/et002/et005`；another_ET 0.04m `an002/an006/an010 → an001/an006/an010`）。

逐场景命中 vs 连续中心 relRMS 对照（核心证据）：

| 场景 | SBW det hits(6) / beyond / relRMS | C1 det hits / beyond / relRMS | COL att1 hits / beyond / relRMS | COL att2 hits / beyond / relRMS | COL att3 hits / beyond / relRMS（n=8） |
|---|---|---|---|---|---|
| ET | 3,4,5,5,6,8 / 12 / 0.8276% | 3,3,5,5,6,8 / 12 / 0.8319% | 1,3,3,4,5,8 / **8** / **0.6773%** | 1,2,3,3,4,5 / **3** / **1.1714%** | 2,3,4,4,5,7 / **8** / **0.7091%** |
| another_ET | 1,4,4,4,5,8 / 9 / 0.8901% | 3,4,4,4,6,7 / 9 / 0.9061% | 3,5,6,6,7,9 / **16** / **0.8141%** | 3,5,6,6,8,9 / **17** / **0.8031%** | 3,4,6,6,7,9 / **16** / **0.8287%** |

- **ET 场景**：COLMAP attempt1/3 连续 relRMS（0.677%/0.709%）优于或等于 SBW det 0.8276% / SBW 5-seed ET 均值 0.7100%，但 Horn beyond 命中从 12 降至 8（−4），attempt3 与 SBW 5-seed 连续几乎相同（0.709 vs 0.710%）仍只有 8 hits（5-seed 均值 9.2）。这直接证明 ET 的 Horn 命中下降不是连续中心 RMS 变差，而是 Horn 三点 RANSAC 相似变换/三元组/阈值边界对形状差异的离散响应（旋转/局部相机几何变化即使很小也会改变最佳三元组和残差分布）。
- **another_ET 场景**：COLMAP beyond 16/17/16 vs SBW det 9（+7/+8/+7），同时连续 relRMS 0.803–0.829% 优于 SBW det 0.890% 与 5-seed 0.858% → 该场景命中提升有连续几何改善支持。
- **反事实示例**（详见 `EXP-051_results.json.three_way.horn_diagnostics` 与 `EXP-051_analysis.log`）：
  - attempt1 vs SBW det, ET 0.04m `et_et004`：in→out，Horn 残差 106.1→28.9 mm（跨阈），pose_only −31.95 mm、horn_only −44.10 mm（三元组切换，Horn 变换贡献更大）；该相机 GT abs 69.78→37.50 mm（真实大幅改善），但仍只表现为 1 个 hit 跨越。
  - attempt1 vs SBW det, ET 0.04m `et_et008`：out→in 反向，Horn 残差 37.4→82.0 mm，pose_only −5.56 mm、horn_only +49.23 mm（**仅 Horn 变换切换就把残差推高 49 mm**）；相机 GT abs 54.48→49.64 mm 略改善却丢失命中。
  - attempt1 vs SBW det, another_ET 0.04m `an006`：in→out，残差 36.6→85.3 mm，pose_only +21.08、horn_only +27.90 mm（对应 COLMAP 该相机 GT abs 57.0→77.8 mm 真实变差 +20.7 mm）。
  - attempt1 vs SBW det, another_ET 0.04m `an001`：out→in，残差 87.1→23.6 mm，pose_only −26.22、horn_only −36.81 mm，相机 GT abs 55.7→29.4 mm 真实大幅改善。
  - attempt2 的 ET 低分支：ET 连续 relRMS 1.1714%（真实变差），ET hits 从 12→3（−9），another_ET 真实改善（0.8031% vs 0.8901%）+8 hits，场景间大幅抵消净 −1 hit；最终 −1.923pp mAA/−2.09pp score（相对 SBW det）伴随 relRMS +0.134pp 变差、rotMed 仍更优（0.176° vs 0.328°）。
- **综合**：每 hit 1.923pp 的离散台阶使个别 ±1 hit 不能代表真实几何；本实验证实 (a) 三元组在方法间 12/12 全切换；(b) 交叉事件数（19–27）远大于净命中差（−1~+4），大量正反抵消；(c) 约四到五成事件中 Horn 变换/模型变化对残差变化的贡献超过相机几何变化；(d) ET 场景出现「连续 RMS 改善/持平但 hits 下降」。因此 **Q2：COLMAP 相对 SBW 的 metric 优势中，Horn 离散/阈值边界/三元组是重要（对均值差至少可与真实中心几何改善并列、局部甚至主导）成分；不能把 +3.1pp（det 对比）或 +5.6pp（5seed 对比）全部解释为连续几何优势。另一方面，another_ET 的命中增益与真实中心 RMS 改善方向一致，且旋转真实改善很大，所以也不是纯伪影。**

### 4.3 逐相机与逐场景连续几何（GT eval-only；单位 mm/%/°）

逐场景（自身集合）连续摘要：

| 方法 | ET relMed / relRMS (%) | ET rotMed (°) | another_ET relMed / relRMS (%) | another_ET rotMed (°) |
|---|---:|---:|---:|---:|
| C1 det | 0.5298 / 0.8319 | 0.394 | 0.7364 / 0.9061 | 0.218 |
| SBW det | 0.5661 / 0.8276 | 0.398 | 0.7173 / 0.8901 | 0.218 |
| SBW 5-seed 均值 | 0.5843 / 0.7100 | 0.433 | 0.5460 / 0.8575 | 0.232 |
| C1 5-seed 均值 | 0.5964 / 0.7274 | 0.435 | 0.5645 / 0.8783 | 0.234 |
| COL att1 | 0.5435 / 0.6773 | 0.096 | 0.4947 / 0.8141 | 0.163 |
| COL att2 | 1.1506 / 1.1714 | 0.226 | 0.4638 / 0.8031 | 0.156 |
| COL att3（ET n=8） | 0.4606 / 0.7091 | 0.126 | 0.4903 / 0.8287 | 0.166 |

逐相机总表（`T` = 低支持目标组 6 相机；`anXXX` = `another_et_another_etXXX.png`，`etXXX` = `et_etXXX.png`；COL 均值对 et008 仅有 2 个 attempt）：

| 相机 | c | T | SBW det abs/rel/rot | SBW 5-seed 均值 abs/rel/rot | C1 det abs | COL 均值 abs/rel/rot | COL 各 attempt abs (mm) |
|---|---:|:---:|---|---|---:|---|---|
| an001 | 0 |  | 55.70 / 1.419 / 0.280 | 51.96 / 1.32 / 0.329 | 56.78 | **26.10** / 0.66 / 0.162 | 27.4 / 23.0 / 27.8 |
| an002 | 0 |  | 10.58 / 0.270 / 0.158 | 15.65 / 0.40 / 0.209 | 11.29 | 16.97 / 0.43 / 0.136 | 17.1 / 16.4 / 17.4 |
| an003 | 0 |  | 47.62 / 1.213 / 0.239 | 47.82 / 1.22 / 0.237 | 47.55 | **20.61** / 0.53 / 0.107 | 21.7 / 19.1 / 21.1 |
| an004 | 0 |  | 12.28 / 0.313 / 0.170 | 14.70 / 0.37 / 0.212 | 12.03 | 15.68 / 0.40 / 0.172 | 15.0 / 16.6 / 15.5 |
| an005 | 0 |  | 10.50 / 0.268 / 0.348 | 9.20 / 0.23 / 0.390 | 10.78 | 13.54 / 0.35 / 0.161 | 13.4 / 14.0 / 13.2 |
| **an006** | 0 |  | 57.01 / 1.453 / 0.183 | 57.36 / 1.46 / 0.196 | 57.44 | **79.50** / 2.03 / 0.235 | 79.2 / 79.2 / 80.1 |
| an007 | 0 |  | 32.16 / 0.819 / 0.166 | 22.49 / 0.57 / 0.159 | 31.12 | **17.27** / 0.44 / 0.078 | 17.2 / 17.3 / 17.3 |
| **an008** | 0 | **T** | 6.51 / 0.166 / 0.197 | 10.86 / 0.28 / 0.193 | 5.25 | 7.50 / 0.19 / 0.116 | 7.5 / 8.2 / 6.8 |
| **an009** | 0 | **T** | 39.39 / 1.003 / 0.255 | 36.42 / 0.93 / 0.352 | 42.04 | **29.23** / 0.74 / 0.193 | 29.1 / 28.3 / 30.3 |
| **an010** | 0 | **T** | 24.15 / 0.615 / 0.328 | 21.25 / 0.54 / 0.497 | 26.69 | 29.69 / 0.76 / 0.211 | 28.8 / 29.3 / 30.9 |
| **et000** | 1 | **T** | 25.95 / 0.589 / 0.555 | 21.68 / 0.49 / 0.645 | 23.35 | 28.33 / 0.65 / 0.237 | 22.5 / 52.3 / 10.2 |
| et001 | 1 |  | 8.42 / 0.191 / 0.359 | 14.37 / 0.33 / 0.407 | 8.50 | 17.26 / 0.40 / **0.056** | 13.0 / 23.9 / 14.9 |
| et002 | 1 |  | 21.21 / 0.481 / 0.240 | 25.88 / 0.587 / 0.240 | 21.28 | 36.07 / 0.83 / 0.092 | 35.4 / 50.7 / 22.1 |
| **et003** | 1 | **T** | 38.76 / 0.879 / 0.412 | 36.49 / 0.828 / 0.463 | 41.16 | 40.85 / 0.95 / 0.251 | 24.0 / 67.8 / 30.8 |
| **et004** | 1 | **T** | 69.78 / 1.583 / 0.396 | 44.47 / 1.009 / 0.426 | 69.41 | **46.17** / 1.05 / 0.200 | 36.1 / 92.2 / 10.2 |
| **et005** | 1 |  | 22.45 / 0.509 / 0.398 | 18.21 / 0.413 / 0.404 | 22.89 | **46.11** / 1.08 / 0.073 | 28.1 / 62.1 / 48.2 |
| et006 | 1 |  | 17.79 / 0.404 / 0.367 | 17.05 / 0.387 / 0.380 | 18.00 | 17.63 / 0.40 / 0.170 | 23.9 / 22.6 / 6.4 |
| et007 | 1 |  | 24.95 / 0.566 / 0.474 | 29.26 / 0.664 / 0.522 | 25.17 | 28.79 / 0.69 / 0.150 | 21.6 / 17.3 / 47.5 |
| et008 | 1 |  | 54.47 / 1.236 / 0.667 | 47.29 / 1.073 / 0.774 | 55.10 | **34.00** / 0.77 / 0.327（2 次） | 48.9 / 19.1 / NA |

- 最差相机：SBW det 最差中心 `et004` 69.78 mm（5-seed 均值 44.47、C1 5-seed 45.83）；COLMAP 3 次均值最差中心 `an006` **79.50 mm**（三次稳定 79–80 mm，相对 SBW det/5-seed 57.0/57.4 明显变差），其次 `et005` 46.11（SBW 5-seed 18.21）、`et004` 46.17（但三次 36.1/92.2/10.2 波动很大）、`et003` 40.85（24.0/67.8/30.8）。COLMAP 最差旋转均值仍仅 ~0.24–0.33°（an006 0.235、et003 0.251、et008 0.327、et000 0.237），明显优于 SBW 最差旋转（et008 0.667/0.774、et000 0.555/0.645、et007 0.474/0.522）。
- 对总体差距贡献最大的相机：
  - COLMAP 相对 SBW det 改善最大：`an001`（−29.6 mm，rel 1.42→0.66%，rot −0.118°）、`et004`（−23.6 mm 均值，rel 1.58→1.05%，rot −0.196°）、`an003`（−27.0 mm，rel 1.21→0.53%，rot −0.132°）、`et008`（−20.5 mm，rel 1.24→0.77%，rot −0.34°，仅 2 次）、`an007`（−14.9 mm，rot −0.088°）、`an009`（−10.2 mm，rot −0.062°）；均为高/中支持或 ET 中支持相机。
  - COLMAP 相对 SBW det 变差最大：`an006`（+22.5 mm，rel 1.45→2.03%，rot +0.052°）、`et005`（+23.7 mm，rel 0.51→1.08%，rot −0.324°）、`et002`（+14.9 mm，rel 0.48→0.83%，rot −0.148°）、`an010`（+5.5 mm，rel 0.62→0.76%，rot −0.117°）、`et000`（+6.7 mm vs SBW 5seed，rot −0.117°）、`et007`（+3.8 mm vs SBW det，但 rot −0.324°）。
  - 逐相机相对误差平方差（未配对均值，仅用于排序；`three_way.gap_contribution_rel_sq`）：负向（COLMAP 更好）前 6 = an001、et004、an003、et008、an007、an009；正向（COLMAP 更差）前 6 = an006、et005、et002、an010、et007、et003。注意该未配对求和受 attempt3 缺 et008 与均值非线性影响，整体结论以配对 18 相机统计为准。
- 低支持目标组（6 相机，全部 attempt 均完整覆盖）：
  - 3-attempt 均值 abs 30.30 mm / rel 0.725% / rot 0.201°；per-attempt abs 24.64 / 46.34 / 19.90 mm。
  - 对照 SBW det 34.09 mm / 0.806% / 0.357°；SBW 5-seed 均值 **28.53 mm / 0.679% / 0.429°**；C1 det 34.65 / 0.821% / 0.346°；C1 5-seed 30.36 / 0.724% / 0.431°。→ COLMAP 目标组中心仅略优于 C1 5-seed、但比 SBW 5-seed 差 6.2%（rel 差 6.8%），旋转显著更优；非目标 13 相机：COLMAP 28.26 mm vs SBW det 28.86 / SBW 5-seed 28.56（略优），rot 0.143° vs 0.311/0.343°。
  - 目标组逐相机（SBW 5-seed / COL 均值 abs mm）：an008 10.86→7.50（好）、an009 36.42→29.23（好）、an010 21.25→29.69（差）、et000 21.68→28.33（差）、et003 36.49→40.85（差）、et004 44.47→46.17（略差，且 COL 三次 36.1/92.2/10.2 极不稳）。

### 4.4 GT-free 跨解 spread（对齐到 C1 det 参考；距离单位 mm，相对% 与旋转°）

| 分组（相机数） | C1 5-seed rel% / mm / rot° | SBW 5-seed rel% / mm / rot° | SBW 5-seed 同集合* | COLMAP 3 attempts rel% / mm / rot° | COLMAP / SBW5(同集合) 比值 |
|---|---|---|---|---|---|
| 全部 19（COL 共有 18*） | 0.1868 / 1.497 / 0.2161 | 0.1859 / 1.490 / 0.2174 | 0.1820 / 1.463 / 0.2269 | **0.2664** / **2.068** / **0.3812** | **1.464 / 1.413 / 1.680** |
| 低支持目标组 6 | 0.2936 / 2.352 / 0.2373 | 0.2864 / 2.295 / 0.2436 | 0.2832 / 2.271 / 0.2532 | **0.4227** / **3.272** / **0.4652** | **1.492 / 1.441 / 1.837** |
| 非目标（COL 12* / SBW 13） | 0.1375 / 1.102 / 0.2063 | 0.1395 / 1.119 / 0.2053 | 0.1313 / 1.059 / 0.2137 | **0.1883** / **1.465** / **0.3392** | **1.434 / 1.383 / 1.587** |

\* COLMAP attempt3 缺 `et_et008`（非目标相机），因此 COLMAP spread 在 18 个三 attempt 共有相机上计算；表内「SBW 5-seed 同集合」为在相同 18/6/12 相机上复算的对照。4-seed spread（det+101/202/303）已复算与 EXP-048 一致：C1 0.1680%/1.350 mm/0.2235°，SBW 0.1702%/1.367 mm/0.2330°（略低于 5-seed 因 seed 集不同）。

- COLMAP **attempt 间 spread 明显大于 SBW/C1 5-seed spread**（1.4–1.8×），目标组最大（rel 0.423% vs 0.286%）；COLMAP spread 主要集中在 ET 相机：`et004` 8.81 mm/1.142%/0.916°、`et003` 6.69/0.867/0.812、`et002` 4.86/0.630/0.790、`et005` 4.24/0.550/0.792、`et000` 3.47/0.450/0.975、`et007` 3.57/0.463/0.764；another_ET 相机均 ≤0.56 mm/0.066%/0.034°。即 COLMAP 的低分支/高分支差异几乎全部来自 ET 场景的 mapping 随机分支（与 attempt2 ET relRMS 1.17% 一致）；其旋转 spread 大是因为按中心 Umeyama 对齐的 gauge 受中心形状误差影响（各 attempt 独立按旋转 Kabsch 对 GT 的旋转误差仍远小于 SBW）。SBW/C1 5-seed 的 spread 来自不同 track 子集 + S3 共享初始化，机制不同，数值比较仅作稳定性参考。

### 4.5 模型/数据层对比（SBW 存档 vs COLMAP 重建）

| 指标 | SBW det / 5-seed | COLMAP att1 / att2 / att3 |
|---|---|---|
| 相机模型/自由度 | per-image sqc 径向 f+k（19 相机分量内），cx/cy 固定 prior | per-image `SIMPLE_RADIAL` f+k（22 独立相机，GT19 统计），cx/cy 固定中心（`ba_refine_principal_point=False`） |
| `f/f0_prior`（f0=1.2·max(W,H)） | det 中位 0.7235，范围 0.6965–0.908；5-seed 中位 0.721–0.724，范围 0.697–0.914 | att1 中位 0.7286 (0.7087–0.8853)；att2 0.7299 (0.7104–0.8760)；att3 0.7277 (0.7087–0.8859) |
| `k` | det [−0.1313, +0.0181]，中位 −0.0174（comp0 近 0，comp1 ≈−0.11~−0.13）；5 seeds [−0.1460,+0.0166] | att1 [−0.1335,+0.0207] 中位 −0.0005；att2 [−0.1514,+0.0230] 中位 +0.0006；att3 [−0.1265,+0.0215] 中位 +0.0007 |
| cx/cy 相对中心 | 0 / 0 px（Kinfo prior） | 0 / 0 px（19 GT 相机全部严格 W/2,H/2） |
| tracks/points | 4,000 tracks（2000/分量）；5 seeds 同 | 7,547 / 4,994 / 5,238 points3D |
| 观测数 | det 18,788（10097+8691）；5 seeds 15,688–15,866 | 全部 42,037 / 31,519 / 32,129；GT19 场景 41,948 / 31,471 / 32,007（离群图观测仅 89/48/122） |
| track 长度 | 范围 3–9，det mean 4.70（5.05/4.35），中位 4–5 | median 4 / 5 / 5；mean 5.57 / 6.31 / 6.13；p90 11 / 13 / 12；max 40 / 38 / 39 |
| 每图观测 | det min/med/max 161/1205/1585（comp0）、539/1072/1224（comp1） | min 669 / 664 / 598；med 2400 / 1597 / 2015；max 2912 / 2911 / 2905 |
| 未加权观测残差 | det obs RMS 1.897/2.650 px（两分量）；median 0.610/0.423；p90 1.60/1.55；max 65.6/68.2；>8px 0.436%/1.128% | 独立重算 obs RMS 1.274 / 1.385 / 1.329；median 0.724 / 0.854 / 0.800；p90 2.219 / 2.387 / 2.286；max 3.97 / 4.00 / 4.00；>8px 0 |
| 加权/过滤后重投影 | 加权 obs RMS det 1.226/1.377 px；加权 track RMS 1.222/1.312 px | pycolmap point field mean 0.7595 / 0.8740 / 0.8268；track RMS 中位 0.657/0.831/0.763，RMS 1.029/1.152/1.094 |
| 离群图相机 | SBW 不纳入离群图（仅 19 GT 节点） | 注册 2/1/3 个离群图（f/f0 0.30–1.16，k −0.414…+0.230） |

- **内参/径向自由度**：COLMAP 与 SBW 的最终 `f/f0_prior`、`k` 分布几乎同构（中位 f/f0≈0.728 vs 0.723；k 都呈 ET 分量更负 ~−0.13、another_ET 近 0；主点都严格固定中心）。这否定了「COLMAP 多/不同内参自由度」作为主要解释。
- **轨迹/点/观测**：COLMAP 观测数 1.67–2.23× SBW（排除离群图后仍 1.67–2.23×），每图观测数中位 1.6–2.4k vs SBW 1.1–1.2k，点/tracks 1.25–1.89×，且 track 更长尾；这些是强相关的结构差异，可能增强几何约束/覆盖并使 BA 更稳定（尤其旋转），但本实验为 3 个随机 branch 的观察性关联，且分支间点数量与分数非单调（attempt3 5238 点也达 A=24；attempt2 4994 点低分；历史失败调试运行曾出现 7600 点 22 图全注册 64.94 分支），不能据此单独断言因果。
- **重投影质量**：COLMAP 没有超过 4px 的观测残差（`filter_max_reproj_error=4px` 与增量过滤直接截尾），RMS 1.27–1.38 px；SBW 保留全部观测、soft_l1 允许长尾（max 65–68 px，>8px ~0.4–1.1%，但中位数 0.42–0.61 px 反而更低）。COLMAP 的「有界残差」比 SBW 的「低中位+重尾」更接近其中心/分支稳定性，是可检验假设（方向 D2）。

---

## 5. 问题回答与下一算法建议

### 5.1 对 Q1–Q3 的直接回答
- **Q1**：**是，但分维度**。COLMAP simple-radial 在**旋转**上对 SBW 有稳健、大幅的真实连续优势：三次 rotMed 0.129–0.176°（均值 0.151°）vs SBW det 0.328° / SBW 5-seed 0.355°（约 2.2–2.4× 更低），所有 attempt/场景一致；但 mAA 仅评估中心，旋转优势不直接进 metric。**中心**仅在 COLMAP 高分支（attempt1/3 relRMS 0.752/0.778%）优于 SBW det 0.861%，低分支 attempt2（0.995%）明显更差；按共同 18 相机配对，3-attempt 均值 relRMS 0.857% 差于 SBW det 0.827% 与 SBW 5-seed 0.769%，absMed 20.96 mm 与 SBW 5-seed 20.74 接近；目标组中心 30.30 mm 差于 SBW 5-seed 28.53。中心改善高度非均匀：`an001/an003/an007/an009/et004/et008` 改善大，`an006/et005/et002/an010/et000` 变差。
- **Q2**：metric gap **按定义为 beyond hits 的整数差**：COLMAP 3 次均值 vs SBW det +3.09pp score/+3.21pp mAA = ΔA +1.667 hits（+3/−1/+3）；vs SBW 5-seed +5.58/+5.51pp = ΔA +2.867 hits。Horn 诊断显示三元组 12/12 全切换、19–27 交叉事件/对（正反都有）、约 40–55% 事件 Horn 变换主导幅度、ET 场景命中下降而连续 RMS 改善/持平（attempt1 ET 0.677% vs SBW 0.828% 却 8 vs 12 hits；attempt3 0.709% vs SBW5 0.710% 却 8 vs 9.2 hits），another_ET hits 提升（16–17 vs 9）伴随真实 relRMS 改善（0.803–0.829% vs 0.890%/0.858%）。因此离散 Horn/三元组/阈值边界贡献**显著且不能被当作真实几何**；不能把 +3.1/+5.6pp 全部归因于连续中心几何提升。但 another_ET 连续改善与旋转大幅改善是真实的，非纯 artifact。
- **Q3**：内参/径向参数分布几乎相同，**不是原因**；COLMAP 关联特征为 **更多 tracks/观测（1.67–2.23×）+ 有界重投影残差（≤4px，RMS 1.27–1.38 px）+ 增量 RANSAC/local-global BA 流程**；但 mapping 随机分支极大（ET 场景主导低分支，COLMAP attempt 间 spread 1.4–1.8× SBW 5-seed），点数和分数非单调，故点密度/残差截尾是强相关候选而非已证因果；SBW 的主要短板是旋转精度、中心尾部（极端相机）与跨 seed 稳定性，COLMAP 的主要短板是 ET 分支方差与 `an006/et005/et002` 等系统性中心偏差。

### 5.2 下一实验建议（均可证伪、单变量；需另行预注册，本实验未实现）
1. **D1：观测/轨迹密度单变量** —— 保持 SBW 的 sqc per-image f+k、S1–S3、V2/SBW 权重公式、soft_l1/优化器/边界/收敛判据全部不变，仅把每分量轨迹数由固定 top-2000 改为更高固定预算（如 4000/分量）或全质量合格池（单变量＝轨迹池上限）。评估 det + 5 seeds（或至少 det+3 seeds）：预测若密度是关键，relRMS/absRMS 与低支持目标组跨 seed spread 改善、Horn 命中/多 seed 均值提升且 S4 严格收敛；若无改善/恶化或 cap/权重副作用，则密度非主因。需预注册检查收敛/覆盖/权重 guard，并记录同 observed pipeline 成本。
2. **D2：4px 残差硬截尾/过滤单变量** —— 保持轨迹池、相机模型、SBW 权重与优化器不变，仅在 S3 后按当前解对观测残差 >4px 的观测剔除（保留每 track ≥2 obs，否则删该 track；或与 4px vs 8px 阈值对照）后用同 S4 预算重新优化；评估确定性 + 多 seed 的连续 relRMS/最差相机/跨 seed spread 与 Horn metric。预测若 COLMAP 的有界残差尾部是主因，4px 截尾应降低尾部相机误差与跨 seed spread 并改善/稳定 center relRMS；若退化或只改变离散 hits 而不改善连续误差，则尾部截尾非主因（与历史 B1 8px/cap800 不同：此处为 4px 且不改预算）。

---

## 6. 判定、完整性、清理、资源与异常

### 6.1 预注册判据核对（`verdict=diagnostic_complete`）

| 判据 | 结果 | 判定 |
|---|---|---|
| `baseline_verification_passed` | 12/12 CSV sha、官方 metric 差 0、中心/旋转差 ≤2.8e-9 m/2.75e-6°、逐相机 8/12 存档差 ≤6.3e-9 m/7.4e-6°、5-seed/legacy 均值与 4 项 spread replay 全过 | ✅ |
| ≥2（预注册 3）COLMAP attempts 成功 | 3/3 valid，无失败/重试 | ✅ |
| 三方同图像集合对比完整 | SBW det/5-seed、C1 det/5-seed、COLMAP 3 attempts 的 metric/Horn/连续中心/旋转/逐相机/分组/spread/内参/轨迹/重投影全部完成；attempt3 缺 et_et008 同时报 own 与共有 18 相机配对 | ✅ |
| 所有 branch/异常如实记录 | 3 次均 1 map，已报告全部注册/缺失/聚类/指标/日志/离群相机参数；attempt2 低分支、attempt3 缺 et008 均保留 | ✅ |
| `model_data_comparison_complete` | COLMAP/SBW 内参 f/k/cx/cy、tracks/points/obs/残差全部提取比较（SBW 初始 Kinfo 从只读 `featureout/ETs/colmap_rec_aliked/0` 读取） | ✅ |
| Q1–Q3 + 1–2 方向 | 见 §0/§5 | ✅ |
| 临时大文件清理 | `EXP-051_tmp` 删除（23 文件，14,335,593 B）；无残留 DB/rec | ✅ |
| 受保护/源文件/只读存档完整性 | 381 文件（受保护目标 + 只读 EXP-03x–050 存档等）前后 size/mtime_ns/sha256 全一致；`work/featureout/ETs` 7 文件（keypoints.h5/descriptors.h5/matches.h5/colmap.db + colmap_rec_aliked/0 的 3 个 bin）全一致；预注册/脚本 sha 运行起止一致 | ✅ |

### 6.2 完整性、清理、资源
- **完整性**：`integrity.protected_plus_archives.all_unchanged=True`（381→381，added/removed/changed 均为空）；`featureout_ETs.all_unchanged=True`（7 文件逐项哈希/mtime 记录在结果 JSON）；`prereg_unchanged=True`、`script_unchanged=True`。`learning/experiments/EXPERIMENT_LOG.md` 脚本运行期间未改（仅本会话在脚本结束后追加 EXP-051 一行）。未修改 `run_local.py`、`third_party/*`、`data/`、`work/featureout/ETs/*`（含 `colmap.db` 与 `colmap_rec_aliked`）、`learning/notes/`、`PROGRESS.md`、`INITIAL_REVIEW.md`、`EXPERIMENT_SESSION.md`；未提交 Kaggle。
- **清理**：`work/experiments/EXP-051_tmp` 已不存在（删除 worker DB/rec/output 等 23 文件，14,335,593 B）；未写 `__pycache__`；仅保留 `EXP-051_*` 轻量产物。
- **资源/耗时**：总 wall **106.32 s**（started 09:04:26Z → finished 09:06:12Z）：基线核对/重算（12 CSV 官方 metric + spread）约 3 s；3 次 COLMAP worker wall 17.86 / 44.08 / 41.19 s（DB 0.17–0.18 s、RANSAC 0.17 s、mapping 16.79 / 43.09 / 40.21 s）；三方分析/Horn/模型数据汇总/JSON/日志/清理约 3 s。父进程资源采样（psutil 0.1s，974 samples）CPU 均值 2.96% / 峰值 100.3%、系统 CPU 均值 13.30% / 峰值 45.5%、RSS 均值 110.03 MB / 峰值 114.63 MB；**采样仅覆盖编排父进程，未包含 3 个 COLMAP worker 子进程 CPU/RSS**（worker 通过 OMP/MKL/OPENBLAS/NUMEXPR=4、mapper `num_threads=4`、`SiftMatchingOptions(num_threads=4)` 约束，日志确认每次 RANSAC 仅 4 个 SIFT matcher 线程，单任务顺序执行）。纯 CPU、无 GPU、无 Kaggle。
- **异常/开发失败披露**：
  1. 开发阶段脚本修正了 3 处代码错误：`baseline_verify` 局部函数名遮蔽（UnboundLocalError，在任何数据/BA 前）、`geodesic_deg` 单参调用（TypeError，在任何 COLMAP 前）、worker 中 `pycolmap.TrackElement` 不可下标（改用 `.image_id/.point2D_idx`；首次全流程尝试的 worker 提取阶段失败，未产生有效结果，预注册未变）；均未修改预注册/协议。
  2. 调试中曾用未计入正式结果的 worker 测试（1 次，19 图/3347 点低分支，已清理）与一次完整运行（3 次 COLMAP attempts 均 64.94/48.08、22/22 注册，但因读取只读 featureout pinhole recon 路径缺少 `/0` 子目录使 `model_data_comparison_complete=False`、`verdict=incomplete_partial`；该次结果被修复路径后的最终干净运行覆盖，不作为本报告数据）。修复仅改正只读 recon 路径 + 内参统计过滤为有效提交 GT 相机；未改任何 COLMAP 参数、尝试数、判据或预注册。
  3. 最终干净运行（脚本 sha `42bb371b…` 起止一致、预注册 sha `ef6453c5…` 起止一致）3 次 worker 一次成功，无重试；最终结果全部来自本次运行。
- **局限**：
  1. 仅 ETs 单数据集（22 图、19 GT 相机、2 分量）；n=3 COLMAP fresh attempts，分支样本少（1 低分支、1 缺 1 个 GT 相机），不确定度大；历史参照的固定 pristine DB（EXP-023/025）与本实验 fresh DB + 4 线程 `match_exhaustive` 的 RANSAC 随机序列口径不同，不要求数值精确复现。
  2. COLMAP `SIMPLE_RADIAL` 参数化公式与自实现 sqc 径向基/归一化不同，虽然最终 f/k 分布高度一致，但不能排除模型参数化细节差异；未做 `single_camera`/固定内参/共享径向对照（历史已做过部分）。
  3. Horn 诊断的跨方法反事实需先做 GT-free 中心 Umeyama 对齐以统一世界系；`pose_only`/`horn_only` 分解依赖该对齐且在多个阈值上重复计数同一相机，仅作定性/半定量归因，不是独立因果效应；交叉方向与相机 GT 误差一致率约 68–85%，说明命中含真实信号也含边界噪声。
  4. 跨解 spread 中 COLMAP attempt 间 spread 与 SBW/C1 5-seed spread 的随机性来源不同（前者 mapping/RANSAC 分支，后者 track 子集种子）；且 COLMAP 中心/旋转 spread 用中心 Umeyama gauge，中心形状误差会放大旋转 spread，不能直接当作纯旋转噪声；attempt3 缺 `et_et008` 已用共同 18 相机配对缓解。
  5. 轨迹/点/残差与精度的关联为观察性（3 branches，点数与分数非单调），且 COLMAP 观测数含少量离群图（GT19 观测仍为 SBW 1.67–2.23×）；本实验不据此宣称单一因果因素。

---

## 7. 产出文件与复现

`work/experiments/` 下 EXP-051 产物：

- `EXP-051_sbw_vs_colmap_diag.py`（113,085 B；sha256 `42bb371b2af5ae740f1a475bf98391175f096e7e57e918a17e4d2e6d73ac75e0`）
- `EXP-051_preregistration.json`（12,567 B；sha256 `ef6453c5fe854db9b2797f47bca8067d77c15522b53c0e6e610a460b35f84afb`）
- `EXP-051_results.json`（1,407,012 B；sha256 `4af6dbdb45bc6adb72eeeb2ba61e660a66477467fe196192d0b34178a13f6e8f`）
- `EXP-051_analysis.log`（28,981 B；sha256 `1485ebace72d63a97cd3ad203650c7a47a598fbbc78600f8300dd98a6a4da4ca`）
- `EXP-051_runs_summary.csv`（4,474 B；15 行：C1 det+5 seeds、SBW det+5 seeds、COLMAP attempt1/2/3；sha256 `ee7a2f7cd4cdf50928593ca68ab0fb0a887cdf6a049c0195e2a2187758c7a1d3`）
- `EXP-051_colmap_submission_attempt1.csv`（3,774 B；sha256 `ee1c287b26e7a54906ce51dd7f235aea99cbbf665db42264acef4eb707606f4a`；19 有效位姿 +3 NaN）
- `EXP-051_colmap_submission_attempt2.csv`（3,774 B；sha256 `f29e016edc8b243f152f1ab1657c539a7342069fe209c1718c68b693007947d2`；19 有效 +3 NaN）
- `EXP-051_colmap_submission_attempt3.csv`（3,672 B；sha256 `a802cc3a1cada83a8e0d2fc237733b52769cd96fcc712af2c095bf0c5bb8f67b`；18 有效 +4 NaN，缺 `et_et008.png`）
- `EXP-051_report.md`（本报告）
- `learning/experiments/EXPERIMENT_LOG.md`：脚本结束后追加 EXP-051 一行（状态「已完成，结果待讲解」）

复现命令（项目根目录 PowerShell；约 106 s / 1.8 min，纯 CPU 4 线程）：

```powershell
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'; $env:OPENBLAS_NUM_THREADS='4'; $env:NUMEXPR_NUM_THREADS='4'; $env:PYTHONDONTWRITEBYTECODE='1'
& tools\run_env.ps1 -B -u work\experiments\EXP-051_sbw_vs_colmap_diag.py
```

（脚本自动加载 `EXP-051_preregistration.json` 并校验 sha、在 `EXP-051_tmp` 中为每次 attempt 建立全新 DB/重建并由子进程执行 COLMAP、测完自动删除 `EXP-051_tmp`；重复运行会因 COLMAP 随机分支不同得到不同的 fresh attempts 结果。）

**一句话结论**：COLMAP simple-radial 相对 SBW 的**旋转精度优势是真实且稳健的（rotMed 0.151° vs 0.328°/0.355°，约 2.2–2.4× 更低）**，但中心优势仅存在于高分支且非均匀（3-attempt 均值在配对 18 相机上 relRMS 0.857% 反而不及 SBW det 0.827%/SBW 5-seed 0.769%，目标组 30.30 mm vs SBW 5-seed 28.53 mm；`an006/et005/et002` 明显变差而 `an001/an003/et004` 大幅改善）；metric 的 +3.1/+5.6pp 均值差按定义等于 beyond-hit 整数差，Horn 三元组在方法间 12/12 全切换、每对 19–27 次正反交叉且 ET 出现「连续 RMS 更好/持平但 hits 更少」，说明**离散 Horn 阈值/三元组边界是均值差距的重要（局部主导）来源**；内参 f/k/cx/cy 分布几乎相同不是原因，COLMAP 的更多轨迹/观测（1.67–2.23×）与 ≤4px 有界残差尾部是强关联候选但受分支随机性混杂；下一实验应单变量检验（D1）扩大轨迹/观测预算与（D2）S3 后 4px 残差硬截尾。
