# EXP-032 报告：改进 2D 特征轨迹一致性表示与聚类（基于 EXP-031 的局部正信号深入）

- 状态：**已完成，结果待讲解**
- 预注册：`work/experiments/EXP-032_preregistration.json`（在任何 EXP-032 变体计算/评估之前写入，sha256 `f2851c86…7eb86`，注册时间 `2026-12-22T09:02:03Z`）
- 执行时间（UTC）：2026-12-22T09:09:28Z → 2026-12-22T09:09:32Z；总脚本耗时 **4.25 s**（纯 CPU，4 线程受控；无 GPU / 特征 / 匹配 / RANSAC / COLMAP mapping）
- 核心结论：**未达到预注册正判据**（总体分类 `negative_primary_and_secondary`）。主变体 `A_quality_greedy_ge3_tracks` stairs 全宇宙 AUC = **0.540**（低于校正后 plain clean 基线 0.587 与 raw 0.568）；B/C 变体 stairs AUC 0.539–0.573；全部表示 P1/P2/P3 均 False，强跨边阈值权衡（P2）全部 False，stairs 所有 GT-free 聚类仍混合两场景，ETs AUC 保持 0.910–0.962 且 3/4 聚类方法不退化（`threshold_cc_auto` 过分割导致 ETs guard 失败）。
- 重大基线审计发现：**EXP-031 Scheme B（2D 轨迹 `b_*`）的 `load_raw_matches` 对存储方向为 `key_1 > key_2` 的配对未交换 match 两列**（ETs 125/157 = 79.6% 配对；stairs 210/566 = 37.1% 配对），使 keypoint 索引映射到错误图片。本实验复现了 EXP-031 原口径数值（逐行精确一致），并在**正确方向**下重建全部基线与 EXP-032 变体。校正后 EXP-031 所称局部正信号 `b_plain_ge3_tracks` 明显缩水：stairs AUC 0.657→**0.587**，spectral k2 ARI 0.266→**−0.001**、NMI 0.300→**0.012**、purity 0.765→**0.569**（与基线无差）；ETs AUC 0.991→**0.962**，spectral k2 ARI 0.739→**0.729**/NMI 0.809→**0.715**/purity 0.864 不变。

---

## 1. 预注册假设、预期与实测对照

| 假设 | 预期（预注册） | 实测结果 |
|---|---|---|
| H-AUDIT：EXP-031 Scheme B 存在存储方向错位 | 不翻转口径可逐行复现 EXP-031 `b_plain_ge3_tracks`（stairs AUC 0.657 / ETs 0.991；stairs spectral ARI 0.266）；校正方向后 stairs AUC 明显下降、聚类接近基线 | **证实**。no-flip 口径与 EXP-031 CSV 逐行一致（ETs 231/231、stairs 1275/1275，max diff=0），AUC/聚类逐项复现；校正后 stairs AUC 0.5868、spectral k2 ARI −0.001/NMI 0.012/purity 0.569；ETs AUC 0.9621、spectral ARI 0.729/NMI 0.715/purity 0.864 |
| H-A（主）：冲突感知/质量优先轨迹构建（变体 A） | stairs AUC 高于校正后基线 0.587，可能 0.62–0.68；ETs ≥0.90；达到 0.70/ARI 0.45/过滤 50% 概率低到中 | **未达**。主变体 stairs AUC **0.5396**（低于校正后基线 0.5868，也低于 raw 0.5681）；ETs AUC **0.9468**（高，满足 ≥0.90）；P1/P2/P3 全 False |
| H-B1：track 长度置信度加权（L−2） | 相对等权基线小幅变化（±0.03），不能单独达 0.70 | stairs AUC **0.5728**（−0.014 vs 等权 0.5868）；ETs 0.9312；未达判据 |
| H-B2：迭代短轨迹剪枝（删 L<3 轨迹边后重建） | 轨迹数减少、长轨迹重分配；stairs AUC 略高于校正后 greedy 0.540，但预期不足以达 0.70 | stairs AUC **0.5387**（与 greedy 0.5395 基本无差）；3 轮收敛，主要只删除 L=2 轨迹，未改变 L≥3 主体（4545→4552）；ETs 0.9460 |
| H-C：三角形一致性预过滤（tri≥1）+ plain clean | stairs 仅约 20% raw matches 保留，可能提升 AUC 或稀疏化失败 | 保留 7,546/37,642 = **20.0%**；stairs clean ge3 轨迹 1,912→**611**，配对零值率升高（same 55.2%、cross 64.8%），AUC **0.5607**；ETs 保留 67.0%，AUC 0.9613 |
| H-strong：强跨边难过滤 | 阈值权衡 P2 大概率仍为 False | **证实**。全部 19 个表示 stairs P2 = False；主变体在保留强同 ≥80% 时最多过滤强跨 **5.3%**（@T=137，同 84%）；校正后 plain clean 最好 **26.3%**（@T=23，同 80%）；C 10.5% |
| H-cluster：轨迹表示应帮助 GT-free 聚类分离两场景且 ETs 不退化 | 可能出现单侧纯簇，但两簇混合根因未必解决；ETs 保持高 AUC/纯度 | 主变体 stairs 各方法 ARI −0.001…0.107、NMI 0.011…0.262、purity 0.549…0.686，所有簇均混合（oracle 阈值诊断 ARI 仅 0.145/覆盖 20%）；ETs 聚类 ARI 0.491–0.737、purity 0.864–0.955，但 `threshold_cc_auto` 从 3 簇 [9,5,4] 过分割成 [7,5,4] 导致 ARI 0.491 vs 基线 0.679、purity 0.864 vs 0.955 |

---

## 2. 数据、方向约定与 EXP-031 基线审计（关键发现）

### 2.1 输入（只读）

| 数据集 | 图片 | keypoints | matches.h5 存储配对 | 总匹配 | 最大配对匹配数 | GT 场景 |
|---|---:|---:|---:|---:|---:|---|
| ETs | 22 | 89,943 | 157（=唯一无序对） | 68,914 | 2,681 | another_ET 10，ET 9，outliers 3 |
| stairs | 51 | 104,448 | 566（=唯一无序对） | 37,642 | 767 | stairs_split_1 28，stairs_split_2 23 |

- 源 h5 未重算，sha256 记录在 `results.json`：ETs keypoints `a5b3f9ac…`、matches `022876f4…`；stairs keypoints `920d736d…`、matches `42cb1380…`。
- **每对内部严格一对一**：校正方向后 exact duplicate rows=0、两端 many-to-one keypoint 数=0，故 per-pair target mutual/uniqueness 过滤是恒等变换（无操作）。跨图歧义/冲突才是结构来源。

### 2.2 方向规则与错位 bug

`third_party/h5_to_db.py::add_matches` 对 `group[key_1][key_2]` 的每行 `(c0,c1)` 直接调用 `db.add_matches(id_1=key_1, id_2=key_2)`，即 **c0 属于 key_1、c1 属于 key_2**。因此把配对归并为无序对 `(a,b), a<b` 时，若存储条目 `key_1 > key_2` 必须把两列交换。

- EXP-031 `load_raw_matches` 只把 key 规范化成 `(min,max)`，**没有交换列**。数据中 `key_1 > key_2` 的存储条目：ETs **125/157（79.6%）**，stairs **210/566（37.1%）**。
- EXP-031 `build_tracks_2d` 随后把 `arr[:,0]` 当 `a` 的 keypoint、`arr[:,1]` 当 `b` 的 keypoint，导致这些配对的匹配连到错误图片的 keypoint 索引；plain union-find、greedy、direct、support_ratio 所有 `b_*` 列都受影响。Scheme A（3D `cov`）经 `h5_to_db` 写 DB，不受影响。
- 本实验 `load_dataset` 按正确方向读取（`key_1 > key_2` 时 `arr[:, ::-1]`），并保留 no-flip 副本专门复现审计值。

### 2.3 审计数值（`results.json::baseline_audit`）

| 指标 | 数据集 | EXP-031 发表值 | no-flip 复现（旧口径） | 校正方向（本实验口径） |
|---|---|---:|---:|---:|
| `b_plain_ge3_tracks` full AUC | ETs | 0.9910 | **0.9910**（逐行一致 231/231） | **0.9621** |
| `b_plain_ge3_tracks` full AUC | stairs | 0.6574 | **0.6574**（逐行一致 1275/1275） | **0.5868** |
| `b_plain_ge3_tracks` spectral k2 ARI / NMI / purity | ETs | 0.739 / 0.809 / 0.864 | 0.739 / 0.809 / 0.864 | 0.729 / 0.715 / 0.864 |
| `b_plain_ge3_tracks` spectral k2 ARI / NMI / purity | stairs | 0.266 / 0.300 / 0.765 | 0.266 / 0.300 / 0.765 | **−0.001 / 0.012 / 0.569** |
| plain clean 轨迹数 L≥2 / L≥3 / max L / 冲突分量 | ETs（旧→新） | 3,727 / 1,095 / 9 / 323 | 同左 | **8,804 / 3,639 / 12 / 2,290** |
| plain clean 轨迹数 L≥2 / L≥3 / max L / 冲突分量 | stairs（旧→新） | 9,247 / 2,952 / 13 / 383 | 同左 | **7,173 / 1,912 / 11 / 361** |
| `b_plain_ge3_tracks` 边覆盖（clean ge3 边/总边） | ETs（旧→新） | 3.9% | 同左 | **21.2%** |
| 同上 | stairs（旧→新） | 22.2% | 同左 | **13.9%** |
| `raw_h5` / `db_fresh` AUC（基线复核） | stairs | 0.5681 / 0.5588 | — | 0.5681 / 0.5588（一致） |
| `raw_h5` / `db_fresh` AUC（基线复核） | ETs | 0.9209 / 0.9164 | — | 0.9209 / 0.9164（一致） |
| 基线聚类 ETs auto/Louvain/spectral k2 ARI | ETs | 0.679 / 0.404 / 0.739 | — | 0.679 / 0.404 / 0.739（一致） |
| 基线聚类 stairs auto/Louvain/spectral k2 ARI | stairs | 跳过 / 0.279 / 0.012 | — | 跳过 / 0.279 / 0.012（一致） |

> 结论：EXP-031 的聚类实现、3D `cov`（ETs AUC 1.0 / stairs 0.5374）和 raw/DB 基线均被完整复现；**但 Scheme B 的 2D 轨迹正信号是方向错位 bug 的产物**。校正后 `b_plain_ge3_tracks` 在 stairs 上几乎等同 raw 基线（AUC 0.587，spectral k2 聚类无分离）。本实验未改动 EXP-031 文件或 `EXPERIMENT_LOG.md` 旧行（只追加 EXP-032 行）；该发现供主会话/学习者在后续讲解或勘误 EXP-031 时复核。

---

## 3. 轨迹变体定义与统计（正确方向）

### 3.1 变体规则（预注册，无数据集特定阈值）

- **边级一致性量**：对每条 raw match `e=(a-x, b-y)`，`tri(e)` = 存在共同第三图 `c` 且 `a-x↔c-z`、`b-y↔c-z` 都是 raw match 的 `c` 个数（闭合三角形支持数）；`amb(e)=max(deg(a,x), deg(b,y))`，`deg` = keypoint 跨其他图的 raw match 度数；`pair_n` = 所属图片对 raw match 数。
- **基线 `base_greedy_ge3_tracks`（校正）**：EXP-031 原贪心 image-disjoint 并查集（pair raw match 数降序、冲突跳过），L≥3 轨迹含两图的计数；`base_greedy_ge3_direct` 为落在同一 L≥3 轨迹的 raw match 数。
- **基线 `base_plain_clean_ge3`（校正，EXP-031 局部表示对照）**：全边 plain 并查集，仅保留“分量节点数 = 图片种类数”（每图至多 1 keypoint）的 clean 分量；统计同时含两图的 L≥3 clean 轨迹数；`ge2` 版本 L≥2。
- **主变体 A `A_quality_greedy`**：全部 raw match 按质量键 `(-tri(e), amb(e), -pair_n, pair_idx, x, y)` 升序（一致三角形支持高优先 → 端点歧义低 → 配对支持高 → 确定性字典序），再用与基线相同的 image-disjoint 并查集合并（冲突跳过）。主分数 `A_quality_greedy_ge3_tracks` = L≥3 轨迹含两图条数；辅助 `A_quality_greedy_ge3_direct`、`A_quality_greedy_ge3_lenw=Σ(L-2)`。
- **变体 B1 `B_clean_lenweight_ge3`**：构造与 `base_plain_clean` 完全相同（控制变量），仅把 pair score 改为 `Σ_{clean L≥3 tracks 含 a,b}(L-2)`。
- **变体 B2 `B_iter_prune_ge3`**：迭代剪枝——每轮在 active 边上按 pair raw match 数降序做 image-disjoint 贪心并查集；删除落在 L<3 轨迹中的 active 边（冲突跳过边保留以便下轮重试）；重建最多 10 轮直至无可删。主分数 = 最终 L≥3 轨迹含两图条数。
- **变体 C `C_tri_clean_ge3`**：仅保留 `tri(e)≥1` 的 raw match，再做 plain 并查集 clean-only 分量，统计同时含两图的 L≥3 轨迹数。辅助直接分数 `C_tri_edge_support = Σ 1[tri≥1]`、`C_tri_edge_trisum = Σ tri(e)`（按配对汇总 raw matches）。

### 3.2 边支持与度数结构

| 数据集 | keypoints 有匹配 | 总边 | `tri≥1` 边（比例） | 平均 tri | 度数分布（前 6） |
|---|---:|---:|---:|---:|---|
| ETs | 55,276 | 68,914 | 46,170（**67.0%**） | 1.360 | deg1 18,068；2 14,559；3 11,113；4 5,816；5 2,769；6 1,581（max 17） |
| stairs | 38,188 | 37,642 | 7,546（**20.0%**） | 0.399 | deg1 21,603；2 8,465；3 3,746；4 1,825；5 944；6 512（max 24） |

### 3.3 各变体轨迹统计

| 数据集 | 变体 | tracks L≥2 | L=2 | L≥3 | L≥4 | max L | mean/median L（L≥2） | 覆盖图 | 冲突丢弃 | 匹配覆盖（all raw = 分母） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ETs | base_greedy | 15,945 | 6,743 | 9,202 | 5,232 | 22 | 3.34 / 3 | 22 | conflicts 13,326 | resolved ge2 0.807 / ge3 0.709 |
| ETs | base_plain_clean | 8,804 | 5,165 | 3,639 | 1,391 | 12 | 2.64 / 2 | 22 | 2,290 冲突分量 | clean ge2 0.287 / ge3 0.212 |
| ETs | **A_quality_greedy（主）** | 15,821 | 6,598 | 9,223 | 5,257 | 22 | 3.37 / 3 | 22 | conflicts 10,066 | resolved ge2 0.854 / ge3 0.758 |
| ETs | B_clean_lenweight | 同 base_plain_clean（8,804 / 3,639） | — | — | — | 12 | 2.64 / 2 | 22 | 2,290 | 同 clean ge3 0.212（加权） |
| ETs | B_iter_prune | 9,207 | 0 | 9,207 | 5,432 | 22 | 4.38 / 4 | 22 | 3 轮删 6,884 边（最终 conflicts 12,466） | resolved ge3 0.719 |
| ETs | C_tri_clean | 5,591 | 0 | 5,591 | 2,850 | 11 | 3.80 / 4 | 22 | 保留 67.0% 边；694 冲突分量 | clean ge3 0.418（占保留边 0.625） |
| stairs | base_greedy | 10,468 | 5,923 | 4,545 | 2,801 | 33 | 3.56 / 2 | 51 | conflicts 8,752 | resolved ge2 0.767 / ge3 0.610 |
| stairs | base_plain_clean | 7,173 | 5,261 | 1,912 | 726 | 11 | 2.45 / 2 | 51 | 361 冲突分量 | clean ge2 0.279 / ge3 0.139 |
| stairs | **A_quality_greedy（主）** | 10,508 | 5,872 | 4,636 | 2,854 | 37 | 3.57 / 2 | 51 | conflicts 7,442 | resolved ge2 0.802 / ge3 0.646 |
| stairs | B_clean_lenweight | 同 base_plain_clean（7,173 / 1,912） | — | — | — | 11 | 2.45 / 2 | 51 | 361 | 同 clean ge3 0.139（加权） |
| stairs | B_iter_prune | 4,552 | 0 | 4,552 | 2,848 | 33 | 5.64 / 4 | 51 | 3 轮删 5,948 边（最终 conflicts 8,484） | resolved ge3 0.617 |
| stairs | C_tri_clean | 611 | 0 | 611 | 181 | 12 | 3.55 / 3 | 49 | 保留 20.0% 边；42 冲突分量 | clean ge3 0.067（占保留边 0.332） |

- `B_iter_prune` 轮次细节（stairs）：round1 active 37,642 → merges 26,825 / conflicts 8,752 / ge3 tracks 4,545 / 删短边 5,923；round2 active 31,719 → merges 21,146 / ge3 4,552 / 删 25；round3 删 0 收敛。ETs：round1 删 6,743（L=2 轨迹）→ round2 删 141 → round3 收敛，ge3 轨迹 9,202→9,207。删除短边主要释放 L=2 轨迹，对 L≥3 主体几乎无影响。
- 主变体 A 相比基线 greedy：stairs 冲突跳过从 8,752 降到 7,442、resolved ge3 覆盖 0.610→0.646，但轨迹集合/权重高度相似（见第 4 节），边排序改变没有改变合并结构本质。
- C 在 stairs 上极度稀疏：clean ge3 仅 611 条轨迹（base 1,912 的 32%），覆盖图 49/51，clean ge3 边只占全部 raw matches 6.7%。

---

## 4. 配对评估（完整配对视 same/cross AUC）

口径同 EXP-031：ETs 231 对（same 81 / cross 90 / outliers 60）；stairs 1275 对（same 631 / cross 644）；缺失边=0，Mann-Whitney 平局 0.5。

| 表示 | ETs AUC_full（regU/regL） | stairs AUC_full（regU/regL） | stairs same 中位/零率 | stairs cross 中位/零率 | 结论（相对基线） |
|---|---:|---:|---:|---:|---|
| raw_h5 | 0.9209（0.921/0.921） | 0.5681（0.607/0.614） | 0 / 50.4% | 0 / 60.7% | 外部基线 |
| db_fresh | 0.9164（0.916/0.916） | 0.5588（0.593/0.609） | 0 / 59.7% | 0 / 68.9% | 外部基线 |
| exp031_b_plain_ge3_buggy（旧 no-flip） | 0.9910（0.991/0.991） | 0.6574（0.704/0.751） | 10 / 4.6% | 5 / 9.9% | 旧口径复现 |
| exp031_b_ge3_tracks_buggy（旧 no-flip） | 0.9305（0.930/0.930） | 0.5550（0.617/0.659） | 61 / 1.7% | 48 / 2.0% | 旧口径复现 |
| base_greedy_ge3_tracks（校正） | 0.9450（0.945/0.945） | 0.5395（0.594/0.646） | 53 / 1.7% | 44 / 1.9% | 校正后 greedy 更差 |
| base_greedy_ge3_direct（校正） | 0.9171（0.917/0.917） | 0.5733（0.612/0.620） | 0 / 50.6% | 0 / 60.7% | 与 raw 接近 |
| **base_plain_clean_ge3（校正，局部基线）** | **0.9621**（0.962/0.962） | **0.5868**（0.624/0.681） | 4 / 17.6% | 3 / 20.8% | 仅略高于 raw，远低于旧口径 |
| base_plain_clean_ge2 | 0.9689（0.969/0.969） | 0.5893（0.625/0.674） | 5 / 17.4% | 3 / 20.5% | 与 ge3 接近 |
| **A_quality_greedy_ge3_tracks（主）** | **0.9468**（0.947/0.947） | **0.5396**（0.594/0.648） | 52 / 1.7% | 45 / 2.8% | **未提升（−0.047 vs 校正基线）** |
| A_quality_greedy_ge3_direct | 0.9164（0.916/0.916） | 0.5700（0.609/0.615） | 0 / 50.4% | 0 / 60.7% | 无提升 |
| A_quality_greedy_ge3_lenw | 0.9074（0.907/0.907） | 0.5159（0.572/0.604） | 654 / 1.7% | 627.5 / 2.8% | 更差 |
| B_clean_lenweight_ge3 | 0.9312（0.931/0.931） | 0.5728（0.615/0.678） | 14 / 17.6% | 10 / 20.8% | 略差于等权 |
| B_iter_prune_ge3 | 0.9460（0.946/0.946） | 0.5387（0.592/0.644） | 53 / 1.7% | 45 / 1.9% | 基本等同 greedy |
| B_iter_prune_ge3_direct | 0.9176（0.918/0.918） | 0.5732（0.611/0.618） | 0 / 50.6% | 0 / 60.7% | 与 raw 接近 |
| C_tri_clean_ge3 | 0.9613（0.961/0.961） | 0.5607（0.598/0.606） | 0 / 55.2% | 0 / 64.8% | 稀疏化后无提升 |
| C_tri_edge_support | 0.9099（0.910/0.910） | 0.5451（0.582/0.567） | 0 / 56.7% | 0 / 65.8% | 无提升 |
| C_tri_edge_trisum | 0.9000（0.900/0.900） | 0.5423（0.575/0.561） | 0 / 56.7% | 0 / 65.8% | 无提升 |

- **ETs**：所有表示 AUC_full 0.900–0.962（主 0.947，校正基线 0.962，旧错位 0.991），同/跨排序保持高；`exp031_b_plain_ge3_buggy` 的 0.991 是错位口径。ETs 强边（strong_DB100 66 条全同、0 跨）在所有新表示 T0 保留率均 100%（无零边）。
- **stairs**：校正后基线 0.587 仅略高于 raw 0.568；主变体 A 0.540、B1 0.573、B2 0.539、C 0.561/0.545 均未超过校正后 plain clean 基线，更远低于 0.70。A/B_iter 的 greedy 型表示保留大量 L≥3 轨迹（same 中位 52–53 vs cross 44–45），几乎无区分度；plain clean 型表示把多数强跨边压到低值（中位 3 vs 同 4），但零值率也高、长尾重叠严重。
- 诊断子集（regL，最大 map 内 28 图）普遍高于全宇宙：主 0.648、校正 plain clean 0.681、raw 0.614；但同 EXP-031，regL 只是诊断，不用于判据；且旧错位口径 regL 0.751 本身就是高估。

---

## 5. stairs 强跨边与阈值权衡

### 5.1 强边集合

- `strong_DB100`（EXP-024，`db_tvg_rows≥100`）：stairs **19 跨 + 50 同**；ETs 0 跨 + 66 同。
- fresh DB100：stairs 19 跨 + 49 同；`raw_h5≥400`：stairs **2 跨**（3704934↔3745156 raw=564/DB=528；3704934↔3790978 raw=405/DB=354）+ **13 同**；ETs 0 跨 + 46 同。

### 5.2 代表性强跨边（重点：任务点名配对 `s1_…3704934 ↔ s2_…3745156`）

| 表示 | 3704934↔3745156（raw 564 / DB 528） | 3704934↔3790978（raw 405 / DB 354） | 强跨 19 条 中位 / p90 / max / 零率 | 强同 50 条 中位 / p90 / max / 零率 |
|---|---:|---:|---|---|
| raw_h5 | 564 | 405 | 216 / 312.2 / 564 / 0% | 239 / 568.6 / 767 / 0% |
| db_fresh | 528 | 365 | 155 / 283.4 / 528 / 0% | 209 / 476.5 / 675 / 0% |
| exp031_b_plain_ge3_buggy（旧口径） | 139 | 131 | 69 / 103.0 / 139 / 0% | 81.5 / 163.2 / 208 / 0% |
| base_plain_clean_ge3（校正） | **130** | **120** | **32** / 86.4 / 130 / 0% | **45** / 123.1 / 209 / 0% |
| **A_quality_greedy_ge3_tracks（主）** | **531** | **475** | **275** / 399.0 / 531 / 0% | 247 / 572.6 / 710 / 0% |
| B_clean_lenweight_ge3 | 207 | 211 | 88 / 207.2 / 211 / 0% | 101 / 259.1 / 353 / 0% |
| B_iter_prune_ge3 | 535 | 490 | 291 / 416.4 / 535 / 0% | 256.5 / 578.8 / 730 / 0% |
| C_tri_clean_ge3 | 97 | 85 | 16 / 47.4 / 97 / 0% | 14 / 63.3 / 99 / 10% |
| C_tri_edge_support | 144 | 116 | 30 / 78.4 / 144 / 0% | 29 / 114.5 / 158 / 6% |

- 校正后 plain clean 是唯一让强跨中位（32）明显低于强同（45）的表示，但目标强跨仍为强跨最大值 130，落在强同长尾内（强同 max 209、p90 123.1）；A/B_iter 的 greedy 型分数与 raw 一样大（531/535），因为跨场景强配对自身匹配数高、且 image-disjoint 轨迹对每对强匹配产生大量轨迹，完全没有抑制重复结构。
- C 用三角形一致性过滤把强跨中位压到 16、目标边 97（raw 的 17%），但强同中位也压到 14、p90 63.3 且 10% 强同变 0；区分度（中位比 16 vs 14）仍很弱，且以稀疏化为代价。
- ETs：66 条 strong_DB100 同边在所有表示 T0 零率 0%、保留 100%（主中位 948，校正 plain clean 147.5，C 268；旧错位仅 48）。

### 5.3 阈值权衡（P2：过滤强跨 ≥50% 且保留强同 ≥80%）

规则同 EXP-031：T0 = 最小正权重/2（等价去零边），保留 iff w≥T；强边集合为 EXP-024 `strong_DB100`（stairs 19 跨 / 50 同）。

| stairs 表示 | T0 过滤强跨 / 保留强同 | 保留同 ≥80% 时最大过滤跨 | 过滤跨 ≥50% 时最大保留同 | 全部过滤强跨时保留同 | P2 可行？ |
|---|---|---:|---:|---:|---|
| raw_h5 | 0% / 100% | 36.8% @T=136（同 88%） | 54.0% @T=234（同 68.4%） | 100% @T=567（同 12%） | 否 |
| db_fresh | 0% / 100% | 26.3% @T=112（同 84%） | 56.0% @T=165（同 57.9%） | 100% @T=562（同 10%） | 否 |
| exp031_b_plain_ge3_buggy | 0% / 100% | 36.8% @T=52（同 86%） | 57.9% @T=71（同 62%） | 100% @T=141（同 18%） | 否 |
| base_plain_clean_ge3（校正） | 0% / 100% | **26.3% @T=23（同 80%）** | 52.6% @T=35（同 60%） | 100% @T=153（同 8%） | 否 |
| **A_quality_greedy_ge3_tracks（主）** | 0% / 100% | **5.3% @T=137（同 84%）** | 57.9% @T=277（同 40%） | 100% @T=571（同 12%） | **否** |
| B_clean_lenweight_ge3 | 0% / 100% | 21.1% @T=51（同 88%） | 52.6% @T=95（同 60%） | 100% @T=213（同 16%） | 否 |
| B_iter_prune_ge3 | 0% / 100% | 0% @T=14（同 100%） | 68.4% @T=300（同 40%） | 100% @T=542（同 14%） | 否 |
| C_tri_clean_ge3 | 0% / 90% | 10.5% @T=3（同 80%） | 63.2% @T=19（同 44%） | 100% @T=99（同 2%） | 否 |
| C_tri_edge_support | 0% / 94% | 0% @T=0.5（同 94%） | 50.0% @T=31（同 57.9%） | 100% @T=158（同 2%） | 否 |

- **全部 19 个表示 stairs P2 = False**；主变体只有 5.3% 过滤能力，甚至弱于 raw 36.8%；校正后 plain clean 26.3%，C 10.5%，均远低于 50%。ETs 无强跨，P2 不适用；所有表示对 ETs 66 条强同边保留 100%。

---

## 6. GT-free 聚类评估

方法同 EXP-031 并新增 `spectral_k3`（确定性最远点初始化 k-means）：`threshold_cc_auto`、`louvain`（seed 20261222）、`spectral_k2`、`spectral_k3`；另有 `threshold_cc_oracle` 仅诊断。指标：-1 作为独立类参与 ARI/NMI/purity_all；coverage=聚入簇比例。

### 6.1 ETs 聚类（节选关键指标）

| 图 | 方法 | 簇数/大小 | 覆盖 | purity_all | ARI | NMI | mixed | mod |
|---|---|---|---:|---:|---:|---:|---:|---:|
| baseline_db_fresh | threshold_cc_auto | 3：9,5,4 | 0.82 | 0.955 | 0.679 | 0.771 | 0 | 0.504 |
| baseline_db_fresh | louvain | 4：8,6,4,4 | 1.00 | 0.864 | 0.404 | 0.542 | 3 | 0.516 |
| baseline_db_fresh | spectral_k2 | 2：13,9 | 1.00 | 0.864 | 0.739 | 0.809 | 1 | 0.475 |
| baseline_db_fresh | spectral_k3 | 3：12,6,4 | 1.00 | 0.864 | 0.564 | 0.630 | 2 | 0.516 |
| exp031_plain_ge3_buggy | spectral_k2 | 2：13,9 | 1.00 | 0.864 | 0.739 | 0.809 | 1 | 0.447 |
| exp031_plain_ge3_buggy | louvain | 4：7,6,5,4 | 1.00 | 0.864 | 0.369 | 0.532 | 3 | 0.499 |
| base_plain_clean_ge3 | threshold_cc_auto | 4：5,5,4,4 | 0.82 | 0.955 | 0.449 | 0.688 | 0 | 0.546 |
| base_plain_clean_ge3 | louvain | 4：7,6,5,4 | 1.00 | 0.864 | 0.369 | 0.532 | 3 | 0.573 |
| base_plain_clean_ge3 | spectral_k2 | 2：12,10 | 1.00 | 0.864 | 0.729 | 0.715 | 2 | 0.423 |
| base_plain_clean_ge3 | spectral_k3 | 3：12,6,4 | 1.00 | 0.864 | 0.564 | 0.630 | 2 | 0.560 |
| **A_quality_greedy_ge3_tracks（主）** | threshold_cc_auto（T=1.04e3） | 3：7,5,4 | 0.73 | 0.864 | 0.491 | 0.683 | 0 | 0.324 |
| **A_quality_greedy_ge3_tracks（主）** | louvain | 3：11,7,4 | 1.00 | 0.864 | 0.605 | 0.648 | 2 | 0.363 |
| **A_quality_greedy_ge3_tracks（主）** | spectral_k2 | 2：11,11 | 1.00 | 0.864 | 0.737 | 0.718 | 2 | 0.360 |
| **A_quality_greedy_ge3_tracks（主）** | spectral_k3 | 3：13,5,4 | 1.00 | 0.864 | 0.544 | 0.693 | 1 | 0.359 |
| B_clean_lenweight_ge3 | spectral_k2 / louvain | 2：11,11 / 4：7,6,5,4 | 1.00 | 0.864 | 0.737 / 0.369 | 0.718 / 0.532 | 2 / 3 | 0.381 / 0.473 |
| B_iter_prune_ge3 | spectral_k2 / louvain | 2：11,11 / 3：10,8,4 | 1.00 | 0.864 | 0.737 / 0.668 | 0.718 / 0.743 | 2 / 1 | 0.356 / 0.359 |
| C_tri_clean_ge3 | spectral_k2 / louvain | 2：11,11 / 3：11,7,4 | 1.00 | 0.864 | 0.737 / 0.605 | 0.718 / 0.648 | 2 / 2 | 0.476 / 0.567 |
| C_tri_edge_support | spectral_k2 / louvain | 2：12,10 / 3：12,6,4 | 1.00 | 0.864 | 0.729 / 0.564 | 0.715 / 0.630 | 2 / 2 | 0.479 / 0.524 |

- ETs 所有新表示保持高 AUC（0.91–0.96）与高聚类纯度（spectral 0.864、auto 0.864–0.955）；主变体在 Louvain（ARI 0.605 vs 0.404）、spectral k2（0.737 vs 0.739）、spectral k3（0.544 vs 0.564）均不退化，但 `threshold_cc_auto` 从基线 3 簇 9/5/4（ARI 0.679，purity 0.955）过分割成 7/5/4（ARI 0.491，purity 0.864，coverage 0.73），因此按预注册 ETs_guard_global（4 方法全部不许退化 >0.05）主变体 ETs guard = **False**（louvain/spectral k2/k3 三方法通过，仅 auto 失败）。

### 6.2 stairs 聚类（核心；全部簇混合）

| 图 | 方法 | 簇数/大小 | 覆盖 | purity_all | ARI | NMI | mixed | mod |
|---|---|---|---:|---:|---:|---:|---:|---:|
| baseline_db_fresh | threshold_cc_auto / runlocal | 跳过（best mod 0.282<0.35） | 0 | 0.549 | 0 | 0 | 0 | — |
| baseline_db_fresh | louvain | 4：18,12,11,9 | 0.98 | 0.824 | **0.279** | **0.307** | 3 | 0.408 |
| baseline_db_fresh | spectral_k2 | 2：27,24 | 1.00 | 0.588 | **0.012** | **0.021** | 2 | 0.343 |
| baseline_db_fresh | spectral_k3 | 3：24,17,10 | 1.00 | 0.647 | 0.056 | 0.160 | 2 | 0.368 |
| exp031_plain_ge3_buggy | threshold_cc_auto | 跳过 | 0 | 0.549 | 0 | 0 | 0 | — |
| exp031_plain_ge3_buggy | louvain | 4：20,11,11,9 | 1.00 | 0.843 | 0.346 | 0.343 | 3 | 0.293 |
| exp031_plain_ge3_buggy | spectral_k2 | 2：33,18 | 1.00 | 0.765 | **0.266** | **0.300** | 2 | 0.186 |
| exp031_plain_ge3_buggy | spectral_k3 | 3：21,18,12 | 1.00 | 0.804 | 0.292 | 0.350 | 2 | 0.283 |
| base_greedy_ge3_tracks | louvain / spectral_k2 / spectral_k3 | 2：30,21 / 2：32,19 / 3：24,17,10 | 1.00 | 0.569 / 0.588 / 0.686 | −0.001 / 0.012 / 0.088 | 0.011 / 0.033 / 0.187 | 2 / 2 / 2 | 0.171 / 0.091 / 0.154 |
| base_plain_clean_ge3（校正局部基线） | threshold_cc_auto | 跳过 | 0 | 0.549 | 0 | 0 | 0 | — |
| base_plain_clean_ge3 | louvain | 4：16,12,12,11 | 1.00 | 0.804 | 0.174 | 0.251 | 3 | 0.331 |
| base_plain_clean_ge3 | spectral_k2 | 2：28,23 | 1.00 | 0.569 | **−0.001** | **0.012** | 2 | 0.273 |
| base_plain_clean_ge3 | spectral_k3 | 3：28,16,7 | 1.00 | 0.647 | 0.057 | 0.092 | 3 | 0.261 |
| **A_quality_greedy_ge3_tracks（主）** | threshold_cc_auto | 跳过 | 0 | 0.549 | 0 | 0 | 0 | — |
| **A_quality_greedy_ge3_tracks（主）** | louvain | 3：28,15,8 | 1.00 | 0.608 | **0.022** | **0.028** | 3 | 0.161 |
| **A_quality_greedy_ge3_tracks（主）** | spectral_k2 | 2：32,19 | 1.00 | 0.588 | **0.012** | **0.033** | 2 | 0.087 |
| **A_quality_greedy_ge3_tracks（主）** | spectral_k3 | 3：39,11,1 | 1.00 | 0.686 | **0.107** | **0.262** | 1 | 0.054 |
| B_clean_lenweight_ge3 | louvain / spectral_k2 / spectral_k3 | 4：16,15,10,10 / 2：27,24 / 3：20,19,12 | 1.00 | 0.706 / 0.549 / 0.745 | 0.076 / −0.010 / 0.166 | 0.097 / 0.006 / 0.243 | 4 / 2 / 2 | 0.266 / 0.236 / 0.238 |
| B_iter_prune_ge3 | louvain / spectral_k2 / spectral_k3 | 2：30,21 / 2：32,19 / 3：23,18,10 | 1.00 | 0.569 / 0.588 / 0.706 | −0.001 / 0.012 / 0.103 | 0.011 / 0.033 / 0.197 | 2 / 2 / 2 | 0.169 / 0.091 / 0.151 |
| C_tri_clean_ge3 | threshold_cc_auto（T=20） | 3：11,6,4 | 0.41 | 0.725 | 0.101 | 0.153 | 2 | 0.313 |
| C_tri_clean_ge3 | louvain / spectral_k2 / spectral_k3 | 5：15,11,9,8,6 / 2：26,25 / 3：23,18,10 | 0.96 / 1.00 / 1.00 | 0.784 / 0.549 / 0.647 | 0.187 / −0.017 / 0.059 | 0.242 / 0.002 / 0.080 | 4 / 2 / 3 | 0.439 / 0.381 / 0.426 |
| C_tri_edge_support | louvain / spectral_k2 / spectral_k3 | 3：22,19,8 / 2：26,25 / 3：26,15,10 | 0.96 / 1.00 / 1.00 | 0.706 / 0.549 / 0.667 | 0.090 / −0.010 / 0.091 | 0.127 / 0.007 / 0.142 | 3 / 2 / 2 | 0.339 / 0.339 / 0.297 |

- **校正后基线本身已无 EXP-031 旧口径的 spectral k2 优势**：`base_plain_clean_ge3` stairs spectral k2 为 2 簇 28/23（17 split1+11 split2 与 11 split1+12 split2），ARI −0.001/NMI 0.012/purity 0.569，等同随机；旧口径 2 簇 33/18 的 ARI 0.266 来自方向错位。
- 主变体 A stairs：所有方法均未接近门槛。spectral k2 2 簇 32/19（13+6 与 15+17，两簇混合）ARI 0.012/NMI 0.033/purity 0.588；Louvain 3 簇 28/15/8 全部混合 ARI 0.022；`threshold_cc_auto` 跳过；`spectral_k3` 3 簇 39/11/1 含两个单场景小簇/大混合簇，ARI 0.107/NMI 0.262/purity 0.686（mixed=1 但 39 簇仍 16 split1+23 split2），远低于 ARI 0.45/NMI 0.35。
- 主变体 stairs oracle 阈值诊断（GT 选 T）：2 簇 7/3，覆盖仅 20%，ARI 0.145/NMI 0.207，簇 7 混合；说明即使允许用 GT 挑阈值，主表示也不存在能把两场景分干净的阈值（base_plain_clean oracle 3 簇 4/4/3 ARI 0.152；raw 基线 oracle 2 簇 9/4 ARI 0.189）。
- 次要变体也没有恢复两场景：B1 spectral_k3 ARI 0.166 稍高但仍混合；B2 与主变体几乎相同；C 仅因稀疏图门槛略松动让 Louvain ARI 0.187（5 簇中 3 个混合、coverage 0.96），仍远不达标且 AUC 无提升。
- 与旧 EXP-031 可对比：`exp031_plain_ge3_buggy` 行完整复现旧报告的 Louvain ARI 0.346/NMI 0.343/purity 0.843、spectral k2 ARI 0.266/NMI 0.300/purity 0.765，但其权重来自方向错位，不是可用算法。

---

## 7. 预注册判据逐项核对

判据定义（预注册）：P1 = 主变体 stairs full AUC ≥0.70；P2 = 主变体 strong_DB100 过滤强跨 ≥50% 且保留强同 ≥80%；P3 = 主变体上任一 GT-free 方法 stairs ARI≥0.45 且 NMI≥0.35 且 purity_all ≥ 同方法 `baseline_db_fresh` +0.05 且 coverage≥0.80，且同方法 ETs guard 通过；ETs_guard_global = ETs AUC≥0.90 且 4 种 GT-free 方法 ETs ARI/purity 下降 ≤0.05、coverage 下降 ≤1/22；总正 = (P1∨P2∨P3) ∧ ETs_guard_global。

| 变体 | stairs AUC | ETs AUC | P1 | P2 | P3 | raw_positive | ETs_guard_global | 总判据 |
|---|---:|---:|---|---|---|---|---|---|
| **A_quality_greedy_ge3_tracks（主）** | 0.5396 | 0.9468 | False | False | False | False | False（auto ARI −0.189/purity −0.091/cov −0.09；其余 3 方法通过） | **False** |
| B_clean_lenweight_ge3 | 0.5728 | 0.9312 | False | False | False | False | False | False |
| B_iter_prune_ge3 | 0.5387 | 0.9460 | False | False | False | False | False | False |
| C_tri_clean_ge3 | 0.5607 | 0.9613 | False | False | False | False | False | False |
| C_tri_edge_support（辅助） | 0.5451 | 0.9099 | False | False | False | False | False | False |
| base_plain_clean_ge3（校正基线） | 0.5868 | 0.9621 | False | False | False | False | False | False |
| base_greedy_ge3_tracks（校正基线） | 0.5395 | 0.9450 | False | False | False | False | False | False |
| exp031_b_plain_ge3_buggy（旧口径复现） | 0.6574 | 0.9910 | False | False | False | False | False | False |
| raw_h5 / db_fresh | 0.5681 / 0.5588 | 0.9209 / 0.9164 | False | False | False | False | True | False |

**总体分类：`negative_primary_and_secondary`** —— 主变体与所有次要变体均未达到 P1/P2/P3，且主变体未通过 ETs 全局 guard；按预注册未调整判据、未在结果后追加调参或重跑刷正。

---

## 8. 资源、清理与完整性

- **耗时**：总脚本 **4.25 s**（wall 约 5 s）：2D 轨迹变体（含三角支持计算、4 种构造/加权、审计）×2 数据集合计 1.80 s（ETs 1.04 s，stairs 0.76 s）；其余为配对表/AUC/强边/阈值/聚类/快照。无 GPU、无特征/匹配重算、无 RANSAC/mapping。
- **CPU/RSS（psutil 0.1 s 采样全程，36 samples）**：进程 CPU 平均 98.6%，峰值 110.5%；系统 CPU 峰值 17.2%；RSS 峰值 **142.1 MB**，均值 130.5 MB。环境 `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`，单任务顺序执行。
- **临时清理**：删除临时探查脚本 `EXP-032_tmp_explore.py`（1 文件 7,845 B ≈ 0.007 MiB）；`EXP-032_tmp` 不存在。保留 `EXP-032_{preregistration.json, improved_track_clustering.py, results.json, analysis.log, pairs_summary.csv, report.md}`；外部控制台日志写到系统 Temp，不在项目目录。
- **完整性**：脚本前后对 17 个受保护目标（`work/featureout/{ETs,stairs}`、`data`、`run_local.py`、`third_party/{h5_to_db,database,metric}.py`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION,EXPERIMENT_LOG}.md`、`EXP-024_pairs_summary.csv`、`EXP-031_{results.json,track_covisibility_clustering.py,report.md}`、`EXP-032_preregistration.json`）做文件数/大小/mtime_ns/sha256 快照比较：**all_unchanged=True**（148 文件）。之后仅按任务要求向 `EXPERIMENT_LOG.md` 追加 EXP-032 一行；未提交 Kaggle，未改核心代码。

---

## 9. 异常、偏差与透明记录

1. **EXP-031 方向 bug 发现**：见第 2 节；本实验按正确方向重算所有 2D 轨迹表示，并同时保留旧口径复现（逐行一致）以证明差异来源。未修改 EXP-031 任何文件；是否在 EXP-031 报告/日志勘误留待主会话/学习者决定。
2. **首次运行日志 KeyError**：第一次运行完整算完轨迹/配对/强边后，在打印强边日志时 `r["db_fresh"]` 取错列名（表列名为 `db_inliers_fresh`）触发 KeyError；修复仅限日志取值映射（`rep_col_of`），算法、参数、判据、预注册 JSON 均未改动；随后重跑一次得到本报告全部结果（首次运行未产生最终 results.json/analysis.log；analysis.log 已由重跑覆盖）。脚本 `errors=[]`。
3. **per-pair 唯一化预处理无操作**：预先假设可能需 per-pair target mutual 过滤，但审计确认原始 h5 每个存储配对内部严格一对一（duplicate/many-to-one 均为 0），因此变体 C 改为跨图三角形一致性过滤；已在预注册 JSON 的定义与假设中记录。
4. **ETs_guard_global 比 P3 更严格**：按预注册对 4 种 GT-free 方法逐一检查 ETs 退化；主变体仅 `threshold_cc_auto` 因过分割失败（新 3 簇 7/5/4 vs 基线 3 簇 9/5/4；ARI 0.491 vs 0.679，purity 0.864 vs 0.955，coverage 0.73 vs 0.82），其余方法通过；这不影响总分类（主变体 raw_positive 也为 False）。
5. **T0 与阈值段**：沿用 EXP-031 修正后的 T0=最小正权重/2 规则，所有表示（含 (0,1) 归一化 tri 比例无；本实验均为计数/加权正数）阈值曲线与 P2 判定均同口径。ETs 强跨=0，P2 不适用。
6. **单次评估、无重跑刷正**：仅在修正日志 bug 后完整运行一次；未根据结果调参或改变主变体/判据。

---

## 10. 结论与局限

1. **主结论（负，且推翻 EXP-031 局部正信号的可用性）**：在修正 EXP-031 Scheme B 的匹配方向 bug 后，2D 轨迹一致性在 stairs 上只带来很小的 AUC 增益（plain clean ge3 0.587 vs raw 0.568），且谱聚类完全无分离（ARI −0.001）。本实验设计的 4 类有原理动机的改进——冲突感知/质量优先贪心（A）、长度置信度加权（B1）、迭代短轨迹剪枝（B2）、三角形一致性预过滤（C）——均未超过校正后基线：stairs AUC 0.539–0.573；target 强跨边仍强（A 531、C 97 vs raw 564）；阈值权衡与 GT-free 聚类全部失败；ETs 保持高 AUC/聚类质量（3/4 方法不退化，auto 过分割）。
2. **为什么会这样**：stairs 的两段采集（split_1/split_2）共享高度重复的楼梯纹理，跨 split 的强匹配本身几何自洽且匹配数极大；在 2D keypoint 图中，它们要么直接组成大量 image-disjoint 轨迹（greedy 型表示因此几乎复制 raw 的强跨高分），要么把包含真实匹配的分量连成巨大冲突分量（stairs 72.1% 的边落在冲突分量，plain clean 只能回收 27.9% 的边）；三角形跨图一致性在 stairs 上只覆盖 20% 的边，过滤后同/跨同时稀疏化，无法提供语义判别力。没有外观/几何/序列先验，仅凭 2D 匹配图结构无法把重复结构造成的跨场景强匹配与真实同场景匹配分开。
3. **对 EXP-031 的影响**：EXP-031 中“`b_plain_ge3_tracks` 在 stairs 达到 AUC 0.657、spectral k2 ARI 0.266/NMI 0.300/purity 0.765 的局部正信号”不能作为可复现算法证据，因为它依赖 match 方向错位；校正后该表示在 stairs 上基本等同 raw 基线。建议后续任何引用 EXP-031 Scheme B 结论之处都注明此勘误（本实验未改动受保护旧文件）。
4. **局限**：仅两个本地数据集（ETs/stairs）；仅用 raw matches 与 keypoint 图结构，未利用 descriptor 外观距离、几何验证内点或图像序列时间先验；聚类评估 4 种 GT-free 方法 + oracle 诊断；单次确定性运行（所有算法无随机采样，Louvain 固定 seed）；AUC/阈值/聚类结论对 stairs 的配对覆盖与 split 定义敏感，但不足以推翻“未达预注册判据”的结论。

---

## 11. 产出文件

- `work/experiments/EXP-032_preregistration.json`：预注册假设、方向审计规则、变体定义、判据（运行前写入，sha256 `f2851c86e5b98f8de5265f62b6f1e1cc75dfbf5f083d50a27ecba7dd8857eb86`）
- `work/experiments/EXP-032_improved_track_clustering.py`：完整可复现脚本（纯 CPU 4 线程）
- `work/experiments/EXP-032_results.json`：结构化结果（输入/方向审计/基线审计/轨迹统计/配对评估/强边/阈值/聚类/判据/资源/清理/完整性）
- `work/experiments/EXP-032_analysis.log`：完整运行分析日志（含各表）
- `work/experiments/EXP-032_pairs_summary.csv`：1506 行 × 43 列全配对表（ETs 231 + stairs 1275）：GT 类别、EXP-031 列、校正/旧口径轨迹分数、强边/注册标记
- `work/experiments/EXP-032_report.md`：本报告
- `learning/experiments/EXPERIMENT_LOG.md`：追加 EXP-032 一行（状态“已完成，结果待讲解”）
