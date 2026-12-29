# EXP-031 报告：基于 3D 特征轨迹 / 共视关系的场景聚类（替代两两匹配图）

- 状态：**已完成，结果待讲解**
- 预注册：`work/experiments/EXP-031_preregistration.json`（在任何 DB/RANSAC/mapping 之前写入，sha256 `2cb7e2d1…c140`）
- 执行时间（UTC）：2026-12-22T08:42:24Z → 2026-12-22T08:42:46Z；总脚本耗时 **21.87 s**（外部 wall 22.5 s），纯 CPU，4 线程受控
- 核心结论（主判据）：**主表示（3D 共视数 `cov` + 刚体 3D 点）未达到预注册正判据**（stairs 全宇宙 AUC=0.537<0.65；强边阈值权衡不可行；GT-free 聚类无法恢复/提纯到门槛）。
- 次要发现：预注册的次要 2D 轨迹表示中，**零冲突干净轨迹 `b_plain_ge3_tracks`** 在 stairs 全宇宙 AUC=0.657（刚过 0.65），并用 spectral k=2 使 stairs 聚类相对基线明显改善（ARI 0.012→0.266，NMI 0.021→0.300，purity 0.588→0.765）；但两个簇仍都混合两个真实场景，阈值权衡仍失败（P2=False）。整体分类：`negative_primary_secondary_positive`（**主判据负；次要表示局部/探索性正信号**）。

---

## 1. 预注册假设与预测

| 假设 | 预测 |
|---|---|
| H-A（主）：3D 共视关系 `cov` | COLMAP 3D 点来自多视图三角化/重投影过滤，图片对共享 3D 点数应比原始 pair inlier 数更接近"同场景"；ETs 预期 AUC≥0.90、聚类接近完美；stairs 重复纹理下可能仍受混合 map 影响，未必能分开两个 split，且未注册图片无共视边会拉低全宇宙 AUC/覆盖率。 |
| H-B（备选/补充）：2D 特征轨迹 | 用 raw h5 matches 建立全局一致的 2D feature tracks（image-disjoint 并查集处理冲突），两图匹配点若属于同一多图 track 才计数；相对 pair inlier 的新信息是"跨图轨迹一致性/冲突剪枝"，可能剔除部分重复结构假匹配，但不会引入任何 GT 或外部模型。 |
| H-聚类 | 在共视/轨迹加权图上用阈值+连通分量（run_local 风格 auto）、Louvain、spectral k=2；若表示有语义区分力，GT-free 聚类应能把 stairs 恢复成 2 个更纯的簇且 ETs 不变差。 |

**预注册正判据（stairs 为主，ETs 仅作 P3 护栏）**
- P1：主表示 `A_cov` 在 stairs 完整配对视（全部 51 图，缺失边=0）上 same/cross AUC ≥ 0.65；
- P2：`A_cov` 存在阈值 T>0 使 EXP-024 历史强跨边（`strong_DB100`：db_tvg_rows≥100）被过滤 ≥50%，同时强同边保留 ≥80%；
- P3：`A_cov` 图上至少一种 GT-free 方法（threshold-CC auto / Louvain / spectral k=2）相对同方法 fresh DB 基线：stairs 簇覆盖 ≥0.80、ARI 与 NMI 各提升 ≥0.10、purity_all 或 purity_clustered 提升 ≥0.05；且 ETs 同方法不显著变差（ARI、purity 下降 ≤0.05，coverage 下降 ≤1/22）。
- 主判据 = P1∨P2∨P3（仅用主表示 `A_cov`）；预注册的次要表示（A 归一化变体、B 轨迹变体）若达标只记为"次要正信号"，不冒充主表示成功；不调判据、不重跑刷正。

---

## 2. 数据、重建与轨迹定义

### 2.1 输入（只读）

| 数据集 | 图片 | keypoints | matches.h5 存储配对 | 总匹配 | GT 场景 |
|---|---:|---:|---:|---:|---|
| ETs | 22 | 89,943 | 157 | 68,914 | ET 9，another_ET 10，outliers 3 |
| stairs | 51 | 104,448 | 566 | 37,642 | stairs_split_1 28，stairs_split_2 23 |

- 源特征/匹配：`work/featureout/{ETs,stairs}/{keypoints,matches}.h5`（4096/2048 ALIKED+LightGlue，未重算 GPU）；GT 仅用于评估/诊断，绝不参与算法。
- 历史基线：`work/experiments/EXP-024_pairs_summary.csv` 的 `strong_DB100`（stairs 69 条 = 50 同 + 19 跨；ETs 66 条 = 66 同 + 0 跨）；本次 fresh DB 复算用于稳健性对照。
- `sklearn` 在本环境 numpy 2.2.6 下二进制不兼容，ARI/NMI/purity 均用自写 numpy 公式实现并对拍验证（如全同/置换 ARI=NMI=1，棋盘格 ARI=-0.5、NMI=0）。

### 2.2 独立临时 DB / RANSAC / 重建（每数据集 1 次，新建即用即删）

- 每次尝试独立新建临时 DB：`COLMAPDatabase` + `h5_to_db.add_keypoints(simple-pinhole, single_camera=False)`（22/51 台 per-image SIMPLE_PINHOLE 相机）+ `add_matches`；
- `pycolmap.match_exhaustive(..., SiftMatchingOptions(num_threads=4))`：日志确认 **4 个 CPU feature matcher 线程**（`matcher_thread_creation_lines=4`）；`matches` 原始匹配数不变，写出 `two_view_geometries` 几何内点；
- `pycolmap.incremental_mapping(min_model_size=3, max_num_models=25, num_threads=4)`，默认其余参数；纯 CPU，`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`；
- 只跑 1 次/数据集（不追结果重跑）。临时 DB/重建/日志共 17 文件 8.81 MiB，结束后已全部删除（`EXP-031_tmp` 不存在）。

| 阶段（s） | ETs | stairs |
|---|---:|---:|
| DB 导入（add_keypoints + add_matches） | 0.18 | 1.14 |
| RANSAC `match_exhaustive`（4 线程） | 0.17 | 0.43 |
| `incremental_mapping` | 8.92 | 8.10 |
| 共视/轨迹提取 | 0.07 | 0.02 |
| 重建阶段合计（含其它） | 9.34 | 9.70 |

RANSAC 后 DB：ETs `tvg_rows=231`、非零 141 对、总内点 68,006（config 3 有 134 对/67,775 内点，config 6 有 7 对/231）；stairs `tvg_rows=1275`、非零 454 对、总内点 29,077（config 3：449 对/28,915；config 6：5 对/162）。stairs mapping 日志有 7 条 `Linear solver failure`（未中断，最终 2 个 map）。

### 2.3 重建结果与 Scheme A（3D 共视，主表示）

- **点轨迹定义（预注册）**：对 `reconstruction.points3D` 每个 3D 点，取 `point.track.elements` 中 `image_id` 的**去重图片集合**（同图多个 2D 观测只算一次；ETs 有 2,955 个点存在同图多观测，stairs map0/map1 分别 40/105 个）；去重后图片数 L≥2 才是有效 track（L 记为 track 长度）；L=2 视为单对三角化，L≥3 为多视图 3D 点。
- **共视图（`cov`，主权重）**：节点=图片；无向边权 = 两图共同观测的有效 3D 点数（同一重建 map 内）。没注册/不同 map 的配对权重=0。
- **次要 A 变体**：`cov_ge3`（只看 L≥3 的 3D 点共享数）、`jaccard = |P_i∩P_j|/|P_i∪P_j|`、`overlap = |P_i∩P_j|/min(|P_i|,|P_j|)`、`cosine = |P_i∩P_j|/sqrt(|P_i||P_j|)`，其中 P_i 为图 i 观测到的有效 3D 点集合。
- **多 map 合并规则（预注册）**：每对权重取各 map 最大值（map 图片集合互斥时等价于并集）；同时单独报告最大 map。

| | ETs | stairs |
|---|---|---|
| maps / 大小 | 1 个：[22] | 2 个：[18, 28]（跨 map 重复图片 **7** 张；并集唯一注册 **39/51**，split1 18、split2 21；未注册 12 张 = split1 10 + split2 2） |
| 最大 map | map0（22 图） | map1（28 图） |
| 3D 点总数 / 有效 track（L≥2） | 7,546 / 7,546 | map0 1,620 / 1,620；map1 1,849 / 1,849 |
| L=2 / L≥3 / L≥4 / 最大 L / 中位 L / 均值 L | 488 / 7,058 / 4,209 / 18 / 4 / 4.13 | map0：1,182 / 438 / 85 / 7 / 2 / 2.33；map1：1,265 / 584 / 249 / 10 / 2 / 2.63 |
| 平均重投影误差（px） | 0.810 | map0 1.022；map1 0.992 |
| 各 map GT 组成 | 1 map：ET 9 + another_ET 10 + outliers 3（单 COLMAP 模型覆盖两场景；场景分离靠图聚类） | map0：split1 9 + split2 9；map1：split1 14 + split2 14（**两个 map 都混合两场景**） |
| 共视正边 / 可能配对 | 217 / 231 | map0 90/153（cov 中位 11.5、p90 88.3、max 285）；map1 189/378（中位 11、p90 72.6、max 294） |
| cov 分布（同一场景，含 0） | n=81，零 0%，中位 531，p90 1420，max 1944 | n=631，零 75.8%，中位 0，p90 22，max 294（正边中位/最大见下） |
| cov 分布（跨场景，含 0） | n=90，零 1.1%，中位 7，p90 29，max 33 | n=644，零 82.1%，中位 0，p90 7，max 199 |
| 含 GT outlier 配对（ETs） | n=60，正边 47，中位 8，max 40 | — |

> 解释：ETs 单一 map 虽同时含 ET/another_ET/outliers，但两场景的 3D 点几乎不共享（同场景中位 531，跨场景最大仅 33）；stairs 的混合 map 中大量跨场景配对也共同观测到 3D 点（例如 map1 跨场景 69 对全部 cov>0，中位 7 但 max 199），且 12 张图未注册导致它们的全部配对权重=0。

### 2.4 Scheme B（2D 特征轨迹，次表示；不从 COLMAP 3D 点依赖）

- **节点**：所有图片的全部 keypoints（ETs 89,943；stairs 104,448）；**边**：matches.h5 中每个 raw match 连接两张图的两个 keypoint。
- **Greedy image-disjoint 并查集（主 B）**：配对按 raw match 数降序（并列按图片名）处理，配对内 matches 按 (kp1,kp2) 排序；合并两个分量前检查两分量图片集合是否相交：相交则跳过并计为冲突（保证每条最终 track 每张图至多 1 个 keypoint）；不相交则合并。最终 L≥2 为 track。
  - 统计：ETs 68,914 条边，合并 45,954，冲突跳过 21,077，同分量 1,883，多图 track 14,490（L=2 4,725，L≥3 9,765，L≥4 7,011，max 18，均值 4.17），覆盖 22 图，ge3_direct 正边 157 对、ge3_tracks 正边 231 对（耗时 0.23 s）。
  - stairs 37,642 条边，合并 31,226，冲突跳过 6,017，同分量 399，多图 track 12,290（L=2 6,816，L≥3 5,474，L≥4 3,299，max 31，均值 3.54），覆盖 51 图，ge3_direct 正边 566 对、ge3_tracks 正边 1251 对（耗时 0.23 s）。
  - 权重：`b_ge3_direct`（主 B）= 配对直接 raw match 中两端最终落在同一 L≥3 track 的数量；`b_ge3_tracks` = 同时含两图的 L≥3 track 数；`b_ge2_direct`/`b_ge2_tracks` 同上但 L≥2；`b_support_ratio = b_ge3_direct / raw_n`。
- **Plain union-find clean-only（预注册次变体 `b_plain_ge3_tracks`）**：对所有 raw matches 直接并查集不跳冲突；只保留"分量节点数 = 图片 bitmask 数（每图至多 1 个观测）"的干净分量且 L≥3，计含两图的干净 track 数。
  - ETs：30,591 个分量，干净 L≥2 共 3,727，干净 L≥3 共 1,095，冲突分量 323，max clean L=9，覆盖 22 图，正边 202 对。
  - stairs：69,849 个分量，干净 L≥2 共 9,247，干净 L≥3 共 2,952，冲突分量 383，max clean L=13，覆盖 51 图，正边 1,182/1,275 对。
- **相对原始 pair inlier 图的新信息**：原始图只看两图内几何一致匹配数；轨迹表示要求匹配嵌入跨 ≥3 图的全局一致 2D 链，在重复纹理产生"多图互相矛盾"的匹配时会出现图片冲突（stairs 跳过 6,017 条合并边 / 排除 383 个冲突分量），冲突分量里的重复匹配被剔除；`b_plain_ge3_tracks` 进一步直接丢弃含冲突的分量。且两图即使没有直接 match，也可因同属一条多图 track 而获得支持。

---

## 3. 配对评估（same / cross / involves_gt_outlier）

- **评估口径（预注册）**：完整无序配对视。ETs 231 对：same_scene 81（ET 36 + another_ET 45），cross_scene 90，involves_gt_outlier 60；stairs 1275 对：same 631，cross 644。主 AUC 用完整配对视（同/跨，缺失边=0，Mann-Whitney 含 0.5 平局）；另报告只取"两图都已注册（regU）"、"只取两图都在最大 map（regL）"、"只取有存储 raw 配对的 pairs（rawP）"以及正边子集。
- **基线重算确认**：stairs `raw_h5` AUC=**0.5681**，与 EXP-024 记录的 F/raw 基线 0.5681 完全一致；`exp024_db` AUC=0.5581 与 EXP-024 DB 基线 0.5581 一致；fresh DB 0.5588；EXP-024 F 0.5649。ETs `raw=0.9209`、`db_fresh=0.9164`、`exp024_db=0.9153`、`exp024_F=0.9182`（略低于历史 0.9353，因本口径排除 60 个 GT outlier 配对）。

### 3.1 同/跨场景 AUC 主表（完整配对视；括号为诊断子集）

| 表示 | ETs AUC（完整） | ETs regU/regL/rawP | stairs AUC（完整） | stairs regU (741 对) | stairs regL (378 对) | stairs rawP (566 对) |
|---|---:|---:|---:|---:|---:|---:|
| raw_h5 基线 | 0.921 | 0.921 / 0.921 / 0.940 | 0.568 | 0.607 | 0.614 | 0.585 |
| db_inliers_fresh 基线 | 0.916 | 0.916 / 0.916 / 0.938 | 0.559 | 0.593 | 0.609 | 0.576 |
| exp024_db 历史基线 | 0.915 | 0.915 / 0.915 / 0.937 | 0.558 | 0.591 | 0.606 | 0.576 |
| **A_cov（主表示）** | **1.000** | 1.000 / 1.000 / 1.000 | **0.537** | **0.575** | **0.678** | **0.512** |
| A_cov_ge3 | 1.000 | 1.000 / 1.000 / 1.000 | 0.542 | 0.581 | 0.678 | 0.521 |
| A_jaccard | 1.000 | 1.000 / 1.000 / 1.000 | 0.539 | 0.579 | 0.686 | 0.514 |
| A_overlap | 1.000 | 1.000 / 1.000 / 1.000 | 0.539 | 0.579 | 0.685 | 0.514 |
| A_cosine | 1.000 | 1.000 / 1.000 / 1.000 | 0.539 | 0.580 | 0.686 | 0.515 |
| B_ge3_direct（主 B） | 0.897 | 0.897 / 0.897 / 0.894 | 0.575 | 0.616 | 0.621 | 0.621 |
| B_ge3_tracks | 0.930 | 0.930 / 0.930 / 0.928 | 0.555 | 0.617 | 0.659 | 0.531 |
| B_ge2_direct | 0.897 | 0.897 / 0.897 / 0.894 | 0.586 | 0.628 | 0.636 | 0.678 |
| B_ge2_tracks | 0.933 | 0.933 / 0.933 / 0.933 | 0.568 | 0.628 | 0.674 | 0.568 |
| B_support_ratio | 0.550 | 0.550 / 0.550 / 0.229 | 0.571 | 0.606 | 0.601 | 0.598 |
| **B_plain_ge3_tracks（次变体）** | **0.991** | 0.991 / 0.991 / 0.990 | **0.657** | **0.704** | **0.751** | **0.697** |

注：regL 子集的 cov AUC 0.678（`cov_largest_map` 同子集 0.678）虽 ≥0.65，但这是预注册的**诊断子集**：只取最大 map 内 28 张已注册图的 378 对，非完整配对视，不用于 P1 判定。stairs 完整配对视中 12 张图未注册（24.5% 图片），其相关配对全为 0；全图 `cov>0` 比例同场景 24.2% vs 跨场景 17.9%，甚至低于跨场景（跨场景强匹配更容易同时被混合 map 注册）。

### 3.2 分布摘要（中位数 / p90 / 最大值 / 零值比例）

ETs（same 81 对，cross 90 对）：
- `cov`：same 中位 **531**（p90 1420，max 1944，零 0%）；cross 中位 **7**（p90 29，max 33，零 1.1%）。
- `b_ge3_direct`：same 中位 267 / max 2299 / 零 6.2%；cross 中位 13 / max 75 / 零 44.4%（因为多数跨场景配对无存储 raw match）。
- `b_ge3_tracks`：same 中位 1266 / max 2622；cross 中位 301.5 / max 542（零 0%）。
- `b_plain_ge3_tracks`：same 中位 35 / max 229 / 零 0%；cross 中位 1 / max 6 / 零 20.0%。

stairs（same 631 对，cross 644 对，含零）：
- `cov`：same 中位 0 / p90 22 / max 294 / 零 75.8%；cross 中位 0 / p90 7 / max 199 / 零 82.1%。
- `b_ge3_direct`：same 中位 0 / p90 63 / max 684 / 零 50.4%；cross 中位 0 / p90 27.7 / max 468 / 零 60.7%。
- `b_ge3_tracks`：same 中位 61 / p90 204 / max 850 / 零 1.7%；cross 中位 48 / p90 163.7 / max 538 / 零 2.0%。
- `b_plain_ge3_tracks`：same 中位 **10** / p90 45 / max 208 / 零 4.6%；cross 中位 **5** / p90 19.7 / max 139 / 零 9.9%。

---

## 4. stairs 强跨边检查（重复结构）

### 4.1 历史强边集合（EXP-024 `strong_DB100`，db_tvg_rows≥100）

- stairs：**跨场景 19 条，同场景 50 条**；fresh DB 复算为跨 19、同 49（阈值附近的 1 条同场景边因 RANSAC 随机性略变）。
- ETs：同 66、跨 0（强边全为同场景，无误报跨边）。

### 4.2 最强跨场景边及任务点名配对 `…3704934 ↔ …3745156`

| 图片对（stairs） | raw | DB (EXP-024 / fresh) | F | cov | cov_ge3 | jaccard | overlap | cosine | b_ge3_direct | b_ge3_tracks | b_ge2_direct | b_support_ratio | b_plain_ge3_tracks | 注册情况 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **s1_…3704934 ↔ s2_…3745156（最强跨）** | **564** | **528 / 528** | 440 | **190** | 173 | 0.318 | 0.528 | 0.485 | 468 | 538 | 564 | 0.830 | **139** | 两图均在 map0 和 map1；cov_largest_map=190 |
| s1_…3704934 ↔ s2_…3790978 | 405 | 354 / 354 | 338 | 199 | 157 | 0.349 | 0.580 | 0.520 | 244 | 469 | 275 | 0.602 | 131 | 均在 map1（3704934 还在 map0） |
| s1_…3668718 ↔ s2_…3740954 | 275 | 262 / 262 | 241 | 100 | 94 | 0.129 | 0.552 | 0.282 | 234 | 287 | 275 | 0.851 | 77 | 均在 map0 |
| s1_…3930259 ↔ s2_…3783374 | 289 | 253 / 253 | 236 | 22 | 7 | 0.082 | 0.186 | 0.155 | 237 | 364 | 289 | 0.820 | 80 | 均在 map0 |
| s1_…3901046 ↔ s2_…3862225 | 269 | 208 / 208 | 156 | 72 | 58 | 0.172 | 0.735 | 0.367 | 204 | 251 | 269 | 0.758 | 90 | 均在 map1 |
| s1_…3651110 ↔ s2_…3786375 | 216 | 195 / 195 | 189 | 97 | 36 | 0.204 | 0.393 | 0.342 | 195 | 369 | 200 | 0.903 | 69 | 均在 map0 |
| s1_…3901046 ↔ s2_…3793579 | 244 | 190 / 190 | 162 | 124 | 86 | 0.269 | 0.642 | 0.451 | 186 | 244 | 244 | 0.762 | 82 | 均在 map1 |
| s1_…3689727 ↔ s2_…3736752 | 216 | 190 / 190 | 170 | **0** | 0 | 0 | 0 | 0 | 170 | 288 | 191 | 0.787 | 72 | 3689727 **未注册** → 全零 |
| s1_…3901046 ↔ s2_…3745156 | 207 | 165 / 165 | 122 | 150 | 133 | 0.249 | 0.417 | 0.399 | 112 | 324 | 132 | 0.541 | 81 | 均在 map1 |
| s1_…3689727 ↔ s2_…3871430 | 224 | 153 / 153 | 128 | **0** | 0 | 0 | 0 | 0 | 213 | 316 | 224 | 0.951 | 96 | 3689727 **未注册** → 全零 |

对照强同场景边（`strong_DB100` 同，top）：`s2_…3739354 ↔ s2_…3740954`（raw 708/DB 677）cov=228、cov_ge3=92、jaccard=0.304、b_ge3_direct=604、b_plain=194；`s2_…3783374 ↔ s2_…3786375`（DB 648）cov=91、jac=0.225、b_plain=205；`s2_…3720741 ↔ s2_…3786375`（DB 613）cov=19、cov_ge3=17、b_ge3_direct=684、b_plain=208；`s2_…3745156 ↔ s2_…3790978`（DB 470）cov=245、cov_ge3=162、b_plain=156；`s1_…3704934 ↔ s1_…3901046`（DB 417）cov=265、b_plain=141；`s1_…3689727 ↔ s1_…3912451`（DB 428）cov=0（3689727 未注册）、b_plain=139。

### 4.3 强跨边 vs 强同边分布与是否被抑制

| 表示 | 强跨 19 条：中位 / p90 / max / 零比例 | 强同 50 条：中位 / p90 / max / 零比例 | 跨 > 同中位 的比例 | 跨 > 同 max |
|---|---:|---:|---:|---:|
| cov（主） | 54 / 158 / 199 / 15.8% | 40 / 183.9 / 294 / 26.0% | 52.6% | 0/19 |
| cov（只看两图均注册 17 跨 vs 41 同） | 72 / — / — / — | 52 / — / — / — | — | — |
| cov_ge3 | 36 / 137.8 / 173 / 26.3% | 18 / 85.1 / 162 / 26.0% | 52.6% | 1/19 |
| cov_jaccard | 0.129 / 0.279 / 0.349 / 15.8% | 0.145 / 0.473 / 0.784 / 26.0% | 42.1% | 0/19 |
| cov_overlap | 0.378 / 0.682 / 0.735 / 15.8% | 0.367 / 0.720 / 0.947 / 26.0% | 52.6% | 0/19 |
| cov_cosine | 0.250 / 0.458 / 0.520 / 15.8% | 0.267 / 0.643 / 0.881 / 26.0% | 47.4% | 0/19 |
| b_ge3_direct | 170 / 238.4 / 468 / 0% | 165 / 520.3 / 684 / 0% | 52.6% | 0/19 |
| b_ge3_tracks | 270 / 389 / 538 / 0% | 244.5 / 638 / 850 / 0% | 63.2% | 0/19 |
| b_ge2_tracks | 309 / 432.8 / 634 / 0% | 344 / 734 / 933 / 0% | 26.3% | 0/19 |
| b_plain_ge3_tracks | 69 / 103 / 139 / 0% | 81.5 / 163.2 / 208 / 0% | 26.3% | 0/19 |

**关键观察**：
1. 3D 共视**没有把最强跨边识别为弱边**：`3704934↔3745156` 的 cov=190，高于强跨中位 54，也高于强同中位 40；在 19 条强跨里 cov 最大 199，而强同 max 294，二者高度重叠。按中位数看，强跨（含未注册零边时 54；仅注册时 72）甚至高于强同（40；仅注册 52）。
2. 19 条强跨中只有 3 条 cov=0：两条因为 `…3689727` 未被注册（覆盖缺失，而非 3D 一致性拒绝），另一条 `s1_…3601885 ↔ s2_…3736752`（DB 108）两图都注册在 map1 但共享 3D 点=0（真实被 3D 共视抑制的个例）；其余 16 条 cov 均正，其中多条 cov≥100（190、199、150、124、100、97、88、88、72、54、31…）。
3. `cov_jaccard/overlap/cosine` 与 `cov` 几乎同分布（同/跨强边中位差异很小）；`b_ge3_tracks`/`b_ge3_direct` 的强跨中位甚至略高于强同；`b_plain_ge3_tracks` 是唯一让强跨中位（69）低于强同（81.5）的表示，但目标强跨=139 仍是强跨最大值、落在强同分布内（p90 163），无法单独压掉。
4. ETs 的 66 条强同边：所有表示 T0（仅去零边）保留率均为 **100%**（强同 cov 全部 ≥1，强同中位数百；最强跨仅 70 DB/cov 33），表示对 ETs 无伤害。

---

## 5. 阈值权衡（过滤强跨 vs 保留强同）

- 规则：权重 w，阈值 T>0，保留 iff w≥T；`T0 = min positive weight / 2` 表示"只去掉零边、保留全部正边"的最低正阈值（注：初版误用固定 T=1 对 (0,1) 归一化权重不适用，已改为 T0 并从已保存 pairs CSV 重算阈值段，未重跑 DB/RANSAC/mapping；整数权重结果不变，所有判据结论不变，详见第 9 节）。
- 强边集合 = EXP-024 `strong_DB100`（stairs 19 跨 / 50 同；ETs 0 跨 / 66 同）。

| stairs 表示 | T0 时 过滤强跨 / 保留强同 | 保留同 ≥80% 时最大过滤跨 | 过滤跨 ≥50% 时最大保留同 | 全部过滤跨时保留同 | P2 可行？ |
|---|---|---:|---:|---:|---|
| raw_h5 | 0.0% / 100% | 36.8% @T=136 (同 88%) | 68.4% @T=234 (同 54%) | 100% @T=567 (同 12%) | 否 |
| db_fresh | 0.0% / 100% | 26.3% @T=112 (同 84%) | 57.9% @T=165 (同 56%) | 100% @T=562 (同 10%) | 否 |
| **cov（主）** | **15.8% / 74.0%** | **不存在**（去零边后同仅 74%<80%） | **52.6% @T=56 但同仅 38%** | 100% @T=228 (同 10%) | **否** |
| cov_ge3 | 26.3% / 74.0% | 不存在 | 52.6% @T=37 但同仅 34% | 94.7% @T=162 (同 2%) | 否 |
| cov_jaccard | 15.8% / 74.0% | 不存在 | 57.9% @T=0.144 但同仅 52% | 100% @T=0.352 (同 22%) | 否 |
| cov_overlap | 15.8% / 74.0% | 不存在 | 52.6% @T=0.378 但同仅 48% | 100% @T=0.770 (同 10%) | 否 |
| cov_cosine | 15.8% / 74.0% | 不存在 | 52.6% @T=0.266 但同仅 52% | 100% @T=0.521 (同 22%) | 否 |
| b_ge3_direct | 0% / 100% | 15.8% @T=97 (同 80%) | 52.6% @T=172 (同 46%) | 100% @T=520 (同 12%) | 否 |
| b_ge3_tracks | 0% / 100% | 5.3% @T=168 (同 80%) | 73.7% @T=336 (同 42%) | 100% @T=545 (同 20%) | 否 |
| b_ge2_direct | 0% / 100% | 47.4% @T=136 (同 80%) | 57.9% @T=195 (同 56%) | 100% @T=567 (同 12%) | 否 |
| b_ge2_tracks | 0% / 100% | 21.1% @T=219 (同 82%) | 52.6% @T=311 (同 56%) | 100% @T=664 (同 16%) | 否 |
| b_support_ratio | 0% / 100% | 10.5% @T=0.552 (同 84%) | 57.9% @T=0.821 (同 20%) | 100% @T=0.962 (同 2%) | 否 |
| **b_plain_ge3_tracks** | **0% / 100%** | **36.8% @T=52 (同 86%)** | **52.6% @T=71 但同仅 62%** | 100% @T=141 (同 18%) | **否** |

- **主表示 `cov` 的问题**：强同边中已有 26%（13/50）cov=0（多为含未注册图或未被 3D 点覆盖的配对），所以即使在 T0 也守不住 80% 强同；要过滤 >50% 强跨必须 T≥56，此时强同只剩 38%。`cov` 在 stairs 上 P2=False（fresh 强边复算同样不可行：19 跨/49 同，max 过滤跨时同仅 10.2%）。
- **所有 15 种表示（含全部预注册次变体）在 stairs 上 P2 均为 False**；最接近的是 `b_ge2_direct`（保留 80% 强同时可过滤 47.4% 强跨）与 `b_plain_ge3_tracks`（36.8%），仍达不到 50%。ETs 无强跨，P2 不适用；所有表示对 66 条强同边在 T0 保留 100%。

---

## 6. 聚类评估

方法（预注册，GT 只用于事后评估）：
1. `threshold_cc_auto`：所有正边权唯一值作候选阈值，边权≥T 的连通分量，size≥3 为簇，其余为 outlier(-1)；要求 ≥2 个簇且最大簇 ≤80% 图片；modularity 用完整加权图（簇 + 单点 outlier 划分）；best mod <0.35 则跳过；否则在 best mod−0.05 内选聚类图片总数最少（并列取低阈值）。另对基线图额外跑 `threshold_cc_auto_runlocal_range_30_500`（只取 [30,500] 阈值 + run_local 原 tie-break）以复现 EXP-007/009。
2. `louvain`：networkx `louvain_communities(weight, resolution=1.0, seed=20261222)`；社区 size≥3 为簇，<3 为 outlier；`louvain_raw_min1` 为全部社区（含 singleton）；`louvain_log1p` 用 log1p(权重) 为探索性变体。
3. `spectral_k2`：归一化 Laplacian 前 2 特征向量 + 确定性 2-means，所有图片被分入 2 簇（无 outlier），k=2 固定（沿用 EXP-009）。
4. `threshold_cc_oracle`（仅诊断，不计入 P3）：在同样平衡候选阈值里挑 GT ARI 最高者，用来看"表示本身是否可分"。

指标：预测 -1 作为独立 outlier 类参与全部图片的 ARI/NMI/purity_all（`purity_clustered` 只在被聚入簇的图片上算）；coverage=被聚入簇比例；modularity 在完整加权图上按簇+singleton 划分计算；mixed=含 ≥2 个 GT 标签的簇数。

### 6.1 基线复现（fresh DB；与 EXP-007/009 对照）

| 数据集 / 图 | 方法 | 簇数/大小 | 覆盖率 | purity_all | ARI | NMI | mixed | modularity |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ETs baseline_db_fresh | threshold_cc_auto（预注册全阈值） | 3：9,5,4（+4 outlier） | 0.818 | 0.955 | 0.679 | 0.771 | 0 | 0.504 |
| ETs baseline_db_fresh | threshold_cc_auto_runlocal_range_30_500 | 2：10,9（+3 outlier，T=74） | 0.864 | **1.000** | **1.000** | **1.000** | 0 | **0.474** |
| ETs baseline_db_fresh | louvain | 4：8,6,4,4 | 1.000 | 0.864 | 0.404 | 0.542 | 3 | 0.516 |
| ETs baseline_db_fresh | spectral_k2 | 2：13,9 | 1.000 | 0.864 | 0.739 | 0.809 | 1 | 0.475 |
| stairs baseline_db_fresh | threshold_cc_auto（含 range30-500） | 跳过（best mod **0.282**<0.35） | 0 | 0.549 | 0 | 0 | 0 | — |
| stairs baseline_db_fresh | louvain | 4：18,12,11,9（1 outlier） | 0.980 | 0.824 | **0.279** | 0.307 | 3 | 0.408 |
| stairs baseline_db_fresh | spectral_k2 | 2：27,24 | 1.000 | 0.588 | **0.012** | 0.021 | 2 | 0.343 |

- 复现与历史一致：ETs run_local 范围自动规则 T=74→2 簇 10/9+3 outlier、mod 0.474、ARI 1.0（EXP-007/009）；stairs 基线 best mod 0.282（历史 0.284<0.35 跳过）、Louvain ARI 0.279（EXP-009 0.279）、spectral k=2 ARI 0.012（历史 0.016，内容混合）（EXP-009）。
- 注意：预注册的 auto 规则用**全部唯一权重**（不再限定 [30,500]）时，ETs 基线也在 T=754 过分割成 3 簇 9/5/4（mod 0.504 > 0.474），说明"只看 modularity 选阈值"本身偏向高阈值过分割；新旧图都在同一规则下比较，fairness 成立，同时保留 run_local 范围版本作历史对照。

### 6.2 ETs 聚类结果（主表示与基线对比）

| 图 | 方法 | 簇数/大小 | 覆盖 | purity_all / clustered | ARI | NMI | mixed | mod |
|---|---|---|---:|---|---:|---:|---:|---:|
| baseline_db_fresh | threshold_cc_auto (预注册) | 3：9,5,4 | 0.818 | 0.955 / 1.000 | 0.679 | 0.771 | 0 | 0.504 |
| baseline_db_fresh | threshold_cc_auto (runlocal range，T=74) | 2：10,9 | 0.864 | 1.000 / 1.000 | 1.000 | 1.000 | 0 | 0.474 |
| baseline_db_fresh | louvain | 4：8,6,4,4 | 1.000 | 0.864 / 0.864 | 0.404 | 0.542 | 3 | 0.516 |
| baseline_db_fresh | spectral_k2 | 2：13,9 | 1.000 | 0.864 / 0.864 | 0.739 | 0.809 | 1 | 0.475 |
| **A_cov** | threshold_cc_auto（T=729） | **3：8,5,4**（another_ET 8；ET 5+4；5 outlier） | 0.773 | 0.909 / 1.000 | **0.575** | 0.718 | 0 | 0.449 |
| **A_cov** | threshold_cc_oracle（T=50，诊断） | **2：10,9**（+3 GT outlier） | 0.864 | **1.000** / 1.000 | **1.000** | **1.000** | 0 | 0.477 |
| **A_cov** | louvain | 3：12,6,4 | 1.000 | 0.864 / 0.864 | 0.564 | 0.630 | 2 | 0.485 |
| **A_cov** | spectral_k2 | 2：12,10 | 1.000 | 0.864 / 0.864 | 0.729 | 0.715 | 2 | 0.480 |
| A_cosine（次） | threshold_cc_auto | 2：10,9（+3 outlier） | 0.864 | 1.000 / 1.000 | 1.000 | 1.000 | 0 | 0.442 |
| B_plain_ge3_tracks（次） | spectral_k2 | 2：13,9 | 1.000 | 0.864 / 0.864 | 0.739 | 0.809 | 1 | 0.447 |

- ETs 上 3D 共视表示本身非常干净（AUC=1.0；oracle 阈值 T=50 完美恢复 10/9+3 outlier），但预注册 auto 在 T=729 处把 ET 场景拆成 5+4（mod 0.449 略高于 2 簇方案），导致 ARI 0.575、覆盖率 0.773，比基线预注册 auto（0.679）差（−0.105）；相对 runlocal-range 基线 1.0 更差。A_cosine 的 auto 能恢复 10/9，但这是 A 的归一化次变体，不是主表示。
- 无任何方法把 GT outliers 变成真实场景：spectral 吸收 outliers（purity 0.864），Louvain 也混合 outliers；与 EXP-009 结论一致。

### 6.3 stairs 聚类结果（核心）

| 图 | 方法 | 簇数/大小 | 覆盖 | purity_all / clustered | ARI | NMI | mixed | mod |
|---|---|---|---:|---|---:|---:|---:|---:|
| baseline_db_fresh | threshold_cc_auto | 跳过（best mod 0.282<0.35） | 0 | 0.549 / — | 0 | 0 | 0 | — |
| baseline_db_fresh | louvain | 4：18,12,11,9 | 0.980 | 0.824 / 0.820 | 0.279 | 0.307 | 3 | 0.408 |
| baseline_db_fresh | spectral_k2 | 2：27,24 | 1.000 | 0.588 / 0.588 | 0.012 | 0.021 | 2 | 0.343 |
| **A_cov（主）** | threshold_cc_auto（T=66） | **4：10,7,7,3**（+24 outlier） | **0.529** | 0.745 / 0.815 | **0.082** | 0.180 | 2 | 0.462 |
| **A_cov（主）** | threshold_cc_oracle（T=38，诊断） | 3：22,11,4 | 0.725 | 0.765 / 0.730 | 0.124 | 0.197 | 2 | 0.454 |
| **A_cov（主）** | louvain | 5：12,12,7,4,4 | 0.765 | 0.765 / 0.744 | **0.072** | 0.169 | 3 | 0.570 |
| **A_cov（主）** | spectral_k2 | 2：38,13 | 1.000 | 0.608 / 0.608 | **0.030** | 0.030 | 2 | 0.382 |
| A_cov_ge3 | threshold_cc_auto | 3：10,7,6 | 0.451 | 0.686 / 0.783 | 0.044 | 0.127 | 2 | 0.397 |
| A_cov_ge3 | louvain / spectral | 4：13,12,11,3 / 2：38,13 | 0.765 / 1.0 | 0.765 / 0.765；0.608 / 0.608 | 0.093 / 0.030 | 0.156 / 0.030 | 3 / 2 | 0.549 / 0.329 |
| A_jaccard | louvain / spectral | 4：14,9,8,4 / 2：27,24 | 0.686 / 1.0 | 0.725 / 0.771；0.686 / 0.686 | 0.063 / 0.121 | 0.181 / 0.108 | 2 / 2 | 0.520 / 0.377 |
| A_cosine | louvain / spectral | 4：16,11,8,4 / 2：36,15 | 0.765 / 1.0 | 0.765 / 0.744；0.569 / 0.569 | 0.116 / 0.001 | 0.237 / 0.009 | 2 / 2 | 0.559 / 0.311 |
| A_cov_largest_map | louvain / spectral | 5：8,7,5,4,4 / 2：37,14 | 0.549 / 1.0 | 0.765 / 0.893；0.569 / 0.569 | 0.075 / 0.001 | 0.228 / 0.034 | 2 / 2 | 0.476 / 0.377 |
| B_ge3_direct（主 B） | threshold_cc_auto | 跳过（无平衡候选） | 0 | 0.549 / — | 0 | 0 | 0 | — |
| B_ge3_direct（主 B） | louvain | 4：19,12,10,10 | 1.000 | 0.824 / 0.824 | 0.316 | 0.325 | 3 | 0.374 |
| B_ge3_direct（主 B） | spectral_k2 | 2：26,25 | 1.000 | 0.647 / 0.647 | 0.068 | 0.063 | 2 | 0.279 |
| B_ge3_tracks | louvain / spectral | 3：20,19,12 / 2：39,12 | 1.0 / 1.0 | 0.824 / 0.824；0.686 / 0.686 | 0.330 / **0.124** | 0.372 / **0.277** | 2 / 1 | 0.123 / 0.039 |
| B_ge2_direct | louvain / spectral | 4：19,11,11,10 / 2：39,12 | 1.0 / 1.0 | 0.824 / 0.824；0.686 / 0.686 | 0.311 / **0.124** | 0.322 / **0.277** | 3 / 1 | 0.396 / 0.139 |
| B_ge2_tracks | louvain / spectral | 3：20,19,12 / 2：39,12 | 1.0 / 1.0 | 0.824 / 0.824；0.686 / 0.686 | 0.330 / **0.124** | 0.372 / **0.277** | 2 / 1 | 0.145 / 0.050 |
| **B_plain_ge3_tracks（次）** | threshold_cc_auto | 跳过（无平衡候选） | 0 | 0.549 / — | 0 | 0 | 0 | — |
| **B_plain_ge3_tracks（次）** | louvain | 4：20,11,11,9 | 1.000 | **0.843** / 0.843 | **0.346** | 0.343 | 3 | 0.293 |
| **B_plain_ge3_tracks（次）** | spectral_k2 | **2：33,18** | 1.000 | **0.765** / 0.765 | **0.266** | **0.300** | 2 | 0.186 |

- **主表示 `A_cov` 在 stairs 完全没有恢复两场景**：
  - `cov` 只覆盖 39/51 图，auto 仅聚 27 图（coverage 0.529），24 个 outlier 中含 12 个未注册图；4 个簇中 2 个混合（簇0：split1 3 + split2 7；簇2：split1 2 + split2 5），ARI 0.082、NMI 0.180，低于基线 Louvain（ARI 0.279）且未达 P3 的 ΔARI≥0.10。
  - Louvain 有 5 个簇（12,12,7,4,4），仅 4,4 两个小簇纯，前 3 簇全混合，ARI 0.072 反而低于基线 0.279；spectral k=2 分成 38/13（两簇都混合，ARI 0.030 与基线 0.012 几乎无差）；甚至 oracle 阈值也只有 ARI 0.124（3 簇 22,11,4，其中 22 和 11 混合）。
  - 原因与配对分析一致：stairs 两个 map 本身混合（map0 9+9，map1 14+14），共视图内部强边既包括同场景也包括大量跨场景强匹配；共视权重无法提供独立于几何图的场景语义。
- **次要 B 表示有局部改善但仍是混合簇**：
  - `B_plain_ge3_tracks`：Louvain 4 簇 20,11,11,9（簇0 纯 split1 20；其余三簇混合），ARI 0.346（相对基线 +0.067，未达 P3 的 +0.10）；spectral k=2 分 33（split1 17 + split2 1）与 18（split1 11 + split2 22），purity 0.765、ARI 0.266（基线 0.012，+0.255）、NMI 0.300（基线 0.021，+0.279），覆盖率 1.0 → 达到预注册 P3（spectral k=2）但**不是两个干净簇**，两簇都混合，仍未恢复真实 scene 边界。
  - `B_ge3_tracks` / `B_ge2_direct` / `B_ge2_tracks`：spectral k=2 产出 39,12：小簇 12 全为 split1（纯），大簇 39 混合（split1 16 + split2 23），purity 0.686、ARI 0.124（+0.112）、NMI 0.277（+0.255）→ 也刚好过 P3 门槛，但 ARI 绝对值仅 0.124，远非"恢复两场景"。
  - `B_ge3_direct`（预注册主 B）AUC 0.575，Louvain ARI 0.316（19 纯 split1 + 三个混合簇），spectral 0.068，未能显著超过基线；`b_support_ratio` 在 ETs 上甚至 AUC 0.550（方向反转：cross 中位 0.58 > same 0.46），因样本少的跨场景配对分母小、冲突跳过少。

---

## 7. 预注册判据逐项核对

| 判据 | 表示 | 实测 | 结果 |
|---|---|---|---|
| P1 stairs AUC≥0.65 | **A_cov（主）** | 完整配对视 **0.537**（regU 0.575；最大 map 子集 0.678 仅诊断） | **False** |
| P2 过滤≥50%强跨且保留≥80%强同 | **A_cov（主）** | 最低正阈值 T0 时强同仅保留 74%（13/50 为 0）；fc≥50% 时最好保留强同 38% (@T=56) | **False** |
| P3 GT-free 聚类明显改善且 ETs 不差 | **A_cov（主）** | auto: ΔARI +0.082、coverage 0.529<0.80、ETs guard 失败；Louvain ΔARI −0.208；spectral ΔARI +0.018；均未过 stairs 门槛 | **False** |
| **主判据（主表示）** | A_cov | P1∨P2∨P3=False | **未达（负）** |
| P1（次） | b_plain_ge3_tracks | stairs AUC **0.657**≥0.65 | 通过（次） |
| P2（次） | 全部 14 个次表示 | 无一可行（最接近 b_ge2_direct 47.4% 过滤跨 @80% 同；b_plain 36.8%） | 全部 False |
| P3（次） | b_plain_ge3_tracks | spectral k=2：stairs ARI 0.266 vs 基线 0.012（+0.255）、NMI 0.300 vs 0.021（+0.279）、purity 0.765 vs 0.588（+0.176）、coverage 1.0；ETs 同方法 ARI 0.739=purity 0.864=基线，不变差 | 通过（次） |
| P3（次） | b_ge3_tracks / b_ge2_direct / b_ge2_tracks | spectral k=2：stairs ARI 0.124（+0.112）、NMI 0.277（+0.255）、purity 0.686（+0.098）、coverage 1.0；ETs guard 通过（ΔARI −0.002 ~ −0.011，purity 不变） | 通过（次），但绝对 ARI 低 |

**总体分类：`negative_primary_secondary_positive`** —— 以 3D 共视/track 为主的新表示实验未达到预注册正判据；2D 轨迹的两个变体（含后加入预注册的 clean-only 变体）在次要评估中达到 P1 或 P3，但 P2 全部失败且聚类绝对纯度仍不足，只能作为探索性线索，不能宣称"成功替代两两匹配图"。

---

## 8. 资源、清理与完整性

- **耗时**：总脚本 **21.87 s**（含输入读取、2 次重建、Scheme A/B、配对/阈值/聚类评估、清理与哈希核对；外部 wall 22.5 s）。其中重建合计 19.04 s（ETs 9.34，stairs 9.70；mapping 8.92+8.10=17.02 s，DB 导入 1.32 s，RANSAC 0.60 s）；Scheme B 2D 轨迹 0.23+0.23=0.46 s；分析/聚类/评估约 2.4 s。
- **CPU/RSS（psutil 0.2 s 采样，仅监控重建阶段）**：
  - ETs：进程 CPU 平均 131.4%，峰值 354.7%；系统 CPU 峰值 22.6%；RSS 峰值 153.3 MB（均值 130.4 MB）。
  - stairs：进程 CPU 平均 115.5%，峰值 503.8%（瞬时 >400%，4 线程 + OpenMP/BA 短时并行；平均受控）；系统 CPU 峰值 34.9%；RSS 峰值 133.5 MB（均值 127.6 MB）。
  - RANSAC 日志确认 matcher 线程创建行数=4（`SiftMatchingOptions.num_threads=4`）；mapper `num_threads=4`；OMP/MKL/OPENBLAS/NUMEXPR=4；单任务顺序执行，无 GPU。
- **临时文件清理**：`EXP-031_tmp` 内 DB/重建/COLMAP 日志 17 文件、9,239,644 B（8.81 MiB）已删除，`exists_after=False`；`EXP-031_console.log` 为运行重定向临时日志已删除；只保留 `EXP-031_{track_covisibility_clustering.py, preregistration.json, results.json, analysis.log, pairs_summary.csv, report.md}`。
- **完整性**：脚本前后对 15 个受保护目标（`work/featureout/ETs`、`work/featureout/stairs`、`data`、`run_local.py`、`third_party/{h5_to_db,database,metric}.py`、`learning/notes`、`learning/PROGRESS.md`、`learning/experiments/{INITIAL_REVIEW,EXPERIMENT_SESSION,EXPERIMENT_LOG}.md`、`EXP-024_pairs_summary.csv`、`EXP-024_results.json`、`EXP-031_preregistration.json`）做文件数/大小/mtime_ns/sha256 快照对比：**all_unchanged=True**（脚本运行期间无改动）。之后仅按任务要求向 `EXPERIMENT_LOG.md` 追加 EXP-031 一行（该追加不在脚本快照内，其余目标不变）；未提交 Kaggle。

---

## 9. 异常、偏差与透明记录

1. **阈值候选修正（未重跑重建）**：初版 `threshold_tradeoff` 用固定 `T=1.0` 作为"排除零边"的最低阈值，对取值 (0,1) 的 jaccard/overlap/cosine/b_support_ratio 会错误地过滤所有边。发现后在脚本中改为 `T0 = min positive weight / 2`（严格排除零边且保留全部正边），并从已保存的 `EXP-031_pairs_summary.csv` 重算阈值权衡段、更新 `results.json`/`analysis.log`；未重跑 DB/RANSAC/mapping，整数权重（cov、b_* counts）结果完全不变；`criteria` 重算后与修正前逐字节一致（所有 P2 仍 False，P1/P3 不受影响）。`results.json` 中有 `threshold_tradeoff_revision` 记录，`analysis.log` 顶部有 NOTE。
2. **pycolmap 多 map 重叠**：本次 stairs 单次 `incremental_mapping` 返回 2 个 map 大小 [18,28]，但 7 张图同时出现在两个 map（并集 39）；EXP-030 也观察到 overlap 0–3 张图。按预注册规则，跨 map 同配对权重取最大值（map 图片互斥时等价并集）；已记录重复图片数=7 与每图注册 map 列表（pairs CSV `maps_a/maps_b`）。
3. **mapping 的随机性**：仅 1 次独立 RANSAC+mapping/数据集（预注册允许、时间预算内不重跑追正）；历史 EXP-030 stairs 3 次 map 大小 [4,25]/[3,43]/[3,25]、唯一注册 28/43/28，本次 39 处于其波动范围内；单次结论对 mapping 具体分支有依赖，尤其注册集合与 `cov=0` 的强同边数量。
4. **stairs mapping 有 7 条 Linear solver failure 日志**（EXP-030 也有 LM 失败记录，但未影响 map 产出/统计；原始日志随临时目录删除，计数已存 results）。
5. **ETs "mixed=True" 日志字段**：指该 COLMAP map 同时含两个 GT 主场景（22/22 全部注册在 1 个 map），不是场景混合错误；配对/聚类显示 ETs 两场景 3D 共视几乎不重叠（AUC 1.0）。
6. **auto 阈值规则的尺度偏差**：预注册 auto 用全部唯一权重候选，ETs 在基线（T=754）和 A_cov（T=729）都会过分割成 3 簇（因为模块度在高阈值下切出致密子群更高）；run_local 原始 [30,500] 范围基线 T=74 完美。P3 使用预注册规则同口径比较（不事后改规则），同时在报告/结果中保留 runlocal 范围版本与 oracle 诊断。
7. **同图多观测 3D 点**：`point.track.elements` 中同一图片可能出现多个 2D 观测（ETs 2,955 点、stairs map0 40、map1 105）；共视定义严格按"去重图片集合"计，不重复计数。
8. **sklearn 不可用**：环境 `sklearn` 与 numpy 2.2.6 二进制不兼容；ARI/NMI 全自写并做过手工算例校验（不影响指标定义：NMI 用算术平均归一化）。

---

## 10. 结论与局限

1. **主结论（负）**：用 COLMAP 重建的 3D 点共视/track 关系替换两两匹配图，在 ETs 上表示质量极高（AUC=1.0，强同边零损失，oracle 阈值可完美恢复 2 场景+3 outlier），但在 stairs 重复结构下**没有改善、反而更差**：完整配对视 AUC 0.537（低于 raw 0.568/DB 0.559），未注册图造成覆盖缺口（39/51），且混合 map 里的强跨边（如 `3704934↔3745156`）仍有大量共享 3D 点（cov=190；强跨中位 54~72 vs 强同 40~52），3D 多视图三角化并不能区分几何自洽的重复结构假匹配；阈值权衡和 GT-free 聚类均未达预注册标准。
2. **为什么会这样**：COLMAP 三角化/BA 只保证几何自洽（重投影误差、三角化角、track 一致），不保证语义身份。stairs 重复楼梯纹理让跨场景错误匹配在多视图下同样自洽，于是两个真实场景被融合进同一个混合 map（map0 9+9、map1 14+14）并产生跨场景 3D 点；在此 map 上派生的共视图只是同一混合几何模型的另一种投影，因此无法"无中生有"地恢复场景语义。共视边还受注册/可见性偏差影响：跨场景强匹配往往涉及重复纹理密集视角，反而更容易被共同注册、拿到较高 cov。
3. **次要 2D 轨迹的线索**：不需要重建的 2D tracks 中，带"每图至多一个 keypoint"一致性和冲突剔除的 clean-component 计数 `b_plain_ge3_tracks`（以及轨道轨迹的 spectral k=2）在 stairs 上给出了小幅但统计上可见的改进（AUC 0.657；ARI 0.266 vs 0.012），说明**跨图匹配冲突/一致性**确实包含一些相对 raw pair 计数的额外信息；但它仍远未恢复两个干净场景（两个 spectral 簇都混合，Louvain 3/4 簇混合），阈值权衡也失败，且是 10 个次表示中的个别过线（多重比较风险），只能作为后续研究假设（如把轨迹冲突度作为边权/特征、或与匹配消歧结合），不能当作已验证的正算法。
4. **局限**：单次随机重建（每数据集 1 次）；固定 greedy 顺序的 2D track（按 raw match 数降序，冲突跳过）；聚类只评估 3 类 GT-free 方法（未引入图神经网络/学习式边权）；ETs 与 stairs 各只有 1 个本地样本对；GT 仅用于评估/诊断；不涉及 Kaggle 提交或核心代码改动。

---

## 11. 产出文件

- `work/experiments/EXP-031_preregistration.json`：预注册假设、定义、判据（映射/重建前写入）
- `work/experiments/EXP-031_track_covisibility_clustering.py`：完整可复现实验脚本（纯 CPU 4 线程）
- `work/experiments/EXP-031_results.json`：完整结构化结果（环境、输入哈希、重建/轨迹统计、配对分布/AUC、强边、阈值曲线、各图×方法指标与标签、判据、资源、清理、完整性）
- `work/experiments/EXP-031_analysis.log`：运行分析日志（含修正后的阈值段）
- `work/experiments/EXP-031_pairs_summary.csv`：1506 行 × 31 列全配对表（ETs 231 + stairs 1275）：GT 类别、raw fresh/EXP-024 基线、A 共视 5 权重、B 轨迹 7 权重、注册 map 信息、强边标记
- `work/experiments/EXP-031_report.md`：本报告
- `learning/experiments/EXPERIMENT_LOG.md`：追加 EXP-031 一行（状态"已完成，结果待讲解"）
