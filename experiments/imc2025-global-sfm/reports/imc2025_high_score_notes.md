# IMC2025 高分方案学习笔记

日期：2026-12-14

来源：Image Matching Challenge 2025（主赛，已结束）的公开 writeup、公开 notebook 和 Kaggle recap。
注意：这些分数是主赛 private LB，不是 Ongoing 赛；Ongoing 的测试集和运行环境不同，但方法可迁移。

## 公开成绩

| 名次 | 队伍 | Private | 核心路线 |
|---|---|---:|---|
| 1 | ns64 | 56.00 | MASt3R 半稠密匹配 + 多路 shortlist |
| 2 | Nazarko99 | 52.05 | GIM 训练的 LightGlue/SuperPoint + ROI crop |
| 3 | Roni Heka | 49.05 | ALIKED + LightGlue + rotation retry + 5x5 tiling |
| 4 | xtcpete | 47.88 | RDD / 自研匹配，linear transformer 场景分类 |
| 6 | never-happen | — | 方向校正 + 全 pair 初筛 + 多尺度/分块/裁剪 |
| 10 | Team Sony Matching | — | KeyNet-AdaLAM 筛 pair + ROI 重匹配 + MAGSAC |
| 11 | motono0223 | — | ALIKED 8192 + DINOv2 top150 + 局部验证 + 图聚类 |

## 1st：ns64，56.00

核心不是传统 detector，而是 **MASt3R 半稠密匹配**：

- 局部特征仍用 ALIKED(4k, resize 1280) + MagicLeap SuperPoint(4k, resize 1600)；
- MASt3R 同时使用 dense 和 sparse 匹配，并把 ALIKED/SuperPoint 的关键点送进 MASt3R 匹配头；
- shortlist 是多个检索器集成：
  - MASt3R-ASMK，top 25；
  - MASt3R-SPoC，top 10；
  - DINOv2，top 10；
  - ISC，top 10；
- 不做最终聚类，COLMAP 直接从全部图像建图；
- 用 GLOMAP 替代 COLMAP 没有提升；
- 尝试过 monocular depth 过滤误匹配，没有效果；
- VGGT 的 tracking 头本地有效，但提交时超时；
- 公开 notebook 依赖 Python 3.11 的自定义 CUDA 库和 py311 wheels，不能直接在当前 Ongoing 的 Python 3.13 环境运行。

可迁移结论：

- 多路 shortlist 的召回率非常重要；
- MASt3R 对 doppelganger/大视角变化很强，但工程成本高；
- 传统 ALIKED+LG 并不是唯一路线，1st 的稀疏消融也能到 55.31。

## 2nd：Nazarko99，52.05

- 核心是 **GIM（Generalizable Image Matcher）** 训练的 LightGlue，配合 SuperPoint；
- 特征端混合 ALIKED / SuperPoint / SIFT；
- 先轻量匹配筛 pair，再对剩余 pair 做 ALIKED+LightGlue+SIFT；
- 对匹配密集区域做 **ROI crop**，再在更高分辨率重匹配；
- 使用多 GPU 并行。

可迁移结论：

- ROI crop 是比全图 tiling 更省算力的局部重匹配方案；
- 多特征端 ensemble 有用，但实现和耗时都更高；
- GIM 权重是 LightGlue 可直接使用的权重，后续可以尝试，优先级低于 TTA。

## 3rd：Roni Heka，49.05

这是最适合当前 baseline 的路线：

1. DINOv2 shortlist：
   - `min_pairs=50–60`（每张图至少 50–60 个候选）；
   - `sim_th=0.2`；
2. 初次匹配：
   - ALIKED + LightGlue；
   - longside 960，max_keypoints 4096；
   - 少于 40 个 inlier 的 pair 视为失败；
3. rotation retry：
   - 对失败 pair，把其中一张图旋转 90/180/270 度重试；
   - 处理横竖方向不一致的数据；
4. tiled matching：
   - 对通过初筛的 pair，把每张图切成 4 个象限；
   - 再加一张原图缩放到一半，组成 5 张图；
   - 两张图之间做 5x5 = 25 次匹配；
   - tile longside 1024 或 1216，max_keypoints 4096；
5. 把 tile 坐标系还原到原图，RANSAC 过滤，和初次匹配的 keypoints 合并；
6. 所有图像直接送 COLMAP，不显式做最终场景聚类；COLMAP 自己会生成多个 model。

关键数据：

- 不做 tiling：一对图约 457 个对应点；
- 做 tiling：约 4224 个对应点，提升接近一个数量级；
- ETs 66.67，stairs 4.3，训练集平均 56.71，private 49.05。

可迁移结论：

- 不需要换模型，单靠 **更高召回 shortlist + rotation retry + tiling** 就能从 baseline 提升到接近 50；
- tiling 是当前最值得优先实现的实验；
- stairs 仍然是硬骨头，所有队伍都低。

## 4th / 6th / 10th / 11th 的可迁移技巧

- 4th：用 MegaDepth 训练一个二分类模型判断两张图是否同场景，再用 NetVLAD 兜底；说明场景聚类可以学习，但成本高。
- 6th：
  - 先用方向检测模型把所有图旋转到一致方向；
  - 所有 pair 先做轻量 ALIKED+LG 匹配，再按匹配数选 top `k*log(n)/(n-1)`；
  - 多尺度 1024/1280/1536/2048 重匹配；
  - 4 分块 + 高密度区域 crop；
  - 结论：完全依赖匹配数聚类在 fbk_vineyard/stairs 上不可靠；COLMAP 参数调优收益小。
- 10th：
  - 动态 top-k：重复结构场景用很小的 k，避免跨场景错配；
  - KeyNet-AdaLAM 先做 pair 过滤；
  - MAGSAC++ 几何验证；
  - 不做全量 `match_exhaustive`。
- 11th：
  - DINOv2 top150 候选；
  - 用 ALIKED 局部描述子做 mutual-NN 预验证；
  - 只对通过验证的 pair 跑 LightGlue；
  - 8192 keypoints、resize 1536；
  - Louvain 聚类后按场景分别建图，再用 COLMAP `model_merger` 合并。

## 共同规律

1. **pair selection 决定上限**：top teams 都在提高 shortlist 召回率，而不是只调 COLMAP。
2. **ALIKED + LightGlue 仍是性价比最高的强 baseline**；1st/2nd 才需要 MASt3R/GIM 这类额外模型。
3. **高分辨率、多尺度、tiling/ROI** 是传统匹配路线的主要增益来源。
4. **旋转/方向校正** 对杂乱数据是低成本高收益。
5. **COLMAP 很稳健**：多场景数据可以直接一起送进去，显式聚类不是必须；聚类做不好反而掉分。
6. **U-Net 分割不是高分方案的核心**；1st 试过 depth 过滤也失败。分割最多作为辅助 mask，不值得作为第一优先级。
7. 模型训练/微调不是主流；top teams 主要是推理时增强、pair 筛选和多模型组合。

## 对 Ongoing 的落地优先级

P0（已有）：
- 官方 baseline + 4096 features；
- 条件式 auto graph clustering。

P1（最优先，直接可做）：
- shortlist 改成高召回：`min_pairs=50`，`sim_th=0.2`；
- 初次匹配 960/1024，4096 features；
- 对失败 pair 做 90/180/270 rotation retry。

P2（最大增益）：
- 对通过初筛的 pair 做 4 tile + half-image 的 5x5 tiling；
- tile longside 1024–1216；
- 合并 keypoints 后送 COLMAP。

P3：
- 多尺度重匹配（1024/1280/1536）；
- ROI crop（DBSCAN 找高密度匹配区域）；
- 方向检测模型统一图像方向。

P4（更重）：
- GIM LightGlue 权重；
- SuperPoint/ALIKED ensemble；
- MASt3R（受 Python 3.13 wheel 限制，暂不作为第一优先）。

## 环境限制

- 1st 的公开 notebook 依赖 py311 自定义 CUDA 库和 cp311 wheels，当前 Kaggle Python 3.13 不能直接复用。
- 3rd 的 ALIKED/LightGlue/TTA 路线只依赖现有包，最适合先做。
- 任何新模型都要确认是 py3.13 兼容的纯 Python 包或 cp313 wheel。

## 参考

- 1st: https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/ns64-1st-place-solution
- 2nd: https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/nazarko99-2nd-place-solution
- 3rd: https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/roni-heka-3rd-place-solution
- 6th: https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/never-happen-6th-place-solution
- 10th: https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/team-sony-matching-10th-place-solution
- Kaggle recap: https://www.kaggle.com/blog/a-recap-of-the-2025-image-matching-challenge
