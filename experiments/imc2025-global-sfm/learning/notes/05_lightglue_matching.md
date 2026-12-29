# 05 特征匹配：LightGlue

> 状态：待学习
> 前置：`03_aliked_features.md`、`04_retrieval_and_shortlist.md`
> 对应代码：`run_local.py` 的 `match_with_lightglue()`；notebook cell 中的 `match_with_lightglue()`

## 本阶段要回答的问题

1. 特征匹配在做什么？为什么两个图片的 descriptor 不能直接“相等”？
2. LightGlue 的输入是什么？输出是什么？
3. 为什么要构造 LAF（Local Affine Frame）？
4. `min_matches` 过滤的是什么？为什么阈值会影响后续重建？
5. 匹配数量越多越好吗？错误匹配会怎样影响 RANSAC 和 COLMAP？

## 关键参数

| 参数 | 作用 | 调大/调小的影响 | 当前项目设置 |
|---|---|---|---|
| `min_matches` | | | GPU baseline: 15；GPU v3: 40；本地调参曾测 45/60 |
| `mp` | | | CUDA 时开启 mixed precision |
| `width_confidence` / `depth_confidence` | | | -1（关闭提前停止） |

## 代码阅读

`match_with_lightglue()`：

- 如何从 h5 中读取 keypoints 和 descriptors？
- `KF.laf_from_center_scale_ori(kp[None])` 在做什么？
- `idxs` 的形状和含义是什么？
- 匹配数小于 `min_matches` 时如何处理？
- 结果如何写入 `matches.h5`？
- `--gpu-pace` 在哪里生效？

## 规划实验

### 实验主题：`min_matches` 消融

- 唯一变量：`min_matches`（例如 15 → 45 或 60）
- 控制变量：同一 dataset、相同特征数和 resize、相同聚类配置、相同 GPU pace
- 观察指标：score、mAA、clusterness、注册图片数、COLMAP map 数、配对数量、耗时
- 要求：先在实验模板写预测，再运行

## 常见误区

- 只看 raw match 数，不看几何验证后的 inlier 数
- 认为匹配越多一定越好，忽略跨场景/重复纹理带来的错误匹配
- 混淆“匹配数量”和“COLMAP 注册图片数”

## 我的理解（用自己的话复述）

待补充。

## 自测题

1. 一对图片有 500 个 LightGlue 匹配，但只有 20 个几何一致，这 500 个匹配会怎样影响后续？
2. 如果 `min_matches` 设置过高，数据集中可能出现什么现象？
3. 为什么规则化的 RANSAC + COLMAP 仍然不能完全弥补大量错误匹配？

## 待解决问题

- ...
