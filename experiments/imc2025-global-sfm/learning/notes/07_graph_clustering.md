# 07 场景聚类与匹配图

> 状态：待学习
> 前置：`06_colmap_sfm.md`、`01_competition_and_metric.md`
> 对应代码：`run_local.py` 的 `compute_graph_clusters()`、`compute_graph_clusters_auto()`；notebook 中的 `auto_graph_clusters()`

## 本阶段要回答的问题

1. 为什么需要场景聚类？COLMAP 的 map 和真实 scene 有什么关系？
2. 匹配图如何构造？节点和边权分别是什么？
3. 阈值过滤边后，连通分量代表什么？
4. modularity 是什么？为什么它可以衡量图划分是否清晰？
5. 为什么 ETs 适合自动图聚类，而 stairs 不适合？
6. 聚类错误会如何影响 mAA 和 clusterness？

## 关键流程

```text
COLMAP database
  ↓ 读取 two_view_geometries 的 inlier 数
构建加权匹配图
  ↓ 枚举阈值
连通分量划分
  ↓ 计算 modularity
满足条件 → 使用图聚类标签
不满足 → 保留 COLMAP 自己的 map
```

## 代码阅读

- `compute_graph_clusters_auto()`：
  - 阈值范围是多少？（`min_threshold=30`、`max_threshold=500`）
  - 为什么只考虑大小 >= 3 的分量？
  - 为什么最大分量占比超过 0.8 要跳过？
  - `eligible = ...` 选择划分的规则是什么？
  - 返回值 `None` 代表什么？
- `run()` 中如何把 graph labels 应用回预测结果？
- 未注册图片为什么必须保持 outlier？

## 规划实验

### 实验主题：图聚类开关与 dataset 差异

- 对照组：不启用图聚类（保留 COLMAP maps）
- 实验组：启用 auto 图聚类
- 数据集：先 ETs，再观察 stairs
- 观察指标：scene 数量、哪些图片被分成 outlier、score、mAA、clusterness、modularity、阈值
- 重点：解释为什么同一算法在两个数据集上结论不同

## 常见误区

- 盲目相信固定 inlier 阈值
- 认为“分出的簇越多越准确”
- 把离群图片强行放进某个 scene
- 只针对 ETs 调参，然后假设能迁移到所有 dataset

## 我的理解（用自己的话复述）

待补充。

## 自测题

1. 如果两张不同场景的图片因重复结构产生了 50 个 inlier，图聚类会发生什么？
2. 如果把一个真实 scene 拆成两个簇，mAA 和 clusterness 分别会怎样变化？
3. 为什么 auto 逻辑需要在“多分几个 scene”和“保持一个 scene”之间做取舍？

## 待解决问题

- ...
