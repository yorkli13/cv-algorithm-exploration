# 04 图片检索与候选配对

> 状态：待学习
> 前置：`03_aliked_features.md`
> 对应代码：`kernel_baseline_py313` / `kernel_gpu_v3` 中的 `get_global_desc()`、`get_image_pairs_shortlist()`；本地 `run_local.py` 的 `get_exhaustive_pairs()`

## 本阶段要回答的问题

1. 为什么不能对所有图片做 exhaustive 两两匹配？
2. DINOv2 全局特征在 shortlist 中起什么作用？
3. `sim_th`、`min_pairs`、`exhaustive_if_less` 分别控制什么？
4. shortlist 的核心矛盾是什么？
5. 为什么本地的 ETs 做 exhaustive 是合理的，但隐藏测试大 dataset 不行？

## 关键参数

| 参数 | 作用 | 调大/调小的影响 | 当前项目设置 |
|---|---|---|---|
| `sim_th` | | | GPU v3: 0.2；CPU v2: 0.25 |
| `min_pairs` | | | GPU v3: 50；CPU v2: 30 |
| `exhaustive_if_less` | | | 小数据集直接全配对 |

## 核心矛盾

- 配对太少：同场景图片可能没有边 → 注册率下降、map 碎片化
- 配对太多：计算量增加，错误跨场景配对增加 → 混场景/噪声
- 视觉相似 ≠ 同一场景（例如重复结构、不同葡萄园）

## 代码阅读

`get_image_pairs_shortlist()`：

- DINOv2 特征如何归一化和计算距离？
- `dm <= sim_th` 和 `argsort(dm)[:min_pairs]` 分别什么时候生效？
- 最终返回的是图片索引对列表。

## 小观察任务（待做）

- [ ] 对一个已有 dataset，统计不同 `min_pairs` 下的候选 pair 数量变化
- [ ] 思考：若某张图的 top-50 邻居大多来自另一个相似场景，会发生什么？

## 我的理解（用自己的话复述）

待补充。

## 自测题

1. `sim_th` 设得太小（严格）和太大（宽松）分别有什么风险？
2. 为什么高分方案会选择较高的 `min_pairs`，而不是只保留最相似的几张？

## 待解决问题

- ...
