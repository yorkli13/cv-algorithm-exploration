# 03 特征提取：ALIKED

> 状态：待学习
> 前置：`02_environment_and_data.md`
> 对应代码：`run_local.py` 的 `detect_aliked()`；notebook cell 的 `detect_aliked()`

## 本阶段要回答的问题

1. 什么是 keypoint？什么是 descriptor？
2. ALIKED 提取后得到哪些数据？存到 `keypoints.h5` / `descriptors.h5` 里的是什么？
3. `num_features`、`resize_to`、`detection_threshold` 分别控制什么？
4. 特征点越多一定越好吗？为什么？
5. 为什么缩放图片尺寸也会影响特征质量和速度？

## 关键参数

| 参数 | 作用 | 调大/调小的影响 | 当前项目设置 |
|---|---|---|---|
| `num_features` | | | GPU: 4096；CPU fallback: 512 |
| `resize_to` | | | 1024 |
| `detection_threshold` | | | 0.01 |

## 代码阅读

- `detect_aliked()`：
  - 图片如何加载、resize？
  - 输出的 keypoints 坐标是在什么坐标系下？
  - `keypoints.h5` 和 `descriptors.h5` 的 key 和 shape 是什么？
  - `--gpu-pace` 在哪里休眠？

## 规划实验

### 实验主题：特征数量对比

- 唯一变量：`num_features`（例如 2048 vs 4096）
- 控制变量：dataset、resize、min_matches、聚类配置、GPU 等
- 观察指标：score、mAA、clusterness、注册数、特征提取时间、匹配时间
- 要求：运行前先写预测

## 我的理解（用自己的话复述）

待补充。

## 自测题

1. 如果 `descriptors` 维度相同但 keypoints 数量增加，匹配阶段计算量大致如何变化？
2. 如果图片分辨率很低，把 `resize_to` 从 1024 升到 2048 一定会提升吗？为什么？

## 待解决问题

- ...
