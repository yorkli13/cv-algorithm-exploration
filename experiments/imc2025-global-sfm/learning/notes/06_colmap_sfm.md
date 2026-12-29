# 06 几何验证与 SfM：COLMAP / pycolmap

> 状态：待学习
> 前置：`05_lightglue_matching.md`
> 对应代码：`run_local.py` 的 `run()`；`third_party/database.py`、`third_party/h5_to_db.py`

## 本阶段要回答的问题

1. 有匹配点后，为什么还需要 RANSAC / 两视图几何？
2. COLMAP database 里存了哪些表和数据？
3. `import_into_colmap()` 做了什么？
4. `pycolmap.match_exhaustive()` 和 `pycolmap.incremental_mapping()` 分别负责什么？
5. 相机位姿 R、t 从哪里读取？`cam_from_world` 的方向是什么？
6. 为什么重建会产生多个 map？map 重叠时如何选择位姿？

## 核心流程

```text
keypoints.h5 + matches.h5
        ↓  h5_to_db
COLMAP database
        ↓  match_exhaustive (RANSAC / 两视图几何验证)
two-view geometries (inliers)
        ↓  incremental_mapping
多个 map + 每张图的 R、t
```

## 代码阅读

### `run_local.py` 的 `run()`

按顺序找到：

- 导入 COLMAP 数据库；
- `pycolmap.match_exhaustive(database_path)`；
- `mapper_options`（`min_model_size=3`、`max_num_models=25`）；
- `pycolmap.incremental_mapping(...)`；
- 遍历 `maps` 读取 `image.cam_from_world`。

### `third_party/h5_to_db.py`

- `add_keypoints()`：如何创建 camera、image 和 keypoints；
- `add_matches()`：如何把 matches 写入 DB。

### 多 map 与 largest-map

- 为什么同一张图片可能出现在多个 map？
- 按顺序覆盖会有什么问题？
- 当前代码如何用最大 map 的位姿更新结果？

## 规划实验

### 实验主题：位姿选择策略对比

- 对照组：按遍历顺序覆盖
- 实验组：largest-map 选择
- 观察指标：注册图片数、map 数量、score、mAA、clusterness
- 预测：largest-map 是否会让注册数和位姿更稳定？

## 常见误区

- 把 COLMAP 的 map 数量直接当作真实场景数量
- 认为注册成功就说明匹配一定正确
- 混淆 `outliers` 场景和“匹配中的 outlier”

## 我的理解（用自己的话复述）

待补充。

## 自测题

1. 为什么仅有两张图片的高质量匹配还不足以确定三维结构？多张图片带来了什么约束？
2. 如果所有图片都被注册，但 mAA 仍然低，应该检查哪些环节？
3. 如果某张图在多个 map 中，为什么选择错误 map 会影响评测？

## 待解决问题

- ...
