# IMC2025 术语表

> 用法：遇到新术语时先在这里补一句自己的理解；定义保持简短，详细原理写在对应笔记里。

## 任务与数据

| 术语 | 简短定义 | 对应笔记 / 易混点 |
|---|---|---|
| dataset | 一组图片的集合，例如 ETs、stairs | 一个 dataset 内可能包含多个 scene |
| scene | 同一真实地点/场景的图片分组 | 不能直接把 dataset 名当 scene 名 |
| outliers | 不属于任何可重建场景的离群图片 | 提交里用 `scene=outliers` 表示 |
| train_labels.csv | 训练集真值：dataset、scene、image、R、t | 本地评测使用 |
| train_thresholds.csv | 每个 scene 对应的评测阈值 | 与 mAA 有关 |
| hidden test | 真正评分时替换的隐藏测试集（约 1300 张图） | 示例 test 只是训练场景子集，不等于隐藏测试 |

## 评测指标

| 术语 | 简短定义 | 对应笔记 / 易混点 |
|---|---|---|
| mAA | mean Average Accuracy：相机中心误差在多个阈值下的平均召回 | 受位姿精度和注册覆盖率共同影响 |
| clusterness | 预测簇的纯度指标 | 把不同场景混进一个簇会被惩罚 |
| harmonic mean | 调和平均，类似 F1，对短板敏感 | 总分是 mAA 与 clusterness 的调和平均后再对 dataset 取平均 |
| camera center | 相机在三维空间中的位置，可由 R、t 变换得到 | 不是 `translation_vector` 本身，注意坐标约定 |
| alignment | 用相似变换/Horn 将预测相机中心对齐到真值 | 评测对整体尺度/旋转不敏感 |

## 特征、匹配与检索

| 术语 | 简短定义 | 对应笔记 / 易混点 |
|---|---|---|
| keypoint | 图片中被检测出的关键点（位置等） | 与 descriptor 是一一对应的两类信息 |
| descriptor | 描述关键点局部外观的向量 | 用来计算匹配相似度 |
| ALIKED | 关键点检测 + 描述子提取网络 | 参数 `num_features`、`resize_to` |
| LAF | Local Affine Frame，局部仿射坐标系 | LightGlue 需要 keypoints 的 LAF 信息 |
| LightGlue | 基于注意力的特征匹配器 | 输出匹配索引和分数 |
| DINOv2 | 全局图像特征模型 | 在项目里用于图片检索/shortlist |
| shortlist | 从全部图片对中选出的候选匹配对 | 与 exhaustive 全配对相对 |
| exhaustive | 所有图片两两配对 | 小数据集可行，大 dataset 计算量大 |
| `sim_th` | DINOv2 相似度阈值 | 太严会漏召回，太松会增加错误配对 |
| `min_pairs` | 每张图至少保留的候选邻居数 | 平衡召回率和计算量 |
| `min_matches` | 保留一对图片匹配关系所需的最少匹配数 | 太高会断连，太低会引入噪声 |
| tiling | 把图片切块分别匹配再合并 | 计算量成倍增加 |
| rotation retry | 初次匹配失败后旋转图片再重试 | 处理横竖方向不一致 |
| ROI crop | 在匹配密集区域裁剪后高分辨率重匹配 | 节省算力，实现较复杂 |

## 几何与三维重建

| 术语 | 简短定义 | 对应笔记 / 易混点 |
|---|---|---|
| RANSAC | 从含噪声匹配中迭代估计几何模型的方法 | 用于剔除错误匹配 |
| inlier / outlier match | 符合估计几何模型的匹配 / 不符合的匹配 | 与场景级 outliers 不是同一个概念 |
| two-view geometry | 两张图片之间的几何关系（如基础矩阵） | 用来做匹配验证 |
| COLMAP | 开源 SfM / 三维重建工具 | pycolmap 是其 Python 接口 |
| SfM | Structure from Motion，从多张图片恢复三维结构与相机位姿 | 本项目用增量式 SfM |
| incremental mapping | 逐步选择图片、三角化、注册相机的重建过程 | 可能生成多个 map |
| database | COLMAP 保存图片、关键点、匹配和几何验证结果的 SQLite 数据库 | 在代码中为 `colmap.db` |
| map / reconstruction | 一次重建得到的场景结构及相机位姿 | 多个 map 可能重叠 |
| camera pose | 相机位姿，由旋转 R 和平移 t 表示 | 注意 `cam_from_world` 的方向与格式 |
| `cam_from_world` | 世界坐标到相机坐标的变换 | pycolmap 4.x 中是方法，不再是属性 |
| largest-map | 多 map 重叠时，保留包含图片最多 map 的位姿 | 防止小噪声 map 覆盖大 map |

## 聚类与图

| 术语 | 简短定义 | 对应笔记 / 易混点 |
|---|---|---|
| match graph | 以图片为节点、以匹配/内点数为边权构造的图 | 图聚类的基础 |
| connected component | 连通分量 | 按阈值过滤边后得到的连通组 |
| modularity | 图划分质量的指标，越高说明社区结构越明显 | 项目用它判断是否启用自动图聚类 |
| auto graph clustering | 只有在图划分清晰（modularity 达标）时才使用图聚类，否则保留 COLMAP maps | 避免在 stairs 上强行聚类 |
| `min_modularity` | 启用图聚类的最小 modularity 阈值 | 项目默认 0.35 |

## 工程与资源

| 术语 | 简短定义 | 对应笔记 / 易混点 |
|---|---|---|
| `run_env.ps1` | 本地统一 Python 启动脚本 | 设置 venv 和 DLL 路径，避免 CUDA 静默失败 |
| `--gpu-pace` | GPU 占空比休眠系数 | 本地 `pace=1.0` 时利用率控制在约 50% 以下 |
| GPU utilization | GPU 在一段时间内处于忙碌状态的比例 | 目标保持在 80% 以下 |
| code submission | 提交 Kaggle notebook 版本，由 Kaggle 在隐藏测试上运行 | 状态可能长时间 PENDING |
| incremental submission | 每处理完一个 dataset 就重写一次完整 `submission.csv` | 防止中途失败导致无输出 |
| code competition | 只能提交 notebook，由平台重新运行评分的比赛形式 | 运行时不能联网 |
