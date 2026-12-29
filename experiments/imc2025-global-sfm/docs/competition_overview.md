# Image Matching Challenge 2025 Ongoing — 项目卡片

> 更新：2026-12-12  
> 状态：Kaggle 滚动榜，作为 2026 挑战；截止 2027-10-22  
> 本地目录：`projects/imc2025/`

## 1. 一句话

给一组没有场景标签、可能混有多个场景的图片，先聚类出场景，再用 SfM 估计每张图的相机位姿（旋转 R + 平移 T），按 Kaggle 指标评分。

## 2. 比赛事实

| 项目 | 内容 |
|---|---|
| 比赛 | Image Matching Challenge 2025 Ongoing |
| 平台 | Kaggle，Research Code Competition |
| 系列 | Image Matching Workshop（CVPR）系列赛；2025 正赛的滚动版 |
| 上线 | 2025-11-04 |
| 截止 | 2027-10-22 23:59 UTC |
| 奖金 | 2025 正赛有 $50,000；滚动榜 API 显示无现金奖，主要是榜单和 workshop 曝光 |
| 数据 | 5.22 GB / 2,036 个文件；隐藏测试集约 1,300 张图 |
| 提交 | 只能提交 notebook（Code Competition）；GPU/CPU 各 9 小时；每天 5 次；10 次计分；提交文件上限 20 GB |
| 外部数据 | 允许公开可用的外部数据和预训练模型；禁止联网 |
| 队伍 | 最多 10 人 |
| 当前榜单 | 67 队 / 85 人 / 1,256 次提交；公开可见最高约 48.5 |
| 参考分数 | 社区 baseline ≈45.14；2025 正赛 private 1st 56.00 |

> 注意：`COMPETITIONS.md` 里的 943 队是 2025 正赛，不是这个滚动榜。滚动榜目前只有 67 队，竞争小，但社区热度也低。

## 3. 数据与任务

- 目录结构：`[train/test]/[dataset]/*.png`。
- 一个 `[dataset]` 文件夹可能包含多个场景。例如 `imc2024_lizard_pond` 同时包含 `lizard` 和 `pond`，所以不能把文件夹名直接当场景名。
- `train_labels.csv`：训练集真值，字段包括 `dataset`、`scene`、`image`、`rotation_matrix`（9 个数，行优先）、`translation_vector`（3 个数）。
- `train_thresholds.csv`：官方给的场景相似度阈值参考，可用于聚类。
- 隐藏测试集只在 Kaggle notebook 运行时挂载；本地只能下载 train。
- 场景类型覆盖：phototourism、昼夜/季节变化、航拍、重复结构、自然场景、透明/反光物体等。
- 2025 新增训练场景包括：`amy_gardens`、`fbk_vineyard`、`ETs`、`stairs`，并复用 2023/2024 场景。

输出 `submission.csv`，字段：

```text
dataset,scene,image,rotation_matrix,translation_vector
```

- `scene` 是你预测的簇名，不是官方真值名；评测会把预测簇和真值场景做匹配。
- 只输出成功注册的图像；缺失图像按未注册处理。
- 旋转矩阵按行优先展开成 9 个数，平移向量 3 个数。

## 4. 评测方式

2025 起使用一个新指标，由两部分组成：

1. **mAA（mean Average Accuracy）**：对每个场景的注册相机中心做最优相似变换（Horn/RANSAC）对齐，统计多阈值下的相机中心精度；同时受注册率影响。衡量位姿精度和覆盖。
2. **Clustering score**：预测簇的纯度，即簇里有多少图真的属于对应场景。衡量不要把不同场景混在一起。

最终分数是两者的**调和平均**（类似 F1）：

- 把所有图塞进一个簇：clustering 很低，分数被拉低。
- 只输出少量高置信图：mAA/覆盖很低，分数也被拉低。
- 必须同时保证“位姿准”和“簇干净”。

## 5. Baseline 与提升路线

官方/社区 baseline：

- Notebook：`eduardtrulls/imc25-submission`
- 工具包：`eduardtrulls/imc25-utils`
- 管线：DINOv2 全局特征做检索/聚类 → ALIKED + LightGlue 局部匹配 → pycolmap 增量重建
- 参考分数：≈45.14

典型提升方向：

1. **场景聚类**：DINOv2/CLIP 全局特征 + 相似度阈值/层次聚类/HDBSCAN；处理单场景、多场景和离群图。
2. **检索与配对**：场景内 top-k 检索，避免全量 O(N²)；小场景可退化为 exhaustive matching。
3. **局部匹配**：ALIKED/LightGlue、SIFT/LightGlue、MASt3R/DKM 等；ratio test、RANSAC、match 过滤。
4. **COLMAP 调参**：`ba_refine`、RANSAC 阈值、min matches、初始图像对、失败场景 fallback。
5. **结果过滤**：丢弃低质量注册、异常平移/旋转；必要时给每个簇单独重建。
6. **本地验证**：用 train 场景做 hold-out，按官方指标实现本地评测；模拟隐藏测试的“多场景混合文件夹”。

## 6. 作为练手项目的定位

适合：

- 想练 3D 重建、SfM、特征匹配、COLMAP、检索/聚类和工程部署。
- 想复用 HPatches / 传统几何线。
- 想要一个无截止压力、可以反复提交的比赛。

不适合：

- 只想快速拿奖或只做 2D 任务。
- 不愿意调 COLMAP、处理失败场景和离线打包。
- 机器内存很小：32 GB 对超大场景偏紧，需要降采样或检索式配对。

本地目标：

- 第一个里程碑：跑通官方 baseline，拿到 ≈45 的分数。
- 第二阶段：聚类/检索改进，目标 48–50。
- 交付物：可复现的本地管线、Kaggle notebook、评测报告（分数、耗时、RAM/VRAM、失败案例）、一页 README。

## 7. 本地执行计划

环境：现有 venv `E:\anaconda3\envs\dlt-cp310-cuda130-torch212`（Python 3.10.20，torch 2.12.0+cu130）；已装 pycolmap 3.11.1、kornia 0.8.2、kaggle CLI。硬件：RTX 5070 12GB、32GB RAM。

5 天 baseline 冲刺：

| 天 | 任务 | 产出 |
|---|---|---|
| Day 1 | Kaggle 账号/手机验证/接受规则/API token；下载 train | 数据就位 |
| Day 2 | fork 官方 baseline notebook，在 Kaggle 跑通 | 第一个 LB 分数 |
| Day 3 | 本地跑 1–2 个 train 场景；实现本地指标 | 可复现 baseline |
| Day 4 | 聚类/检索小改进，提交 1–2 次 | 分数对比 |
| Day 5 | 写报告和失败案例 | `reports/imc2025.md` |

之后暂停，按 `PLAN.md` 回 DIBCO/NoduLoCC；2027-05 再冲分。若决定当主线，则扩展到 3 周。

## 8. 主要风险

- **Kaggle 离线打包**：notebook 不能联网，pycolmap、模型权重、依赖都要作为 Kaggle dataset 挂载。
- **COLMAP 时间/内存**：9 小时上限；大场景可能 OOM 或超时。
- **聚类阈值敏感**：阈值偏松会混场景，偏紧会丢图。
- **隐藏测试分布**：本地 train 不能完全代表 test；需要稳健 fallback。
- **提交次数有限**：每天 5 次、10 次计分，不能靠大量试错。
- **无现金奖**：滚动榜主要是学习/曝光，不是奖金赛。

## 9. 链接

- 比赛主页：https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing
- 数据页：https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing/data
- 评测页：https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing/overview/evaluation
- 排行榜：https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing/leaderboard
- 官方 baseline：https://www.kaggle.com/code/eduardtrulls/imc25-submission
- 2025 1st place 方案：https://www.kaggle.com/competitions/image-matching-challenge-2025/discussion/583058
- 1st place 代码：https://github.com/ns-rokuyon/kaggle-image-matching-challenge-2025
- Workshop：https://image-matching-workshop.github.io/

## 10. 学习文档

- 学习档案总入口：[learning/README.md](learning/README.md)
- 当前学习进度：[learning/PROGRESS.md](learning/PROGRESS.md)
- 术语表：[learning/glossary.md](learning/glossary.md)
- 问题清单：[learning/questions.md](learning/questions.md)
- 实验讲解（主文档）：[learning/experiments/INITIAL_REVIEW.md](learning/experiments/INITIAL_REVIEW.md)
- 实验总表：[learning/experiments/EXPERIMENT_LOG.md](learning/experiments/EXPERIMENT_LOG.md)
- 概念笔记目录：[learning/notes/](learning/notes/)
