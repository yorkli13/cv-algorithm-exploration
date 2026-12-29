# IMC2025 学习档案

> 定位：这是学习主线，不是刷榜记录。由学习者主导理解、动手和实验；助手负责讲解、拆解、提示、代码审查和检查理解。

## 1. 学习目标

完成基础阶段后，应能独立解释并动手验证：

1. 一张图片从输入到 `submission.csv` 的完整数据流；
2. 特征提取、候选配对、特征匹配、几何验证、SfM 重建、场景聚类各自解决什么问题；
3. mAA 与 clusterness 的含义，以及它们如何影响总分；
4. 如何设计单变量实验、预测结果、阅读日志和做出结论；
5. 如何发现失败案例，并判断是特征、配对、匹配、重建还是聚类的问题。

## 2. 协作约定

- 学习者负责：提出疑问、先写预测、自己改参数/运行、用自己的话复述结论。
- 助手负责：准备讲义和阅读路线、解释原理、给提示、审查代码与结论、指出证据不足之处。
- 助手可以主动提出实验、准备实验方案并推动进度，但运行前必须让学习者看过并明确同意；不擅自提交 Kaggle、不做大规模实验或修改核心实现。
- 本地 GPU 调参使用 `--gpu-pace` 控制占空比，目标是把 GPU 利用率保持在 80% 以下。
- 先学基础主线，再进入 rotation retry、tiling、ROI、多尺度等高级优化。

## 2.1 运行思路与目标校验

目标：**以积累项目经验和技术理解为主，不以刷榜或自动提交为目标。**

前面项目运行中值得保留的部分：

- 可复现的本地管线、训练真值和本地 metric；
- 标准技术路线：检索/候选配对 → ALIKED 特征 → LightGlue 匹配 → RANSAC/COLMAP → 聚类与位姿写回；
- 具体实验案例：特征数/resize、`min_matches`、自动图聚类、map 选择、tiling 负结果、隐藏测试与示例 test 的区别；
- 工程习惯：记录日志、控制变量、控制 GPU 利用率、增量写输出。

需要纠正的部分：

- 不把 Kaggle 刷分、提交次数、排队状态和打包细节当作学习主线；
- 不一次性叠加多个改动再猜原因；每次实验一个变量，先预测再验证；
- 不要求逐行读代码，优先理解输入输出、为什么需要和失败模式；
- 涉及实验运行、代码修改或平台提交，必须先得到明确指令，避免替学习者做决定；
- 平台环境兼容问题只作为工程背景，需要时再查，不占核心学习时间。

## 3. 文档地图与职责

```text
learning/
├── README.md                     # 本文件：学习总索引
├── PROGRESS.md                   # 当前进度、等待项和恢复点
├── glossary.md                   # 术语表
├── questions.md                  # 问题清单
├── assets/                       # 学习用图片样例（ETs / stairs contact sheet）
├── templates/
│   ├── lesson_template.md        # 概念笔记模板
│   └── experiment_template.md    # 单次实验模板
├── experiments/
│   ├── INITIAL_REVIEW.md         # 实验讲解（原理优先，含诊断与算法探索）
│   ├── EXPERIMENT_SESSION.md     # 独立实验子会话交接说明
│   └── EXPERIMENT_LOG.md         # 实验总表（精简索引）
└── notes/
    ├── 00_project_overview.md
    ├── 01_competition_and_metric.md
    ├── 02_environment_and_data.md
    ├── 03_aliked_features.md
    ├── 04_retrieval_and_shortlist.md
    ├── 05_lightglue_matching.md
    ├── 06_colmap_sfm.md
    ├── 07_graph_clustering.md
    ├── 08_evaluation_and_error_analysis.md
    └── 09_advanced_tta_tiling.md
```

| 位置 | 记录内容 | 不记录内容 |
|---|---|---|
| `learning/notes/` | 概念原理、代码阅读、自己的理解 | 原始日志全文 |
| `learning/experiments/` | 单变量实验设计、预期、结果、结论 | 大段代码复制 |
| `learning/glossary.md` | 术语的简短定义与易混点 | 长篇推导 |
| `learning/questions.md` | 尚未解决的问题、后续想验证的问题 | 已解决但值得保留的可以标注“已解决” |
| `projects/imc2025/reports/` | 项目状态、提交记录、关键决策、公开方案调研 | 教学过程 |
| `projects/imc2025/work/` | 运行日志、特征文件、临时输出 | 长期知识总结 |

原则：**知识放 `learning/notes/`，实验证据放 `learning/experiments/`，项目结论放 `reports/`，原始产物放 `work/`。**

## 3.1 文档边界（避免混用）

| 文档 / 目录 | 负责 | 不负责 |
|---|---|---|
| `notes/00_project_overview.md` | 项目是什么、图片与数据详解、完整流程、每一步为什么需要 | 函数实现、参数默认值、详细公式、面试/项目介绍话术 |
| `notes/01–09_*.md` | 每个主题的核心概念、直觉、权衡和自测题 | 逐行代码讲解、把所有细节一次性讲完 |
| `glossary.md` | 术语的简短中文定义、易混点 | 长篇推导、实验过程 |
| `questions.md` | 记录没想通的问题和后续要验证的问题 | 长篇知识讲解 |
| `experiments/INITIAL_REVIEW.md` | 按“算法原理 → 实验设计 → 现象 → 解释”组织的教学讲解 | 原始日志、源码细节 |
| `experiments/` 其他文件 | 实验队列、单次实验记录、总表、子会话交接、原始日志路径 | 直接把无结论/无教学价值实验带入讲解 |
| `reports/` | 项目进展、提交记录、公开方案调研 | 教学过程、个人理解练习 |
| `work/` | 原始日志、特征输出、临时文件 | 需要长期阅读的总结 |

**代码不是阅读要求：**

- 不需要逐行理解源码；只需要知道每一步的输入、输出和“为什么需要”。
- 代码位置只作为需要查证时的索引，第一遍可以完全跳过。
- 只有当你对某个参数的影响产生疑问、或设计实验需要核对时，才查对应函数或文件。

**单次阅读规则：**

- 每次只读 `PROGRESS.md` 中“本轮阅读范围”指定的 1 个小节（约 3–5 分钟）。
- 一次不要求读完整篇笔记；读完后只需回答 1–2 个检查问题或复述一句话。
- 先保证能讲清概念，再考虑实验；详细实验和代码细节放到后续阶段。

## 3.2 原理优先讲解与实验子会话

### 原理优先讲解规则

每次介绍一个实验，必须按以下顺序，不能直接从分数表开始：

1. **算法原理**：这个实验对应主流程哪一环？输入/输出是什么？
2. **变量含义**：改变的因素在原理上会影响什么？
3. **实验设计**：baseline、唯一变量、控制变量是什么？
4. **运行前预测**：预期观察到什么现象或风险？
5. **实际现象**：结果表、日志、资源、随机性说明。
6. **解释与结论**：现象能否用原理说明？是否符合预测？有什么反例或未定论？
7. **检查问题**：只留 1–2 个小问题确认理解。

### 实验子会话

- 批次执行可交给独立子agent会话，启动前读 `experiments/EXPERIMENT_SESSION.md`。
- 子会话只运行已批准实验，写实验文档与 `work/` 日志；不改学习 notes、`PROGRESS.md` 或核心代码，不提交 Kaggle。
- 没有明确批准的批次时，实验轨道暂停，不空转跑重复/无价值实验。
- 无教学价值或被随机性混杂的实验从教学文档删除，原始日志留在 `work/` 存档。

## 4. 学习路线与状态

| 阶段 | 主题 | 核心问题 | 笔记 | 状态 |
|---|---|---|---|---|
| 0 | 项目全局与图片数据 | 图片数据长什么样？数据如何流动？ | [00_project_overview.md](notes/00_project_overview.md) | 已读完（图片数据 + 数据流） |
| 1 | 任务与评测 | mAA、clusterness、调和平均如何计算？ | [01_competition_and_metric.md](notes/01_competition_and_metric.md) | 已读完第一遍概念并核对检查题 |
| 1.5 | 实验讲解与算法探索 | 原理如何对应实验？ETs/stairs 的现象说明了什么？ | [experiments/INITIAL_REVIEW.md](experiments/INITIAL_REVIEW.md) | 学习中（只读第 0–1 节） |
| 2 | 环境与数据 | 如何保证真的用上 GPU、结果可复现？ | [02_environment_and_data.md](notes/02_environment_and_data.md) | 待学习（在实验讲解之后） |
| 3 | 特征提取 | ALIKED 的输入输出是什么？特征数如何取舍？ | [03_aliked_features.md](notes/03_aliked_features.md) | 待学习 |
| 4 | 检索与候选配对 | 为什么要 shortlist？`min_pairs`/`sim_th` 如何权衡？ | [04_retrieval_and_shortlist.md](notes/04_retrieval_and_shortlist.md) | 待学习 |
| 5 | 特征匹配 | LightGlue 如何匹配？`min_matches` 为什么影响很大？ | [05_lightglue_matching.md](notes/05_lightglue_matching.md) | 待学习 |
| 6 | 几何验证与 SfM | 匹配如何变成 R、t 和三维地图？ | [06_colmap_sfm.md](notes/06_colmap_sfm.md) | 待学习 |
| 7 | 场景聚类 | 匹配图、连通分量、modularity 是什么？ | [07_graph_clustering.md](notes/07_graph_clustering.md) | 待学习 |
| 8 | 评测与错误分析 | 分数低时如何定位原因？ | [08_evaluation_and_error_analysis.md](notes/08_evaluation_and_error_analysis.md) | 待学习 |
| 9 | 高级优化 | tiling/rotation retry/ROI 为何有效或有害？ | [09_advanced_tta_tiling.md](notes/09_advanced_tta_tiling.md) | 待基础完成后 |

## 5. 每次学习单元的固定流程

1. **先看原理**：先读/讲解对应算法环节的输入、输出和“为什么需要”，不先看代码细节和分数表。
2. **再看实验映射**：这个实验只改变哪一环？控制变量是什么？
3. **先预测**：根据原理写下预期现象或风险，再进入实验结果。
4. **读现象**：看结果表、日志、资源与随机性说明；区分单次波动和可归因变化。
5. **解释与复述**：用自己的话说明“为什么会出现这个现象”，补进笔记的“我的理解”。
6. **整理边界**：有讲解价值的写入 `INITIAL_REVIEW.md`/实验记录；无价值的中间实验移出教学材料。
7. **同步进度**：只更新 `PROGRESS.md` 的阅读范围、等待项和下一步。

## 6. 实验记录规则

- 一次实验只改变一个变量；其他配置写入“保持不变”一栏。
- 运行前写“预测”；运行后对比“预期 vs 实际”。
- 实验编号格式：`EXP-001`、`EXP-002`……只保留有讲解价值的结论，统一写入 `experiments/INITIAL_REVIEW.md` 和 `experiments/EXPERIMENT_LOG.md`；无价值过程文档及时清理。
- 必须记录：命令、数据集、关键参数、环境、耗时、GPU 利用率、score、mAA、clusterness、注册图片数、map 数量、原始日志路径、结论。
- 不把历史结果当作自己已经理解的结论；历史数据只作为背景参考。

## 7. 当前进度

- 阶段 0、阶段 1 第一遍概念已读完；检查题参考要点已补在 `notes/01_competition_and_metric.md`。
- 初期实验、诊断实验和算法探索结论已精简合并进原理优先的 `experiments/INITIAL_REVIEW.md`；`EXP-005` 等无明确结论的过程文档已清理。
- 当前只读 `INITIAL_REVIEW.md` 的第 0–1 节（原理 + 原理—实验映射），之后逐段读第 2–7 节。
- 实验轨道暂停，无运行中任务；独立实验子会话说明见 `experiments/EXPERIMENT_SESSION.md`。
- 历史项目背景与提交记录见 [../reports/imc2025.md](../reports/imc2025.md)，高分方案调研见 [../reports/imc2025_high_score_notes.md](../reports/imc2025_high_score_notes.md)。

## 8. 相关文件

- 项目总览：[../README.md](../README.md)
- 本地主线代码：[../run_local.py](../run_local.py)
- tiling 实验代码：[../run_tiling.py](../run_tiling.py)
- 本地评测实现：[../third_party/metric.py](../third_party/metric.py)
- 环境包装脚本：[../tools/run_env.ps1](../tools/run_env.ps1)
