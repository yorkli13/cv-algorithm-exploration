# 00 项目全局认知与图片数据

> 状态：学习中（已按“概念 + 图片数据”重写；不包含项目介绍/面试话术，不需要阅读详细代码）
> 前置：无
> 配图：`../assets/ets_samples.png`、`../assets/stairs_samples.png`
> 阅读建议：分小节看，每次只看 `PROGRESS.md` 指定的一小节。

## 本阶段要回答的问题

1. 这个项目输入的是什么图片集合？输出什么？
2. 数据集里的图片是什么样子的？文件夹、标签、场景、outliers 如何组织？
3. 为什么同一批图片不能直接拿来逐像素比较，而需要特征提取和匹配？
4. 从输入图片到 `submission.csv` 要经过哪些阶段？每个阶段为什么需要？
5. 本地训练数据和 Kaggle 隐藏测试数据有什么区别？

---

## 1. 图片与数据详解

### 1.1 一张图片在项目里是什么

- 数据格式：训练图片是 PNG 文件，RGB 三通道彩色图，尺寸为 `高 × 宽`（例如 360×640、1280×1024）。
- 目录结构：图片按 dataset 放在文件夹里，例如：
  ```text
  data/raw/train/ETs/*.png
  data/raw/train/stairs/*.png
  ```
- **同一个 dataset 文件夹不一定是同一个场景**：一个文件夹里可能混着多个真实场景，也可能混有 outliers（离群图片）。
- 标签文件 `data/train_labels.csv` 每行对应一张训练图片，包含：
  - `dataset`：属于哪个数据集；
  - `scene`：真实场景名；
  - `image`：图片文件名；
  - `rotation_matrix`、`translation_vector`：相机位姿 R、t。
- 在模型输入阶段，图片通常会被转换成 RGB 浮点张量（数值大致在 0–1），并可先缩放到固定长边（当前主要使用 1024）再送入特征提取网络。图片不会直接整图逐像素比较，而是变成关键点 + 描述子后再匹配。

### 1.2 训练集的整体分布

本地 `train_labels.csv` 中一共有 13 个 dataset、1945 条训练标签。各 dataset 的图片数量和场景分布如下：

| dataset | 图片数 | 场景分布 |
|---|---:|---|
| ETs | 22 | another_ET:10, ET:9, outliers:3 |
| stairs | 51 | stairs_split_1:28, stairs_split_2:23 |
| amy_gardens | 200 | peach:200 |
| fbk_vineyard | 163 | split_3:85, split_1:43, split_2:35 |
| imc2023_haiper | 54 | fountain:23, chairs:16, bike:15 |
| imc2023_theather_imc2024_church | 76 | church:50, kyiv-puppet-theater:26 |
| imc2024_dioscuri_baalshamin | 138 | dioscuri:65, baalshamin:49, outliers:24 |
| imc2024_lizard_pond | 214 | lizard:90, pond:90, outliers:34 |
| imc2023_heritage | 209 | dioscuri:75, outliers:61, wall:43, cyprus:30 |
| pt_stpeters_stpauls | 200 | st_pauls_cathedral:100, st_peters_square:100 |
| pt_piazzasanmarco_grandplace | 168 | grand_place_brussels:100, piazza_san_marco:68 |
| pt_brandenburg_british_buckingham | 225 | british_museum:75, buckingham_palace:75, brandenburg_gate:75 |
| pt_sacrecoeur_trevi_tajmahal | 225 | trevi_fountain:75, sacre_coeur:75, taj_mahal:75 |

> 注意：完整训练集里一个 dataset 多场景是常态；标注为 `outliers` 的图片也是真实图片，只是不属于需要重建的正常场景。评测时 GT 的 outliers 行会被删除，不参与正常场景评分。
>
> 本地实际下载的图片：ETs 完整 22 张、stairs 完整 51 张、amy_gardens 仅 21/200 张；其余 dataset 本地目前没有图片文件。

### 1.3 ETs 图片示例

![ETs 样例图](../assets/ets_samples.png)

从 ETs 可以看到：

- `ET` 和 `another_ET` 是两个不同场景，但文件夹中混在一起；
- 有 3 张 `outliers`，它们不属于这两个正常场景；
- 图片尺寸并不统一：例如 360×640、480×640，也有 outliers 的不同尺寸；
- 同一场景内部有视角/构图变化，但建筑结构仍可匹配；跨场景则需要靠几何和聚类分开。

### 1.4 stairs 图片示例

![stairs 样例图](../assets/stairs_samples.png)

stairs 的特点是：

- 51 张图片尺寸统一为 1280×1024；
- 两个场景 `stairs_split_1`、`stairs_split_2` 都是高度相似的楼梯结构，视觉重复性非常强；
- 全局外观相似，但来自不同真实场景，因此容易跨场景误匹配；
- 这也是为什么简单固定阈值图聚类在该数据集上不可靠。

### 1.5 为什么图片匹配难

- **不知道分组**：一个 dataset 内混合多个场景，甚至含 outliers；
- **外观变化**：视角、距离、光照、遮挡、尺度不同；
- **重复结构**：不同地点看起来非常相似（stairs、vineyard 等）；
- **分辨率/方向不统一**：不同图片尺寸不同，有的拍摄方向也可能不同；
- **错误匹配不可避免**：外观相似不等于三维位置对应，必须做几何验证。

---

## 2. 数据流总览

```text
输入：图片 + 图片清单
        │
        ▼
① 候选配对：决定哪些图片两两尝试匹配
        │
        ▼
② 局部特征提取：ALIKED 提取关键点和描述子
        │
        ▼
③ 特征匹配：LightGlue 找两张图之间可能的对应点
        │
        ▼
④ 几何验证：RANSAC / 两视图几何筛掉错误匹配
        │
        ▼
⑤ 三维重建：COLMAP / pycolmap 恢复三维结构和每张图的 R、t
        │
        ▼
⑥ 聚类与位姿写回：决定 scene / outliers 和最终位姿
        │
        ▼
输出：submission.csv
```

## 3. 每一步在做什么，为什么需要

| 阶段 | 做什么 | 为什么需要 |
|---|---|---|
| 读取数据 | 读取图片清单和图片文件 | 确定要为哪些图片生成结果 |
| 候选配对 | 选出可能需要匹配的图片对 | 避免无意义地全量两两匹配，同时尽量不漏掉同场景图片 |
| 特征提取 | 用 ALIKED 找出关键点并生成描述子 | 把图像转成可以比较的局部特征 |
| 特征匹配 | 用 LightGlue 找两张图中可能对应的点 | 建立不同视角之间的对应关系 |
| 几何验证 | 用 RANSAC / 两视图几何剔除错误匹配 | 原始匹配会混入错误对应，不能直接拿来重建 |
| 三维重建 | 用 COLMAP / pycolmap 做增量式 SfM | 从二维图片恢复三维结构和相机位姿 R、t |
| 聚类与写回 | 划分场景、处理重叠重建、生成提交 | 评测同时看位姿精度和场景纯度，需要输出完整 `submission.csv` |

## 4. 本地训练数据与 Kaggle 隐藏测试

| 方面 | 本地训练 | Kaggle 隐藏测试 |
|---|---|---|
| 数据 | 本地训练图片 + `train_labels.csv` 真值 | 平台评分时挂载的约 1300 张隐藏图片 + `sample_submission.csv` |
| 已知信息 | 已知 scene、R、t | 不知道 scene、R、t，只能看到图片和提交模板 |
| 候选配对 | 小数据集可以直接全配对 | 大数据集通常先用 DINOv2 全局特征做 shortlist |
| 评测 | 本地用比赛 metric 计算分数 | 平台异步评分返回 LB 分数 |
| 注意点 | 本地只有部分 dataset | 隐藏测试与示例 test 不同，不能只针对示例 test 里的 dataset 写死 |

## 5. 关键概念速记

- **特征点 / keypoint**：图片中容易被稳定检测的位置。
- **描述子 / descriptor**：描述关键点局部外观的向量，用来匹配。
- **匹配 / match**：两张图之间认为对应的关键点对；其中可能有错误。
- **RANSAC / 几何验证**：从含噪声匹配中筛出几何一致的匹配。
- **SfM / 三维重建**：从多视角匹配恢复三维结构和相机位姿。
- **相机位姿 R、t**：每张图片的旋转矩阵和平移向量。
- **scene / outliers**：预测的图片所属簇；`outliers` 表示不归入任何正常簇。
- **mAA / clusterness**：评测分别关注相机位姿精度/覆盖率与预测簇纯度。

## 本轮检查题参考要点（图片数据 + 数据流）

**1. 项目输入和输出是什么？**

- 输入：一个或多个 dataset 的图片集合（图片没有场景标签，可能混合多个真实场景和 outliers，还有对应的图片文件名清单；训练集另有真值，隐藏测试没有）。
- 输出：`submission.csv`，每张图片一行，说明它属于哪个预测簇或 `outliers`，并给出相机位姿的旋转矩阵 R 和平移向量 t。

**2. ETs / stairs 中哪个特点对匹配最麻烦？**

没有唯一标准答案，关键是指出具体原因。常见答案：

- **stairs 的强重复结构最麻烦**：两个真实场景整体外观和局部纹理非常相似，容易把不同场景的图片匹配在一起；固定阈值很难把两类楼梯分开。
- **ETs 的混合与变化也麻烦**：同一个文件夹里已有多个场景和 3 张 outliers，图片分辨率不完全一致，存在视角、构图等变化；错误图片对可能把不同场景混在一起。
- 两者共同难点：图片没有顺序和标签、视角/尺度/光照变化、重复纹理会导致误匹配，所以需要几何验证和聚类，而不能只看外观相似度。

## 我的理解（用自己的话复述）

（等学习者补充：用几句话说明图片数据长什么样、为什么不能直接逐像素比较、整个流程有哪些阶段。）

## 自测题

1. 同一个 dataset 文件夹里为什么可能会有多个场景和 outliers？这对算法意味着什么？
2. ETs 和 stairs 的图片特点有什么不同？为什么 stairs 更难？
3. 为什么不直接比较两张图片的像素，而要用特征点/描述子？
4. 跳过几何验证和三维重建，直接用特征匹配结果当相机位姿，会缺少什么？
5. 为什么 Kaggle 上做 DINOv2 shortlist，而本地小数据集可以直接全配对？

## 待解决问题

- 待学习者阅读后补充。
