# 02 环境与数据

> 状态：待学习
> 前置：`01_competition_and_metric.md`
> 对应文件：`tools/run_env.ps1`、`run_local.py`、`data/`

## 本阶段要回答的问题

1. 为什么必须用 `tools/run_env.ps1` 启动 Python？
2. 如何确认 PyTorch 真的在使用 GPU？
3. 如何查看 GPU 利用率？`--gpu-pace` 如何控制利用率？
4. 本地 train 目录和 Kaggle 输入目录分别长什么样？
5. 为什么示例 `test` 不能代表隐藏测试集？
6. `submission.csv` 的文件名、列顺序和每列格式是什么？

## 核心知识点

### 环境

- 虚拟环境路径：待补充
- `Library\bin` 为什么重要：待补充
- 常见问题：CUDA 加载失败时会静默退回 CPU，导致实验变慢但不会报错

### 数据与路径

- 本地 train 数据：`data/raw/train/<dataset>/`
- 本地真值：`data/train_labels.csv`、`data/train_thresholds.csv`
- Kaggle 隐藏测试：运行时由平台挂载，提交后替换示例 test
- hidden test 与示例 test 的区别：待补充

### GPU 利用率

- 查看方式：`nvidia-smi`
- 目标：本地调参时 GPU 利用率不超过 80%
- `--gpu-pace=1.0` 的含义：工作后按相同时间休眠，使平均忙碌比例约 50%
- 本项目实测：待自己重新观察并记录

## 小观察任务（待做）

- [ ] 运行一条最小命令，确认 `device` 日志里是 `cuda` 而不是 `cpu`
- [ ] 跑一次很小的 ETs 实验，同时观察 `nvidia-smi`
- [ ] 记录耗时、最高/平均 GPU 利用率

## 我的理解（用自己的话复述）

待补充。

## 自测题

1. 如果直接用 venv 的 `python.exe` 运行，可能发生什么？如何确认？
2. 为什么 Kaggle 上要动态遍历 `sample_submission.csv` 中的所有 dataset，而不能只处理示例 test 中看到的 dataset？

## 待解决问题

- ...
