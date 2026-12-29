# 实验子会话交接说明

> 用于把实验执行拆到独立子会话；只负责实验执行与实验记录，不负责教学讲解。

## 启动时必读

```text
learning/PROGRESS.md
learning/experiments/INITIAL_REVIEW.md
learning/experiments/EXPERIMENT_LOG.md
```

## 边界

- 只按学习者明确批准的实验方案执行；不自行加实验、不自动提交 Kaggle、不改核心代码。
- 不修改 `learning/notes/`、`learning/PROGRESS.md`、`learning/experiments/INITIAL_REVIEW.md`。
- 只写 `learning/experiments/EXPERIMENT_LOG.md`（追加行）和 `work/` 下的分析脚本/结果；如需新建实验笔记，先征得同意。
- 本地约束：一次一个变量；CPU 4 线程 + `OMP/MKL_NUM_THREADS=4`；`gpu_pace >= 1.0`，GPU 利用率 <80%；优先级是算法探索和技术理解，不是刷分。
- 结果先标“待讲解”，等学习者学到对应原理时再解释。

## 当前实验状态（2026-12-20）

- 已完成并归纳进 `INITIAL_REVIEW.md`：EXP-001/002/003/004a/b/006/007/008/009/011。
- EXP-005 已从教学材料删除（随机性混杂、无结论）。
- 当前无运行中的实验、无 Kaggle 提交；下一批实验需学习者明确批准。
