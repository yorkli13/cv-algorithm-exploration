# 学习进度与协作约定

> 用途：记录当前读到哪、等待什么、下一步做什么。会话重启后先看本文件。

## 当前状态

| 项目 | 内容 |
|---|---|
| 当前阶段 | 自实现 Global SfM 算法探索阶段已收尾（2026-12-29）；阅读进度仍为 `INITIAL_REVIEW.md` 第 0–1 节 |
| 笔记状态 | `00`、`01` 已读；`INITIAL_REVIEW.md` 已按“算法原理 → 实验 → 现象 → 解释”整理 |
| 最近更新 | 2026-12-29 |
| 当前等待 | 算法阶段完结，不再默认等待/推进新实验；如需继续学习，再读 `INITIAL_REVIEW.md` `## 0. 先修` 与 `## 1. 原理—实验映射表` |
| 下一步 | 学习/整理为可选项；算法探索不再启动新实验（未来自实现 SBW 的 Kaggle 推理封装、自写 Schur LM BA 或增量式 SfM 属于可选扩展项目） |
| 实验状态 | 已收尾；无运行中的实验或 Kaggle 提交。最终主方案 EXP-048/049 SBW-2000（确定性 57.5342/40.3846/100、relRMS 0.8610%；5-seed 均值 55.0482/38.0769/relRMS 0.7938%）；机制收尾 EXP-059；Kaggle 最佳 `yorkli13/imc25-gpu-radial`（simple-radial）30.44300；不再默认新增实验 |

## 本轮阅读范围（只读这一小块）

- 文件：`learning/experiments/INITIAL_REVIEW.md`
- 本轮只看：
  1. `## 0. 先修：从图片到评测的算法原理`
  2. `## 1. 原理—实验映射表`
- 本轮不看：`## 2` 及之后的实验分数表。
- 预计阅读时间：5–7 分钟。
- 读完只需回复：
  1. 图聚类中的节点、边、阈值、连通分量分别是什么？
  2. EXP-001 和 EXP-004a 对应算法流程的哪个环节？唯一改变的因素是什么？

## 工作流程与边界

1. **文档为主、聊天带读**：完整内容写在 `learning/` 的 Markdown；聊天只说明本轮读哪一小节、检查问题和下一步。
2. **原理优先**：讲任何实验前先说明算法原理、变量含义、预期现象，再看实验设计和结果；不能直接从分数表开讲。
3. **单次阅读量控制**：每次只读指定的一小节（约 3–7 分钟），回答 1–2 个问题。
4. **代码不是阅读要求**：只理解每一步输入、输出和为什么需要；第一遍不看代码细节。
5. **实验推进**：优先算法探索、工程能力和技术理解，不以刷分为目标；助手提出方案，学习者批准后由独立实验子会话执行（见 `experiments/EXPERIMENT_SESSION.md`）。
6. **资源与安全**：本地短实验一次一个；CPU 4 线程 + OMP/MKL=4；GPU pace≥1.0、利用率 <80%；不自动提交 Kaggle、不擅自改核心实现。
7. **文档精简**：只保留主线文档和有价值的实验结论；负结果/无收益中间实验及时清理。

## 当前文档与实验资料

- 学习主文档：`learning/README.md`、`PROGRESS.md`、`glossary.md`、`questions.md`、`notes/00–09`、`templates/`、`assets/`；
- 实验文档：`learning/experiments/INITIAL_REVIEW.md`、`EXPERIMENT_LOG.md`、`EXPERIMENT_SESSION.md`；
- 工程报告：`EXP-012_report.md`、`EXP-015_report.md`；旧相机/聚类/后处理分支 EXP-023–032 仅保留 `.md` 报告；
- 当前主线：EXP-033–059 的 `.md` 报告全部保留；核心代码/结果保留 EXP-033–041、EXP-043–049（脚本/结果）、EXP-051（诊断）、EXP-056–059（核心脚本/结果/关键 CSV/报告）；中间/负结果变体 EXP-042、050、052–055 仅保留报告；主方案 SBW-2000（EXP-048/049），机制收尾 EXP-059；
- Kaggle 最佳：`yorkli13/imc25-gpu-radial` v1（simple-pinhole→simple-radial），public LB 30.44300（ref 60601433）；记录见 `work/kaggle_radial_submission_result.json`、`reports/imc2025.md`；
- 2026-12-23 清理：旧分支原始脚本/结果/日志/CSV、临时目录和 `__pycache__` 已删除（293 文件，约 14.2 MB）；
- 2026-12-29 收尾清理：删除/裁剪中间与负结果变体原始产物（140 文件，约 17.8 MB）；最终 `work/experiments/` 保留 196 个文件、约 25.2 MB。

## 常用指令约定

| 你说 | 我做什么 |
|---|---|
| 继续 | 按当前阶段讲下一小段，或进入下一小节 |
| 我读完了 | 更新进度，听你的复述/问题，再进入下一阶段 |
| 暂停学习 | 更新本文件保存恢复点，停止推进 |
| 批准某个实验 | 启动独立实验子会话执行，结果写实验记录并标“待讲解” |

## 待办队列

- [x] 读完 `00_project_overview.md`、`01_competition_and_metric.md` 第一遍
- [x] 完成初期实验、诊断和算法探索并整理 `INITIAL_REVIEW.md`
- [x] 完成性能画像与缓存接入（EXP-012/015），保留正结果报告
- [x] 清理无用中间实验文档/脚本/日志/旧 kernel/临时工具
- [x] 完成 EXP-023（SfM 相机模型与 BA 参数探索），simple-radial 为强正结果，结果待讲解（`work/experiments/EXP-023_report.md`）
- [x] 完成 EXP-025（simple-radial 泛化验证）：ETs 复现强正，stairs 无收益偏负；结果待讲解（`work/experiments/EXP-025_report.md`）
- [x] 完成 EXP-024（几何验证模型替换 F/E/H/歧义度）：stairs 未达正判据，结果待讲解（`work/experiments/EXP-024_report.md`）
- [x] 完成 EXP-026（本地模型可行性探测 + `run_local.py --camera-model` 可选接入与端到端验证）；结果待讲解（`work/experiments/EXP-026_report.md`）
- [x] 完成 EXP-027（相机模型与内参约束策略端到端验证）：ETs radial 强正，stairs shared intrinsics 降内参异常；结果待讲解（`work/experiments/EXP-027_report.md`）
- [x] 完成 EXP-028（`--single-camera` 接入 run_local + 端到端验证 + match_exhaustive 线程调查）；结果待讲解（`work/experiments/EXP-028_report.md`）
- [x] 完成 EXP-029 阶段 A（模型资产/依赖探测）；阶段 B 因权重下载超时/限速阻塞，未执行对比，结果待讲解（`work/experiments/EXP-029_report.md`）
- [x] 完成 EXP-030（多重建模型对齐/合并/位姿共识）：ETs 对齐可行但无分数增益，stairs 对齐失败/退化；结果待讲解（`work/experiments/EXP-030_report.md`）
- [x] 完成 EXP-031（3D 共视与 2D 轨迹聚类算法）：主表示负结果，2D 轨迹信号经 EXP-032 复核为方向 bug；结果待讲解（`work/experiments/EXP-031_report.md`）
- [x] 完成 EXP-032（改进轨迹构建/聚类）：发现并修正方向 bug，所有主/次变体未达正判据；结果待讲解（`work/experiments/EXP-032_report.md`）
- [x] 完成 EXP-033（自实现 Global SfM：相对位姿 + Rotation Averaging）：ETs 阶段 A/B 强正，stairs 负，阶段 C 仅粗平移布局；结果待讲解（`work/experiments/EXP-033_report.md`）
- [x] 完成 EXP-034（Global SfM 阶段 C：Translation Averaging 非线性精修）：ETs 中心误差与 metric 改善但远低于 COLMAP，未完全实用；结果待讲解（`work/experiments/EXP-034_report.md`）
- [x] 完成 EXP-035（Global SfM 轨迹三角化+轻量 BA）：jointR BA 将 ETs metric 提升至 34.92%/mAA21.15%，接近 COLMAP pinhole；结果待讲解（`work/experiments/EXP-035_report.md`）
- [x] 完成 EXP-036（自实现 BA 加入 SIMPLE_RADIAL 径向畸变）：公式/雅可比验证通过，主方案 metric 40.00%/25.00%，未达预注册收敛/中心判据；探索性 f+k 49.28%/32.69%；结果待讲解（`work/experiments/EXP-036_report.md`）
- [x] 完成 EXP-037（分阶段 radial BA + f+k 尺度/中心化）：收敛并达 metric 51.43%/34.62%/100%，超过 COLMAP pinhole；结果待讲解（`work/experiments/EXP-037_report.md`）
- [x] 完成 EXP-038（EXP-037 主方案重复性/初始化/数据量敏感性）：精度 4/4 seeds 超 pinhole，但严格收敛 7/8 分量，预注册严格判据未全过；结果待讲解（`work/experiments/EXP-038_report.md`）
- [x] 完成 EXP-039（轨迹质量筛选 + outlier 剔除 BA）：A 系列失败，B1 单次 metric 55.56/38.46 但复现性/收敛未全过；结果待讲解（`work/experiments/EXP-039_report.md`）
- [x] 完成 EXP-040（覆盖感知硬/软 outlier 处理 + 多 seed 复现）：V2 57.53/40.38 确定性最佳，但多 seed 预注册 negative；结果待讲解（`work/experiments/EXP-040_report.md`）
- [x] 完成 EXP-041（V2 软重加权收敛诊断/预算4800/多 seed）：3/3 seeds 全阶段严格收敛，均值 54.84/37.82、relRMS 0.789%；预注册 partial；结果待讲解（`work/experiments/EXP-041_report.md`）
- [x] 完成 EXP-042（覆盖约束分层/质量感知轨迹采样）：覆盖/收敛全过，但 S1 均值 53.28/36.54、S2 51.43/34.62 均低于 C1，覆盖约束本身不足以稳定 metric；预注册 partial；结果待讲解（`work/experiments/EXP-042_report.md`）
- [x] 完成 EXP-043（多 seed BA 解差异 + 无 GT 共识/聚合）：M2 中心共识改善中心误差（relRMS 0.7844%）但 metric 55.56/38.46 低于确定性；无 GT 方法未达强正，仅 M1/M3 选中 seed101 为探索性 partial；结果待讲解（`work/experiments/EXP-043_report.md`）
- [x] 完成 EXP-044（不稳定相机诊断 + 多轮 IRLS）：确定性 relRMS 0.8647% 略优但 metric 持平，3-seed 均值 52.03/35.26 下降；预注册 positive_partial；结果待讲解（`work/experiments/EXP-044_report.md`）
- [x] 完成 EXP-045（低支持相机定向增量轨迹 + 高尾局部权重）：目标相机跨 seed spread −51%、3-seed 均值 56.11/39.10，但确定性 metric 降至 51.43/34.62、均值提升仅由 seed101 驱动、relRMS 未达；判 partial positive；结果待讲解（`work/experiments/EXP-045_report.md`）
- [x] 完成 EXP-046（高尾局部上尾软重加权 B 多 seed 复现）：det 复现 relRMS 0.8623%、et004 4/4 改善；3-seed 均值 54.76/37.82 基本持平且 seed202 少 1 hit，判 partial_positive；结果待讲解（`work/experiments/EXP-046_report.md`）
- [x] 完成 EXP-047（B 命中边界诊断 + B2 局部 IRLS 第二轮）：确认 ±1 hit 主要是 Horn 三元组/阈值漂移；B2 det relRMS 0.8582% 更优但 seed303 少 2 hits、3-seed 均值降至 53.39/36.54，判 negative；结果待讲解（`work/experiments/EXP-047_report.md`）
- [x] 完成 EXP-048（支持均衡加权 SBW）：确定性 metric 持平、relRMS 0.8610%；3-seed 均值 56.80/39.74、relRMS 0.7701%、无 seed collapse，仅低支持组误差比 0.944 未达 ≤0.90，判 partial_positive；结果待讲解（`work/experiments/EXP-048_report.md`）
- [x] 完成 EXP-049（SBW 扩展 holdout seeds 404/505）：两 holdout 各 +1 hit 且 relRMS 均改善；5-seed 均值 55.05/38.08/relRMS0.7938% vs C1 53.02/36.15/0.8136%，5/5 relRMS 改善、无 collapse，预注册 strong_positive；SBW 成为推荐主候选；结果待讲解（`work/experiments/EXP-049_report.md`）
- [x] 完成 EXP-050（SBW+B 高尾局部权重组合）：确定性 relRMS 0.8529% 更优、et004 67.32mm；5-seed 均值 54.63/37.69/relRMS0.7917%，相对 SBW metric 略低但连续误差互有优劣、无 collapse；预注册 partial_positive；最佳仍为 SBW；结果待讲解（`work/experiments/EXP-050_report.md`）
- [x] 完成 EXP-051（SBW vs COLMAP simple-radial 系统差距诊断）：3 attempts 60.62/43.59，旋转真实更优但共同18图连续中心均值0.8569%不优于SBW det0.8267%/5-seed0.7685%；差距受Horn三元组/阈值边界与重建分支显著影响；诊断完成；结果待讲解（`work/experiments/EXP-051_report.md`）
- [x] 完成 EXP-052（SBW 扩展轨迹预算）：3000/分量 5-seed 均值 55.92/38.85/relRMS0.7848% 但 seed101 少3 hits 触发 collapse，Arm A negative；全量池确定性 metric53.52/36.54、relRMS0.7766%；最佳仍 SBW-2000；结果待讲解（`work/experiments/EXP-052_report.md`）
- [x] 完成 EXP-053（SBW-2000 + S3 后 4px 残差硬截尾）：确定性 metric 持平、relRMS 0.8544% 改善；5-seed 均值 55.07/38.08/relRMS0.7777%，但 seed101 少2 hits、seed404 丢1 pair，判 negative；最佳仍 SBW-2000；结果待讲解（`work/experiments/EXP-053_report.md`）
- [x] 完成 EXP-054（D2+ 4px截尾+pair覆盖保护）：修复seed404 `an004|an010` pair，6/6覆盖全过；确定性relRMS0.8544%、5-seed均值55.07/38.08/relRMS0.7778%、低支持ratio0.919；seed101仍少2hits/mAA持平，判partial_positive；最佳仍SBW-2000；结果待讲解（`work/experiments/EXP-054_report.md`）
- [x] 完成 EXP-055（SELECT4 仅低支持相机4px截尾）：删0.294%目标obs、6/6覆盖全过；5-seed均值55.13/38.08/relRMS0.7841%、低支持ratio0.942、非目标1.007（退化缓解）；det relRMS0.8695%略差、seed101仍−2hits，判partial_positive；最佳仍SBW-2000；结果待讲解（`work/experiments/EXP-055_report.md`）
- [x] 完成 EXP-056（5-seed共识初始化 + SBW BA）：共识初值 relRMS0.7685% 较好但 rotMed0.3782°；BA 后 metric55.56/38.46、relRMS0.8896%、rotMed0.3376°均逊于SBW det；判negative（含comp1继承gauge伪影）；最佳仍SBW-2000；结果待讲解（`work/experiments/EXP-056_report.md`）
- [x] 完成 EXP-057（共识初值直接进入SBW加权S4）：gate全过，metric57.53/40.38持平，relRMS0.8446%、absRMS34.975、低支持ratio0.944改善，但rotMed0.3483°略差于SBW det0.3282°，判partial_positive；最佳仍SBW-2000；结果待讲解（`work/experiments/EXP-057_report.md`）
- [x] 完成 EXP-058（径向K重估RA/TA初始化+SBW）：RA/rotMed显著改善（det0.156°/5seed0.250°）但metric/中心大幅下降（det34.92/21.15、5seed49.16/32.69、4seeds collapse），判negative；最佳仍SBW-2000；结果待讲解（`work/experiments/EXP-058_report.md`）
- [x] 完成 EXP-059（BA不确定性/Schur + 旋转-中心解耦）：Part A诊断完成（参数强耦合/低支持弱模）；B2得relRMS0.8440%/rotMed0.168°/低支持ratio0.775但metric降至51.43/34.62，Part B negative；最佳仍SBW-2000；结果待讲解（`work/experiments/EXP-059_report.md`）
- [x] 整理实验目录并清理旧分支中间产物（2026-12-23）
- [x] 自实现 Global SfM 算法探索阶段收尾（EXP-033–059；主方案 SBW-2000；Kaggle `imc25-gpu-radial` 30.44300；2026-12-29）
- [ ] 学习者读 `INITIAL_REVIEW.md` 第 0–1 节并回答两个概念问题（可选学习路径）
- [ ] 逐段读 `INITIAL_REVIEW.md` 第 2–7 节（可选学习路径）
- [ ] 进入 `notes/02_environment_and_data.md` 第一遍（可选学习路径）
- [ ] 下一批实验：算法阶段已完结，默认不再启动；未来若继续，属于可选工程化/扩展（自实现 SBW Kaggle 推理封装、自写 Schur LM BA、增量式 SfM）

## 最近恢复点

- `learning/` 文档已精简；`work/experiments/` 保留工程报告、旧分支报告和 EXP-033–059 主线实验完整产物（旧分支原始中间文件与临时目录已清理）。
- 当前无后台实验或 Kaggle 任务运行；算法探索阶段已收尾。
