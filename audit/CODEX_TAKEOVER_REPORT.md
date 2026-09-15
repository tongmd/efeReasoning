# Codex 接管与论文更新记录

日期：2026-09-15。接续会话 `8b44e34d-3226-4f8f-9f82-0d25724b7048`。

## 版本与范围

重新独立克隆 GitHub `overleaf-paper`（起点 `97a50a2`）和 Overleaf（起点 `64e60f5`），并独立检出 GitHub 代码 `origin/main`（`9b87709`）。Overleaf 已包含更新的人工改写与官方 ICLR 2027 模板，因此作为本轮编辑底稿；没有用较旧的 GitHub 正文覆盖它。原工作目录 `~/aif-repo` 和 `~/tongLab/efeReasoning` 未修改。原会话 9 月 13 日确实完成过 β 网格复算与双端 push，早期 handoff 对此遗漏。

此次没有训练新模型或重新运行控制实验。工作是读取原始证据、重新聚合、修正文稿和图，并重新编译；不把编译成功当作科学结论全部通过。

## 已复算与修正

1. **β 网格**：3200 个 base run，4 环境 × 8 权重 × 100 seeds；每个恰有 50 个布尔 episode outcome，全部与 success_rate 一致，共 160000 次 episode evaluation。重复运行不混入均值。逐文件 SHA256、逐 seed 成功数和 outcome 串随审计输出保存。
2. **统计口径**：均值差采用同 seed 配对 Student-t 区间（99 d.f.），另列 percentile bootstrap 敏感性与原历史双门槛。探索性 Holm 校正覆盖全部 28 个对比。单次 rerun SD 不再当作均值差的统计分辨下限。旧预注册的“CI 包含零”与实际 magnitude-gate 判定不一致，已明确区分。
3. **β 数字**：PushT 0/+10/+50 均值分别为 86.24/31.58/8.18；ratio of means 为 10.5428，统一 100000 次配对 bootstrap 后区间 [9.6584,11.5946]。Reacher -20/-50 为 +2.38/+3.34 pp；PushT -3 也有 +1.42 pp。三者经 Holm 校正仍为正，所以撤回“只有随机数据 Reacher 获益”的排他性说法。Reacher -3 为 -0.52 pp，也不支持“整个负权重区间为正”。
4. **控制器与 coverage 表**：从原始 success-array 日志重算，重建五个表，统一明确 sample SD（ddof=1）。Released coverage anchor 只有 3 seeds，其余主 coverage 列为 5；不同 controller 行的 seed 集不完全一致，不能把组均值差冒充全 seed 配对效应。
5. **TD-MPC2**：使用完整的 seeds 2–5、每 seed 30 episodes、19 tasks；排除 calibration 混入。平均 retained return 98.9439%，最差 96.1027%，mean depth 3.7878。原日志只有每 run 的 return 聚合，不能声称重新计算了逐 episode return。固定参考从同一 seed 网格选择，明确其选择偏差。
6. **DINO-WM**：35 份原始 run JSON 重建 5-seed、cap-30 曲线和每实例 halt depth。Wall 共同深度均值峰 .576（iteration 11）到 .356（30），下降 38.2%；这个峰是事后选出的描述性参考。halt ε=.01 为 .364、mean depth 29.04。旧稿所谓 epistemic-aware 变体实际是固定深度 K=5 ensemble，成功率 .508；不再归功于停止策略。PushT fixed 与 halt 均值均 .852，halt depth 26.436。旧 cap-50/三 seed 图及数字由可核验的 cap-30 证据替换。
7. **Factorial**：从 Drive 取得 20 个原始 log；逐 seed interaction 为 {-6,-4,+4,0,+8} pp，均值 +0.4，配对 bootstrap 区间 [-4.0,+4.8]。不能据此证明两个机制独立或可加。
8. **Per-solve regret**：按 primary-controller manifest 选择，1067 个调用仅 663 个具完整 trajectory；不做 success-condition 筛选。原混合 battery 汇总被替换；归一化明确 c3-minus-min 分母，8 个零分母单列并排除于归一化均值。
9. **方法与文字**：明确定义 terminal-coordinate variance 的 K 分母、GoalMSE 求和、halt 分母 max(|E|,1e-8)、K=4 β=0 baseline 与 deterministic K=1 anchor 的区别。修改 coverage 因果过度表述、single-seed 稳健性和 sham“纯内容”分解。默认 main 是清洁稿，review.tex 可查看待解决审稿问题。

## 尚未解决的证据与方法限制

- 行为评估从数据集可用起点采样，没有代码层面的 training-disjoint split。文中已改称 dataset-sampled evaluation，不能据此主张泛化。
- frozen evaluator 未显式固定 PyTorch dropout RNG；匹配 seed 保证可见的起点/目标一致，不保证完全配对的随机 imagination。稀疏的 seed-1 rerun 组不足以估计通用 noise floor。
- 执行时的代码、checkpoint、dataset 内容哈希并不完整；本轮归档的是目前取得的证据，不能倒推历史不可变版本。
- coverage online 56.0 与 factorial online 55.2 来自两组实际不同的日志。已核实可见 goal filter 和 update counts 一致，不能编造协议差异解释；保留为独立运行集合。
- 早期 checkpoint ladder、部分 exploratory sensitivity/guard 和先前训练样本仍没有本轮完整的独立逐项原始证据审计。它们的旧表/图不与本轮已复算的主结果混淆；不能宣称全文每个历史数字均获证实。
- sham 仍保留正确 anchor targets，shuffle 不保证等梯度范数；family threshold 的选择/保留集历史也未完全建立。

## 可复现文件

- `scripts/audit_beta_grid.py` → `audit/beta_runs.csv`, `beta_stats.json`, `beta_table.tex`, raw SHA256，及两张 β 图。
- `scripts/nonbeta_tables.py` → 五表、精确输入清单、配对对比与 TD 汇总。
- `scripts/nonbeta_factorial.py` → factorial 输入、逐 seed 对比、两个 online run 集合对照。
- `scripts/audit_dinowm.py` → DINO run/curve 汇总及重画图。
- `scripts/audit_cost_regret.py` → 精确 trace whitelist、缺失/零分母计数和 cost-regret 表。
- `audit/nonbeta_RAW_RECONCILIATION.md`、`audit/PROSE_REVIEW.md` 记录分工复核。

所有复算脚本只读原始数据，不回写远端 run、模型或训练配置。完整证据快照另行归档；最终编译、版面和发布结果见 `audit/FINAL_VERIFICATION.json`。
