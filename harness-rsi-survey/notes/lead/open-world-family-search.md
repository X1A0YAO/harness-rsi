# Lead 补查：open-world harness RSI 子家族（2026-11-12）

> 由 Harness² 的 related work 引用线索触发（"Harness Scaling (Wang et al., 2026a)" 等）。检索式：ti:"Harness Scaling"（4 命中，3 相关）。

## 命中 1：Harness Scaling for Generalizable Agentic RL（arXiv:2610.29458, v1 2026-10-21 / v2 10-25）
- Bai, Song, Hao, Tao, Yang, Dai, Zhao, Wen（RUC 系）。
- **注意：这篇与 Harness² 引用的 "Wang et al., 2026a" 作者不符**（此篇 Bai et al.）——Harness² bib15 的 Harness Scaling 是另一篇（Wang 姓作者），**未确认，仍需按作者线索补查**。但本篇 occupies "harness scaling" 名字且主题相邻，先记录。
- 机制：**agentic RL 的 harness 多样性扩展**——构建 factorized harness space、balanced factorial coverage 选紧凑训练子集、locality-aware 任务分配做跨 harness 训练。结论：harness 多样性是 agentic RL 的有效 scaling 维度；白盒结构化 harness 变体训练的策略可迁移到未见黑盒 harness。
- **与我们关系**：(a) 它训练的是 **policy 模型权重**（agentic RL），非 harness 改进——与 ToolRL 同族（改权重路线），但我们冻结 Executor 的设定下它是"让模型适应多 harness"的正交方向；(b) 其 factorized harness space + factorial coverage 与我们 S²IC 的 factorial 预筛共享设计词汇（但用途是训练数据多样性不是归因）。距离：仅方法论借鉴。

## 命中 2：Mid-Harness（arXiv:2609.39982, v1 2026-09-30）
- Kang, Hachiuma, ..., Lee（NVIDIA 系）。
- 机制：model-harness 边界的 test-time compute 分配——**动作级**采样+验证（采样 8 个候选动作、verifier 挑选后执行，generator/harness 不变）。TerminalBench-Lite：TMAX-9B + GPT-5.6 Sol verifier 50.0%→68.03%。强 verifier 蒸馏进同模型再提升。
- 与我们关系：**test-time action-level best-of-N**——与 CCB-HO（bandit 选择）同族不同粒度（动作级 vs patch 级）；其"弱 verifier 下采样无益"的发现与 He 2026 的反馈定向性发现互证（信号质量>数量）。距离：部分重叠（H2-a 的动作级亲戚）。

## 命中 3：StateM（arXiv:2608.15089, v1 2026-08-15）
- Qin, Lu, Wang, Wang（UT Austin 系）。Terminal-Bench 2.1：GPT-5.6 Sol xhigh 95.3% raw（$15 API 达成 vs GPT 参考 $574.68）。
- 机制：agent-native runtime（durable states/phase-local context/checked transitions/recoverable runbooks/versioned practices）+ **<$38 的适配把 DeepSeek-V4 Flash 82.7→88.1%**；runbook 跨模型迁移。
- 与我们关系：**工程化 harness scaling 的极致案例**（手动+半自动 runbook 积累，"Semi-Self-Evolving Agent" 自标注）——证明 harness 层改进的经济价值（$15 vs $574），但不自动化（无 RSI 循环）、无归因。距离：动机证据（性价比）+ 反例（人工 runbook 已能到 95%，自动化的 bar 很高）。

## 修正与未确认
- Harness² bib15 "Harness Scaling (Wang et al., 2026a)" ≠ 2610.29458（Bai et al.）——按作者名"Wang"+主题的准确编号**未确认**（候选太多，无唯一命中；不再盲搜，标注）。Harness² 对它的描述是"revises the harness for each evaluation instance by spending additional inference budget on revision without carrying state across instances"——即 test-time 每 instance 修订、无跨 instance 状态；该描述家族与 Mid-Harness/TTHE 同族。
- 结论：open-world 子家族的增量对四要素空白判定无影响（三篇都不做组件级统计归因、不做 credit→训练）；已并入 RELATED_WORK_MATRIX 第三梯队。
