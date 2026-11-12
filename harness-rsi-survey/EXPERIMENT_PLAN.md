# EXPERIMENT_PLAN.md — ACL 论文级别实验设计

> 承接 ALGORITHM_DESIGN.md：主贡献 = H1（C³A/S²IC 组件级因果归因）+ H1×H2 联动（CI-GRPO credit-informed advantage）。本计划同时回答任务书的四个"重点回答"问题（见 §7）。
> 预算原则：所有对比在**相同 executor 评估 run 数（或相同 token 预算）**下进行——这是排除"多搜几次/多花 token"质疑的唯一硬办法（RRSI Figure 4 显示 evolved baseline 比 H0 贵 58%~144% 的教训）。

---

## 1. 基础设施

### 1.1 Harness 载体与组件划分（固定；阶段 0 T3.2 修订版）
- **载体：mini-SWE-agent v2**（选它的理由：~100 行主循环、线性 history（trajectory==messages，失败分析零解析成本）、YAML config 即组件参数面、subprocess.run 独立执行利于快照复现、社区已用作 FT/RL 基线）。
- **组件集 n=5（修订版，砍掉平凡组件 env_execution 与 budget_control——理由与权衡论证见 BUDGET_AND_SURFACE.md T3.2；与 ModularRSI 五模块/CCI 五组件仍可对话）**：
  1. `system_prompt`（YAML system_template + instance_template）
  2. `action_interface`（actions_text vs actions_toolcall vs response 模式）
  3. `context_compression`（截断 vs 摘要 vs 分层保留——真权衡：token 预算 vs 信息保真）
  4. `error_recovery`（失败命令的重试/回滚/换策略——需加钩子 [估算 ~150 行]）
  5. `verification`（提交前自测/检查——需加钩子 [估算 ~120 行]；继承 budget 类权衡的非平凡版本）
- 每 proposal 强制 (component, hypothesis, diff) 三元组（RRSI 式，代码校验 diff 属于该组件的文件/config 键——`rrsi/components.py` 的 signals 思路；逐组件校验规则见 BUDGET_AND_SURFACE.md 表）。

### 1.2 模型配置（固定，除非消融声明）
| 角色 | 模型 | 理由 |
|---|---|---|
| Executor | **DeepSeek-V3（API，温度 0~0.2）** 为主；Qwen3.8-27B（与 Evo² 同款，本地 FP8）为复现臂 | API 强模型满足任务书"闭源强模型做 Executor"；Qwen 臂便于与 Evo² 直接对比 |
| Proposer（训练臂） | **Qwen3-Coder-8B（LoRA，开源）** | 任务书"开源小 proposer 低成本多轮 GRPO"；14B 作为尺度消融 |
| Proposer（黑盒臂） | 与 Executor 同款 API 或 GPT-5-mini | CCB-HO 用 |
| Analyst/Critic | 冻结 API 模型（与 proposer 黑盒臂同款） | 失败摘要/泄漏筛查（RRSI critic 思路） |

### 1.3 任务套件（三层，全部 benchmark-disjoint 于进化任务）
| 层 | 数据集 | 用途 |
|---|---|---|
| evolve/attrib. 集 | SWE-bench Lite 子集 150 题 + 自建脚本任务 150（**与评测集 disjoint**，ModularRSI 2000 任务思路的小型版） | 进化搜索 + 归因测量（D_cf 从中分层采样 20 题） |
| ID held-out | SWE-bench Lite 其余 ~100 题 | 同分布泛化 |
| OOD | (a) SWE-bench Verified 500（跨规模）；(b) terminal 域 Terminal-Bench 2.x 子集（跨域）；(c) ToolBench/BFCL 工具调用子集（跨行为） | OOD 泛化（RRSI 三分协议） |

## 2. Baselines（全部同预算）

| Baseline | 代表 | 预算对齐方式 |
|---|---|---|
| B0 H0 | mini 原始配置 | — |
| B1 prompt-only 优化 | OPRO/GEPA（He 2026 显示 GEPA≈多轮修订） | 同 run 数 |
| B2 冻结 proposer 搜索 | RRSI 复刻（正则化选择，ledger 簿记归因） | 同 run 数 |
| B3 结构化黑盒 | CCB-HO（我们的 H2-a，同时是 kill test） | 同 run 数 |
| B4 outcome-only 训练 | **Evo² 复刻 = CI-GRPO λ=0 臂** | 同 run 数 + 同 proposer 底座 |
| B5 结构化贪心 | SBCO 思想复刻（块坐标上升、无反事实） | 同 run 数 |

## 3. 主实验与假设检验

### E1：H1 主实验 — 归因质量（不依赖训练）
- **设置**：固定搜索过程（用 B2 产生的 bundle 流），对比三种归因机制：RRSI 簿记（bundle 共享测量）vs C³A（配对反事实+CI）vs S²IC（+Shapley）。
- **指标**：
  - **Directedness（组件版，复刻 He 2026）**：以"定向修复目标组件"的比例衡量——对每次归因判定，检查被指认组件的 leave-one-out 真值（gold，用全预算离线测得）是否一致。
  - **归因准确率**：与 gold Δ_i 的 Spearman ρ / top-1 命中率；CI 覆盖率（nominal 95% 是否真覆盖）。
  - **噪声鲁棒性**：在 k=1/2/4 trial 下的归因稳定性。
- **成功标准**：C³A 的 top-1 命中率显著高于 RRSI 簿记（配对 bootstrap，He 2026 协议），且 CI 覆盖率 ∈ [90%,99%]。

### E2：H1 端到端 — 归因驱动的搜索增益
- **设置**：B2（ledger 选择）vs B2+C³A 门控（噪声带外才接受）vs B5（贪心分块），同预算。
- **指标**：ID held-out / OOD 三套的 RelLift95(B)（Beyond Prompts 协议）+ 平均 lift + worst-condition lift；regression rate（接受后 held-out 反而掉的轮数占比）；token 成本。
- **成功标准**：同预算下 OOD 平均与 worst-case 均优于 B2/B5；regression rate 显著下降（归因门控的直接预测）。
- **【主图·升格】归因质量 vs 端到端增益相关性（阶段 0 T4.9：从风险监控升格为论文主图）**：横轴 = 该 (组件, 轮次) 的 directedness 提升（E1 实测），纵轴 = 对应 OOD lift，每点一个 (组件, 轮次) 样本；Spearman ρ + 置信带。**相关性弱也必须画**——弱相关本身是可发表的发现（提示"归因准 ≠ 端到端好"，直接对话 He 2026 的"target repair ⇏ held-out improvement"警示），不得因结果难看而撤图。

### E3：H2 kill test — 训练是否必要、归因是否有用
- **臂**（同 proposer 底座、同总评估预算）：
  1. BoN：冻结 8B proposer + best-of-N + 全量评估（上下文反馈进 prompt）
  2. B4：SFT → GRPO，λ=0（Evo² 复刻）
  3. **CI-GRPO λ=0.5/1.0**（credit-informed）
  4. 尺度对照：冻结 72B proposer 零训练（回应 HUINHB 的 flat 论）
- **指标**：evolve 曲线（每 1000 评估 run 的 held-out 分）、最终 ID/OOD、**evolver 泛化协议**（见 E4）。
- **成功标准**：3>2 显著（credit-informed 的核心主张）；若 1≈3 → 训练无必要，诚实报告并转向 H1 论文形态。

### E4：Evolver 学习能力评测（次贡献，回应 HUINHB）
- **协议**：训练后 proposer 在**未见过的初始 harness 家族**（如把 mini 换成不同 config 面或 SWE-agent 轻量变体）与**未见过任务域**上做 5 轮改进，对比冻结同款 proposer。
- **指标**：learning-to-improve 曲线（每轮 Δ vs 冻结臂）、样本效率（达到冻结臂最终分所需 run 数）、以及 HUINHB 两能力分解（updating vs benefit 分别度量）。
- 这是 Evo² 未做的评测（其 §4.3 只测 harness 迁移；§4.6 未确认有此协议——投稿前须复查新版）。

### E5：消融（阶段 0 T4.8 修订版）
1. 归因预算 |D_cf|/k_cf 扫描（10/20/40 题 × 1/2 trials）→ 归因质量-开销曲线。
2. λ ∈ {0, 0.25, 0.5, 1}（CI-GRPO）。
3. Shapley 段级分配 vs bundle 平分（token credit 广播方式）。
4. S²IC 的 factorial 预筛开关（交互项何时值得测；预筛判据已改为 TOST 等价性检验，见 THEORY_APPENDIX T1.4）。
5. **配对方式三档：CUPED（协变量=基线通过率/轨迹长度/失败类型）/ CRN（seed 配对）/ 无配对** → 方差缩减实证（合成基准已实测：CUPED 相对无配对降方差 17–18%，CRN 视 ρ 而定 7–48%，见 sim_results/variance_reduction.csv）。
6. proposer 尺寸 8B vs 14B（vs 冻结 72B 的效率对比）。
7. **归因频率**（新增）：每轮 / 每 3 轮 / 自适应（CI 宽度触发）——归因开销与信号新鲜度的权衡。
8. **ledger 摘要算子**（新增）：state 中历史 (Δ,CI) 的压缩方式——top-k 组件 × 最近 m 轮 × 失败簇质心 的组合消融（设计缺口补全，见 ALGORITHM_DESIGN 末节）。
9. **SFT 数据来源**（新增）：API 蒸馏 vs 混入 8B 自采样 rejection-sampling 成功轨迹（比例 100/50/0%）——off-support 分布偏移的缓解验证（Evo² 同模型双角色无此问题，我们解耦了必须处理）。

## 4. 统计与复现规范
- 所有主表：≥3 随机种子（搜索/训练/评估各维度），task-level paired bootstrap 95% CI（RRSI E.2 协议），报 exact p。
- 预注册：E1/E3 的成功标准在跑之前用 md 文档固化（He 2026 的 prereg 做法，ancillary 公开）。
- 泄漏控制：RRSI critic 式筛查（任务名/实体/答案注入检测）+ benchmark-disjoint 任务源。
- 复现：全部 diff 落 git（worktree 模式）；attribution_ledger/bandit_state/trajectory 全部 JSONL 存档；代码与每数字复算脚本随论文发布（He 2026 标准）。

## 5. 度量汇总表
| 维度 | 指标 |
|---|---|
| 任务性能 | ID held-out 均分、三个 OOD 均分、RelLift95(B) |
| 稳健性 | worst-condition lift、regression rate、跨 seed 方差 |
| 效率 | executor 评估 run 数、policy+proposer token、wall-clock、$/run |
| 归因 | directedness、top-1 命中、CI 覆盖率、归因开销比（归因预算/总预算） |
| Proposer 学习性 | learning-to-improve 曲线斜率、样本效率比、updating/benefit 分解分数 |
| 接受质量 | patch acceptance rate（通过噪声带比例）、负贡献剔除率 |

## 6. 预算估算（阶段 0 T3.1 修订版——原数字作废，以 BUDGET_AND_SURFACE.md 为准）
- **原估计（已废弃）**：E1/E2 15k–25k runs / $2k–5k；E3 每臂 ≤4e4——与 ALGORITHM_DESIGN 方案四自算（2e5–3e5 runs/臂）矛盾 1–2 个数量级，阶段 0 工作令确认其为空中楼阁。
- **修订后（全部 [估算]，推导与单价假设见 BUDGET_AND_SURFACE.md T3.1）**：
  - 载体改为自建脚本任务（30s–2min/run，成本降 5–10×）；SWE-bench 只做里程碑与最终 ID/OOD 评测。
  - R_out 用 |D|=30 探针集 + 轮换，全集仅每 5 步跑；G=4、N_state=2；异步 off-policy GRPO（staleness≤2 + importance 截断）。
  - E1+E2（MVP）≈ **1.05e4 runs，$10–30**（门 A 第 3 条：MVP ≤$500 有 10 倍余量）。
  - E3 四臂合计 ≈ **1.5e4 runs，$20–50**（每臂 ≤2e4 ✓）；E4 + 最终评测 ≈ 2.6e3 runs。
  - **与 T2 模拟的对接警示**：|D|=30×k=1 的探针在 α=0.05/30 下对任何现实效应 power≈0（sim_results 实测）——探针只承担 GRPO 组内相对排序职责，单点归因判据只在 E1/E2 的全额预算处发生；若采纳 OBJECTIONS 第 1 条的 α-spending + ε_eq 修正，门控判定力才能在小预算下成立。
  - 全阶段总计 ≈ 2.8e4 runs / $40–100，仍低于 RRSI/DGM 级（DGM 系 8000 plans/次）。

## 7. 任务书四个"重点回答"的对应

1. **什么实验证明 H1 有效？** E1（归因质量 vs gold，超越 RRSI 簿记）+ E2（同预算端到端 OOD 增益 + regression rate 下降）。二者缺一不可：只有 E1 是 measurement paper，只有 E2 会被质疑"增益来自搜索而非归因"。
2. **什么实验证明 H2 真正学到改进能力？** E4（evolver 泛化协议：未见 harness/域上的样本效率 vs 冻结同款）——仅看最终 harness 分不够（Evo² 已示范）；E3-1（BoN 打平即否证）是必要对照。
3. **如何排除"多搜/多 token/更强模型"的解释？** 全部对比同 run 数同 token 预算（§开头原则）；E3-4 冻结 72B 臂直接检验"更大模型"解释；报告 token 成本表。
4. **如何区分"训练任务上的 harness 改进"与"proposer 能力提高"？** HUINHB 两能力分解 + E4 的 held-out harness/域迁移：harness 改进不迁移而 proposer 能力迁移，二者在 OOD-new-harness 协议下可分离。

## 8. 风险与止损
| 风险 | 概率 | 止损 |
|---|---|---|
| CI-GRPO ≈ λ=0（归因无助训练） | 中 | 论文转 H1 为主（E1/E2 已自洽）+ 诚实报告负结果 |
| C³A 预算内 CI 过宽 | 中 | 降级 sign-only credit；缩小组件池；报告功效分析 |
| BoN 打平训练臂 | 中低 | 转 measurement paper（He 2026 路线组件版） |
| mini 组件面太窄（n=5 不够） | 低 | 加 skills/memory 扩展位（config 化）；或换 SWE-agent 轻量变体做 E4 的第二 harness 家族 |
| Evo² 出 v2 补了归因 | 中 | 差异化点转向 evolver 泛化协议 + 归因统计推断（CI/序贯）——投稿前复查 arXiv |
