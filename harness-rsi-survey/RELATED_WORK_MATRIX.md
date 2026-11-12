# RELATED_WORK_MATRIX.md — 相关工作对比矩阵（按与 H1/H2 相关度排序）

> 研究问题：Executor 冻结的 Harness RSI；H1=组件级因果 credit assignment；H2=训练 Harness Improvement Policy（Proposer 梯度更新）。
> 列定义：**修改对象**（harness 哪些部分可改）｜**Proposer 训练**（提出修改的模型是否被梯度更新，及算法）｜**Executor 训练**（任务执行模型是否更新）｜**Reward**｜**Credit Assignment**（归因机制的真实形态）｜**Generalization**（跨任务/OOD 评估）。
> 状态标注：★=arXiv 页 comment 明确的会议录用；未标注 = 仅 preprint（未确认录用）。全部条目经一手核实（abs 页或 HTML 全文或代码），证据见 notes/。

## 第一梯队：直接竞争（必须在论文中正面比较）

| Work | 修改对象 | Proposer 训练 | Executor 训练 | Reward | Credit Assignment | Generalization |
|---|---|---|---|---|---|---|
| **Harness²** (2610.14224, v1 2026-10-09, Google/RRSI 同组) | 执行 harness K=8 组件（AHE file-level 分解+middleware：prompt/guardrails/memory/skills/tool guidance/scripts/subagents/middleware）+ **改进 harness（跨任务 library：harness+EXPERIENCE.md+索引）** | 否（editor=Claude Opus 4.8 冻结；selector 冻结） | 否（Gemini 3.5 Flash / GLM-5 冻结，OpenCode/Codex 载体） | 无 GT verifier：contrastive probe 的行为对照；WB +11.5 / JobBench +4.5 / LAB +11.8pt（单步），+recursion 再 +3.9~6.7 | **contrastive Propose-Probe-Compose：每候选单次执行的对照观察**（作者自认随机性限制可靠性）；lesson 保留以执行对照为门槛；无配对估计量/CI/序贯停止/credit 分解/训练信号 | 任务内 H0 起点改执行 harness；**跨任务只传 library**（改进能力上下文累积）；实测 library 跨 benchmark 迁移（JobBench→WB）与预算-库质量正相关（Fig.7）——**E4 弱版本被占位，受控评测协议未做** |
| **Evo²** (2610.13025, v1 2026-10) | harness 源码多文件 edits；树搜索+crossover 策略库 | **是**：共享 policy 双角色（Proposer TypeA/B + Reflector），SFT warm start + interleaved GRPO（组均值 advantage；公式 2 reward = V̂(h′)−V̂(h) 任务分差；malformed 负罚；trace 证据门槛） | 否（Qwen3.8-27B FP8 冻结；闭源线 GPT-5-mini/Claude Haiku 4.5 也冻结） | held-out 任务分：Polyglot 82.1 / SWE-V 48.3 / LCB 58.0；GPT-5-mini 24.4→48.3 | **无组件归因**：reward 全是 harness 整体前后差；Reflector 诊断是自由文本；"trace 中机制运行过才记分"是执行启发式 | harness 跨 benchmark 迁移（§4.3）+ memory 域；**evolver 自身学习能力协议缺失**（§4.6 未确认） |
| **SBCO** (2608.10157, v1 2026-08) | harness=(P,T,V,Π)：prompt、学习 verifier bank、repair policy 代码（T 冻结） | 否（fixed meta-agent GPT-5.4-medium，TextGrad 文本梯度） | 否（GPT-5.4-mini 冻结） | DeepPlanning composite/match/case-acc；verifier 用 F1 gating（τP=0.80/τR=0.55） | **块坐标上升（3-4 块）**：贪心交替优化，keep-best ratchet；**无反事实、无贡献估计、无交互项**；86% 增益来自 F1≥0.80 verifier | train+val 合并报告（gap 小）；policy 跨 backbone 迁移；无独立 held-out benchmark |
| **RRSI** (2609.24972, v3) | 全组件开放（prompt/control flow/config/context/tools/skills/memory/subagents），原子 (component, hypothesis, diff) 三元组，git commit 落地 | 否（Claude Opus 4.8 冻结 proposer/analyst/critic） | 否（Claude Opus 4.8 冻结；Gemini 3.5 Flash 复现） | S(H;D)=verifier 均值 k-trial；C=token；8 benchmarks，evolve/ID-heldout/OOD 三分 | **"Evidence-Aware Credit Assignment"=历史簿记**：bundle 内所有 edit 共享一次测量；b_t 退火(4→1)间接逼近可归因；pruning 用观察性 max-ΔS | **领域标杆**：5 个 OOD 全正增益（+1.8~+4.7）；bootstrap CI+独立重复；跨 backbone（Gemini Flash→Flash Lite TB 11.2→14.6） |
| **ModularRSI** (2609.14857, v2) | 5 功能模块（Agent Loop/Tool Use/Observation Mgmt/Context Mgmt/Task Completion Detection），每模块受限范围内独立进化+整合阶段 | 否 | 否（跨基础模型迁移验证） | TB2.0 + SWE-bench Verified（2000 个 benchmark-disjoint 进化任务） | **对比启发式**：同任务成败轨迹对比+跨任务聚合 recurring deficiencies；无反事实/统计推断/交互项（整合阶段被动解冲突） | benchmark-disjoint 进化；in-domain+cross-domain 提升；跨模型迁移 |
| **DGM** (2505.22954, v3) | agent 自身全部代码（自指） | 否（foundation model 冻结生成变体；archive+开放式进化） | 否 | SWE-bench 20.0→50.0；Polyglot 14.2→30.7（整体评分验证每个修改） | 失败反馈条件化生成——**He 2026 实证：145 个日志修改中无目标定向性** | archive 域内；跨域依赖任务能力=自改能力对齐（仅 coding） |
| **AHE** (2604.25850, v1 04-28/v4 05-18, 复旦) | 组件文件级（component observability，异构动作空间，可回滚） | 否（进化式；全文未读，摘要级标注） | 否（TF-GRPO 是其对比 baseline 而非自身） | Terminal-Bench 2 pass@1 69.7→77.0（10 轮）；token 少 12%（vs Codex-CLI） | **预测-验证式归因**：每 edit 附自我声明预测、下轮按任务结果验证（falsifiable contract）+ 组件类消融（增益在 tools/middleware/memory 而非 system prompt）；仍是观察性验证非反事实 | 冻结 harness 迁 SWE-bench Verified 更高且省 token；TB2 跨 3 模型家族 +5.1~+10.1pp |
| **HDA/Ding et al.** (2610.22466, 2026-10-15) | —（事后评估协议，非进化方法） | — | — | 11 executor × 3 框架 × math/coding/creativity/agentic | **增益三分解**：artifact-driven overfitting 平均 54% + test-time scaling 14% + residual；结论"validation 信号不足以防过拟合" | 其结论本身即"search-set 增益常不迁移"的量化（H1 动机证据） |

## 第二梯队：强相关（评测协议/单点机制先例）

| Work | 修改对象 | Proposer 训练 | Executor 训练 | Reward | Credit Assignment | Generalization |
|---|---|---|---|---|---|---|
| **He 2026** (2610.14662, measurement) | N/A（实证分析 DGM+受控实验） | N/A | 否（Qwen3-4B/Phi-4-mini 冻结做 instruction revision） | directedness = 目标失败修复 vs 其他失败修复 | **提出了归因有效性的度量**（target repair/transfer/held-out 三分报告）；发现 target repair ⇏ held-out 改进 | 建议协议：分开报告 target repair、related-failure transfer、held-out net change（全代码+prereg 公开） |
| **HUINHB** ★EMNLP 2026 main (2605.30621) | harness 更新（skills/memories 类） | 否（比较各 base 模型的 updating 能力） | 否 | 增益 vs base 模型档位 | **能力分解**：harness-updating vs harness-benefit 两种能力解耦度量；发现 updating 与 base 能力 flat、benefit 非单调 | 跨模型档位系统比较（Qwen3.5-9B≈Claude Opus 4.6 的更新增益） |
| **Beyond Prompts/PRISM** ★EMNLP 2026 (2609.05736) | prompt + tool-boundary middleware（guarded intercepts，受限编辑面） | 否 | 否 | BFCL +14.2/tau2-Retail +14.9/tau2-Telecom +10.1pt held-out lift | **失败聚类→修复路由到组件面**（H1 工程化弱版本：启发式路由，无反事实/估计）+ **RelLift95(B) 保守增益指标**；消融归因 margin 到 routing | optimizer-agnostic 协议：mean/worst-condition lift、repeatability、cost 日志 |
| **AEL** ★EMNLP 2026 Findings (2604.21725) | memory-retrieval policy 池（单组件） | 否（LLM reflection 生成新 arm） | 否 | Sharpe +27%；工单路由 +18%/+51% | Thompson Sampling bandit 选择 + diagnose-before-prescribe 反思注入 arm；机制研究验证因果性 | 跨两个流式任务域 |
| **Evo-Harness** ★EMNLP 2026 Main (2608.15071) | skill harness（context-to-harness skill compilation） | 否 | 否（frozen agent） | TB2/SWE-bench/CL-Bench/WebArena-Infinity 等 5 个 | 无（其摘要自批 prior works "rarely ... isolate the underlying drivers of improvement"） | online 跨域/主题级适应 |
| **HELIX/Meta-Harness** (2608.13951) | typed ports/atoms/recipes/shells/policies 全栈，干预可审计（provenance） | 否 | **数据生成未训练**（438 条 SFT/critic/preference 记录） | code repair 覆盖率 +4.0%（65-candidate portfolio；sibling 轨迹互补覆盖率 +58%） | 干预 identity/effect 保真的基础设施；不量化组件贡献 | one round；sibling trajectories = 反事实对照数据源（未被用于归因） |
| **Co-Harness** (2607.22688) | harness 局部更新（LLM HarnessCritic 从失败轨迹提议） | 否（critic 是 LLM 启发式） | **是**（改进后 harness 的高质量轨迹上 SFT Executor；distill scaffolding into weights） | 200+ 小时 autonomous case study（恢复崩溃/效率/ensemble 发现） | LLM 失败分析→harness 级失败模式→局部更新（启发式，无控制实验） | 单案例研究深度 |
| **Co-Evolving H&M** (2609.09134) | harness（先用弱模型进化）+ 专家轨迹修正 | 否 | **是**（on-policy expert correction：只重写失败 turn） | 7 enterprise 任务（imitation 在 evolved harness 下全面回退 −4~−30pt） | turn 级 localization（时间维）；发现 model-harness fit 交互非单调 | 7 任务系统对比（Qwen3-Coder/Gemma 4） |
| **RHO** (2606.16458) | 多文件 policy repository（robotics；prompts+tools+控制代码） | 否（coding agent 搜索+reflective feedback） | 否（OpenVLA/π0.5 等冻结） | LIBERO-PRO 45.0%（π0.5 12.83%）；Robosuite 70.0%；O3DE 23.5%→44.3% | 环境奖励+执行反馈的反思搜索；无归因 | 跨机器人基准；held-out 提升 |
| **SciMARS** (2611.12552, v1 2026-11-09) | 多智能体团队 harness：H=(P 角色程序, C 协调契约[, M 记忆策略])；三独立编辑器 scope 隔离 + validator | 否（编辑器/合成器/选择器全部冻结；optimizer 明确在可编辑面之外） | 否（GLM-5.3 / GPT-6-Astra 冻结） | ASB 8/18→12/18（GPT-6-Astra）；SAB 11/38→14/38；AppWorld 5/20→11/20；官方 evaluator 仅终评 | **逐候选单次 probe（隔离快照）**——无配对差分估计量/CI/序贯停止；论文自认"单次随机执行不构成因果效应"；无 credit 分解/外传；无训练 | **task-local：修改不跨任务累积**，每任务重置（无 evolve/OOD 分离协议，也无此收益）；自称建立在 Harness² 的 propose-probe-compose 原则上 |
| **SkillSV** (2608.04562) | agent skill 工件内部单元（rules/examples/scripts） | —（估值框架非进化） | 否（frozen agent + held-out 任务分布） | 4 个 agentic benchmark 的 faithfulness/actionability | **structure-aware Shapley + paired deletion + length-neutral padding + rollout-budgeted estimator**——静态估值，用于剪枝/压缩；不在改进回路内 | —（估值质量评估：恢复单元交互、保持聚合 lift） |
| **HiveMind** (2512.06432, AAAI 2026★) | 多 agent 系统中各 agent 节点的 prompt（Shapley 定位低效 agent→自动重写其 prompt） | 否（闭环动作是 prompt 重写，无参数训练） | 否 | contribution-guided online prompt optimization；DAG-Shapley 省 80% LLM 调用 | **Shapley→agent 贡献→闭环优化**（agent 节点粒度的最完整先例）；非 harness 组件粒度、无参数化 proposer | AAAI 2026 |
| **CHILL-Harness** (2607.25825) | 运行时 workflow 编排分支（何时触发反事实调整/选哪条路径） | 否 | 否 | causal intervention effect learning：intervention-relative workflow advantage，advantage-realizing orchestration 只执行期望优势足够的调整 | **反事实 advantage→运行时编排**（在线但非离线 patch 优化、非组件粒度、无 proposer 训练） | 未确认 |
| **CCI** (2605.05716, preprint under review) | 5 组件（planning/tools/memory/reflection/retrieval）子集选择 | —（测量论文） | 否（Llama-3.1-8B/70B） | 2^5 全因子 96 条件×≤10 seeds（HotpotQA/GSM8K） | **精确 Shapley + 主效应回归 R²=0.916 + 交互项（三体 +0.175 CI[+0.003,+0.351]）+ 56.3% 可加性违反**——证明组件交互显著、贪心不可靠 | 跨模型家族（Qwen2.5）复现；prompt 改写鲁棒 |
| **Agent Lightning** (2508.03680) | agent 执行（MDP 化接口）——训练 policy LLM 本身 | N/A（其训练对象是 agent 内 policy LLM：PPO/GRPO/EPO 兼容；另有 in-context policy/APO 路径） | **是**（policy LLM 梯度更新；replay+AIR 中间奖励） | 任务级 reward 分摊到每次 LLM 调用（层级式） | **temporal/structural credit**：trajectory return → 调用级分摊；AIR 用系统信号给中间奖励——非组件贡献估计 | 任意 agent 框架接入（数据接口贡献） |

## 第三梯队：方法论借鉴（组件/训练/归因的单点先例）

| Work | 一句话定位 | 与 H1/H2 的关系 |
|---|---|---|
| **FlowReasoner** (2504.15257) | 蒸馏+RLOO 训 query 级 workflow 生成 meta-agent | H2 最近先例之一，但对象是一次性 workflow（执行后即弃）非迭代 harness 修改 |
| **DyLAN** (2310.02170, COLM 2024★) | Agent Importance Score 做团队角色归因后选择 | H1 最接近的已发表归因碎片；一次性选择、非反事实、非迭代 |
| **SICA** (2504.15228) | self-improving coding agent 编辑自身实现 | 对象重合度高；无训练无归因 |
| **RLPrompt** (2205.12548, EMNLP 2022★) | soft Q-learning 优化离散 prompt token | H2 的单组件（prompt 串）训练先例 |
| **GPTSwarm** (2402.16823, ICML 2024★) | 节点/边双通道优化 agent 图（边可微） | 结构先验式"组件"处理，非因果归因 |
| **MaAS** (2502.04180) | supernet 参数化架构分布采样 | 训练的是架构分布参数，非修改提议者 |
| **AgentSquare** (2410.06153) | 四模块（Planning/Reasoning/Tool/Memory）进化搜索 | 模块分解同构先例（与 ModularRSI 对齐可引） |
| **ADAS** (2408.08435) / **AFlow** (2410.10762) / **EvoAgent** (2406.14228, NAACL 2025★) | 冻结 meta-agent 编码搜索 / MCTS workflow 图 / 进化多 agent | 概念锚点与 baseline 池 |
| **GEPA**（Evo² 引为 baseline 族；He 2026 做了对照） | 反思式 prompt 进化 | He 2026 显示其与 8 步修订循环 held-out 相近——提示 prompt-only 优化天花板 |
| **OPRO** (2309.03409, ICLR 2024★) / **ProTeGi** (2305.03495, EMNLP 2023★) / **APE** (2211.01910) / **EvoPrompt** (2309.08532, ICLR 2024★) / **PromptBreeder** (2309.16797) | prompt 优化家族（元提示/文本梯度/进化/自指变异） | H2 对照标杆；ProTeGi 的"反事实批评"思想可借 |
| **DSPy** (2310.03714) | pipeline 模块参数编译 | 程序化 harness 表示先例 |
| **COMA** (1705.08926, AAMAS 2018——注意 rl-credit 团队勘误：任务书给的 1707.04395 有误，正确为 1705.08926) | 反事实 multi-agent credit（marginalized Q 基线） | 思想迁移：marginalized-S 反事实基线（去掉组件 i） |
| **GRPO** (2402.03300 §2.2.1) / **PPO** (1707.06347) / **DPO** (2305.18290, NeurIPS 2023) | 组内相对优势 / token-level on-policy / 偏好对离线 | H2 算法基座；GRPO 组内对比=粗粒度反事实 |
| **Shapley/SHAP、RUDDER (1806.07857)、HCA (1912.02503)、CheckList (2005.04118)** | 博弈论归因 / 时间信用回溯 / 后见之明信用 / 行为测试 | H1 方法论工具箱（Shapley 用于 agent 组件的先例见第二梯队 SkillSV/HiveMind/CCI 条目） |
| **ToolRL (2504.13958) / ToolFormer (2302.04761)** | RL 训工具使用（改 Executor 权重） | 问题设定正交（我们 Executor 冻结） |
| **Harness Scaling for Agentic RL** (2610.29458) / **Mid-Harness** (2609.39982) / **StateM** (2608.15089)（open-world 子家族补查 2026-11-12，notes/lead/open-world-family-search.md） | harness 多样性作 RL 训练维度（改权重）/ 动作级 test-time 采样+验证 / 人工 runbook 工程极致（$15 达 95.3% TB2.1 raw） | 仅方法论借鉴（三篇均无组件统计归因、无 credit 转化；Mid-Harness=CCB-HO 的动作级亲戚，"弱 verifier 下采样无益"与 He 2026 互证；StateM 是 harness 层性价比的动机证据与高 bar 反例） |
| **FunSearch (Nature 625:468 2024) / AlphaEvolve（编号未确认） / EoH (2401.02051) / LLaMEA (2405.20132)** | 程序/元启发式进化 | 搜索范式参考 |

## 关键横向结论

1. **"是否训练 Proposer"轴**：全部已核实工作中只有 **Evo²** 训练了面向多组件 harness 修改的 Proposer（SFT+GRPO）。FlowReasoner/RLPrompt 训练但对象不同；SBCO 明确 fixed meta-agent；RRSI/ModularRSI/DGM/SICA/ADAS/AHE/TTHE 全是冻结 proposer 搜索。（HarnessX 摘要声称产出"model training signal"，是否真实训练未确认——需读全文。）
2. **"组件归因"轴**：没有人同时做到 反事实干预 + 修改级在线归因 + 统计估计 + 交互项 + credit 外传。谱系（按粒度/闭环程度）：RRSI=簿记、AHE=预测-验证（观察性）、ModularRSI=对比启发式、PRISM=聚类路由、SBCO=贪心分块、**HiveMind=Shapley→agent 节点→闭环 prompt 重写**（最完整的闭环先例但粒度是整 agent）、**CHILL-Harness=反事实 advantage→运行时编排**（在线但非离线 patch）、SkillSV=静态 Shapley 估值（skill 单元，回路外）、CCI=静态 factorial/Shapley（子集选择，回路外）、HDA=事后三分解（回路外）、DyLAN=一次性分数、He 2026=只诊断不给方法。**"组件粒度 × 离线改进回路 × 带不确定性 × credit 转化为训练信号"的乘积为 0。**
3. **"Executor 训练"轴**：Co-Harness / Co-Evolving / Agent Lightning / ToolRL 更新权重；RRSI / Evo² / SBCO / DGM / ModularRSI / Evo-Harness / AEL / RHO / AHE / TTHE 冻结。我们属于冻结阵营，与 Evo² 闭源线、RRSI、SBCO 同设定。
4. **"泛化协议"轴**：RRSI（8-benchmark 三分+CI+重复）> AHE（跨 3 模型家族+SWE 迁移）> Beyond Prompts（RelLift95）> Evo²（跨 benchmark 迁移）> SBCO（train+val 合并）> DGM（域内 archive）。我们应取 RRSI+RelLift95+He 三分+HUINHB 能力分解四协议的并集。
