# RRSI 的四个 baseline/引用工作核实（一手：arXiv API 摘要）

> 2026-11-15晚全文更新：[HarnessX v3 §5.1–5.4](https://arxiv.org/html/2606.14249v3)
> 明确AEGIS非参数harness编辑与跨harness GRPO并行使用共享轨迹；梯度作用于task
> model的任务输出token。下文“是否真实训练模型未确认”已被方法原文补足，但不能
> 因此改称训练Harness修改型Proposer。未复现其结果，完整成本/边界见
> [新对照表](../../overnight_exploration_20261115/RELATED_WORK_COMPARISON.md)。

> 复核人：core-papers-verifier（2026-11-11）。方法：`https://export.arxiv.org/api/query` 全文检索，命中后以返回的官方摘要为准；RRSI v3 附录 C 的 baseline 描述作交叉对照。未读全文的部分明确标注。

## 1. AHE — Agentic Harness Engineering（RRSI 引作 Lin et al., 2026a）

- **arXiv:2604.25850**，v1 2026-04-28，v4 2026-05-18。标题 "Agentic Harness Engineering: Observability-Driven Automatic Evolution of Coding-Agent Harnesses"。作者 Jiahang Lin, Shichun Liu, Chengjun Pan, Lizhi Lin, Shihan Dou, Zhiheng Xi, Xuanjing Huang, Hang Yan, Zhenhua Han, Tao Gui, Yu-Gang Jiang（复旦 NLP 组）。https://arxiv.org/abs/2604.25850
- **修改对象**: 每个可编辑 harness 组件给 file-level 表示（component observability）——组件级、可回滚的文件表示；摘要明确提到 heterogeneous action space across editable components。
- **是否训练 proposer**: 摘要未提权重更新；机制是 closed loop 的 evolving agent + layered drill-down evidence corpus（未确认细节，仅见摘要）。
- **Reward/结果**: Terminal-Bench 2 pass@1 69.7%→77.0%（10 轮 AHE），超 Codex-CLI(71.9%) 及 self-evolving baseline ACE、TF-GRPO（TF-GRPO 这个名字暗示有 GRPO 训练的对比方法，AHE 本身是进化式）。
- **归因机制（对 H1 关键）**: "decision observability pairs every edit with a self-declared prediction, later verified against the next round's task-level outcomes"——每次编辑附带自我声明的预测、下一轮按任务级结果验证，把 edit 变成 falsifiable contract。这是**预测-验证式组件归因**，比 RRSI 的 bundle 簿记更接近归因，但仍是观察性验证而非反事实干预。
- **组件级消融**: "Ablations localize the gain to tools, middleware, and long-term memory rather than the system prompt"——增益归因到具体组件类别（tools/middleware/长期记忆 而非 system prompt），并得出 "factual harness structure transfers while prose-level strategy does not"。
- **OOD**: 冻结 harness 直接迁移 SWE-bench Verified：总成功率更高且 token 少 12%；TB2 跨 3 个模型家族 +5.1~+10.1pp。

## 2. TTHE — Test-Time Harness Evolution（RRSI 引作 Nie et al., 2026）

- **arXiv:2607.08124**，v1 2026-07-09，v3 2026-11-04（22 页 5 图）。标题 "TTHE: Test-Time Harness Evolution"。作者 Jun Nie, Yonggang Zhang, Jun Song, Qianshu Cai, Dahai Yu, Yike Guo, Xinmei Tian, Bo Han（HKBU/CUHK-SZ 等）。https://arxiv.org/abs/2607.08124
- **修改对象**: 可执行 harness 程序本体（"the executable harness as the state of test-time adaptation"），test-time 在**无标签** test batch 上进化候选 harness 种群。
- **是否训练**: 明确**无权重更新、无最终答案标签、无单独训练的 adaptation model**（摘要原文 "without weight updates, access to final-answer labels, or a separately trained adaptation model"）。solver、proposers、judge 是同一冻结 LLM 外围的不同 harness。
- **Reward**: execution traces + execution-derived proxy signals（无标签代理信号），judge 据此选择候选；摘要承认 "proxy reliability as a central challenge"。
- **归因**: agentic proposers reason over execution traces（轨迹级失败分析，未见组件级反事实）。
- **评测**: 六个执行型 benchmark：text-to-SQL、competitive programming、software engineering、data-science coding、terminal tasks、agentic tool use。数字见全文（本次未读，仅摘要）。
- **RRSI 中的表现**: workspace 域 OOD 最差 baseline（JobBench 35.2 / GDPval 47.0 / APEX 31.7，均低于 H0），RRSI Table 1。

## 3. HarnessX（RRSI 引作 Chen et al., 2026）

- **arXiv:2606.14249**，v1 2026-06-12，v3 2026-07-23。标题 "HarnessX: A Composable, Adaptive, and Evolvable Agent Harness Foundry"。作者 Tingyang Chen, Shuo Lu, Kang Zhao, Weicheng Meng, Hanlin Teng, Tianhao Li, Chao Li, Xule Liu, Jian Liang, Zhizhong Zhang, Yuan Xie, Heng Qu, Kun Shao, Jian Luan（腾讯等）。https://arxiv.org/abs/2606.14249 项目页 https://darwin-agent.github.io/HarnessX/
- **修改对象**: typed harness primitives（类型化原语）经 substitution algebra 组装；进化引擎 **AEGIS** 是 trace-driven multi-agent evolution，声称建立在 "operational mirror between symbolic adaptation and reinforcement learning" 上。
- **是否训练（对 H2 关键）**: 摘要明确 "closes the harness-model loop by turning trajectories into both **harness updates and model training signal**"——声称同时产出模型训练信号（是否真的训练、训练什么未从摘要确认，需读全文；"operational mirror" 也可能只是类比。未确认）。
- **Reward/结果**: 五个 benchmark（ALFWorld, GAIA, WebShop, τ³-Bench, SWE-bench Verified）平均 +14.5%（最高 +44.0%），增益在 baseline 最弱处最大。
- **归因/OOD**: 摘要未见组件级归因与 OOD 泛化实验（未确认，需全文）。
- **RRSI 中的表现**: workspace 域 OOD 与 H0 持平（37.1/49.1/35.7 vs 36.0/48.8/34.2 略高，OOD 平均回到 base）。
- **附注（第三方批评线索）**: LiteEvo（arXiv:2609.33146, Choi et al.）摘要批评 HarnessX "starts each benchmark from a handcrafted harness, reports gains on the tasks it evolved on, and budgets 100 to 175 million meta-agent tokens per benchmark"，其复现平均 67.3 vs 自家 71.0。引用时注意这是竞争性陈述。

## 4. Ding et al. 2026 "delta attribution"（RRSI §5 引用，已定位到具体论文）

- **arXiv:2610.22466v1**，2026-10-15。标题 "Harness-Delta Attribution: Dissecting Gains From Harness Evolution"。作者 Wenxwan Ding, Qin Lu, Changlong Yu, Sha Li, Shuowei Jin, Xin Liu, Zhenyu Shi, Greg Durrett——与 RRSI 参考文献条目（Ding, Lu, Yu, Li, Jin, Liu, Durrett）吻合。https://arxiv.org/abs/2610.22466
- **内容（对 H1 极重要）**: 提出 **Harness-Delta Attribution (HDA)** 评估协议，把 harness evolution 的 search-set 增益分解为三部分：artifact-driven overfitting（对搜索集的过拟合）+ test-time scaling 可解释的增益 + residual（可泛化改进的上界）。
- **规模与结论**: 11 个 executor 模型 × 3 个 harness-evolution 框架 × math/coding/creativity/agentic 任务；21 个统计显著的设置中，overfitting 平均解释 **54%**、test-time scaling 平均解释 **14%**，二者合计在 14/21 个设置中超过 50%。search-set 增益常无法迁移到 held-out；validation-based 信号不足以防止过拟合。
- **含义**: (a) 直接量化了 RRSI 所述"evolve-to-transfer gap"；(b) 是**事后增益分解协议**而非进化内 credit assignment——H1 若做"进化过程中的因果组件归因"与 HDA（事后评估）互补且不重叠，但必须在 related work 对话。

## 汇总对照表（五篇：RRSI + 四 baseline/引用）

| 工作 | arXiv | proposer 训练? | 修改粒度 | 组件级归因 | OOD |
|---|---|---|---|---|---|
| RRSI | 2609.24972 | 否（冻结 Opus 4.8） | 开放空间原子 edit+bundle（b_t 退火） | bundle 簿记+稀疏化间接 | 8 benchmark，全 held-out 提升 |
| AHE | 2604.25850 | 否（进化式，未确认全文） | 组件文件级 | **预测-验证 falsifiable contract + 组件类消融** | SWE-bench 迁移 + 跨 3 模型家族 |
| TTHE | 2607.08124 | 否（无权重更新明示） | 可执行 harness 程序 | 轨迹推理（proposers） | 6 执行型 benchmark（未确认数字） |
| HarnessX | 2606.14249 | 声称产出"model training signal"（未确认） | 类型化原语组合 | 未见（未确认） | 5 benchmark，未见专门 OOD 协议 |
| HDA (Ding) | 2610.22466 | —（评估协议） | — | **增益三分解（过拟合/算力/残差）** | 结论即"过拟合占 54%" |

## 未确认项

- AHE/TTHE/HarnessX 的全文细节（训练细节、judge 模型型号、组件清单）未逐节核实，仅基于 arXiv 官方摘要 + RRSI v3 附录 C 的二手描述（已标注）。
- HarnessX "model training signal" 是否真实训练了模型权重：未确认，需读全文 §方法。
