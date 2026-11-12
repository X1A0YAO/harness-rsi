# RRSI: Regularized Recursive Self-Improvement of Agent Harnesses

> 复核人：core-papers-verifier（2026-11-11）。一手来源：arXiv abs 页 + HTML v3 全文（已下载存档于 `_sources/rrsi/paper.html`）+ GitHub API 文件树 + 项目页 regularized-rsi.com。lead 的初步笔记（notes/lead/rrsi-notes.md）已核对并入，以下所有结论均有一手证据。

## A. 基本信息（已核实）

- **标题**: RRSI: Regularized Recursive Self-Improvement of Agent Harnesses
- **作者**: Peng Xia, Rujun Han, Zifeng Wang, Yanfei Chen, Yufan Zhuang, Yoonho Lee, Chengsong Huang, Han Yu, Zhongying CuiZhu, Yifei Ming, Huaxiu Yao, Burak Gokturk, Tomas Pfister, Chen-Yu Lee（Google Cloud AI Research 为主 + UNC/Stanford/WashU）
- **版本**: v1 2026-09-21, v2 2026-09-23, v3 2026-10-04（当前 v3）。来源：abs 页 Submission history。
- **发表状态**: 未确认任何会议录用，仅见 arXiv 预印本（项目页 BibTeX 亦写 `journal={arXiv preprint}`）。
- 链接: https://arxiv.org/abs/2609.24972 | https://arxiv.org/html/2609.24972v3 | https://github.com/google-research/rrsi | https://regularized-rsi.com/

## B. 模型与角色（§4.1 Implementation Details，HTML §4.1）

| 角色 | 模型 | 备注 |
|---|---|---|
| Executor policy（三域全部） | **冻结 Claude Opus 4.8** | 另有一组 Gemini 3.5 Flash 复现（§4.3 Table 3） |
| Proposer | Claude Opus 4.8（冻结） | 无参数更新 |
| Analyst（跨轮失败反馈） | Claude Opus 4.8 | §4.1 原文 "the analyst that writes the cross-round failure feedback" |
| Leakage critic | Claude Opus 4.8 | §3.3 Leakage Screening |
| Selector | 规则式（noise floor + cost 规则 + pruning），非 LLM 独立角色 | §3.3、Appendix D.3 |
| Harvey LAB judge | Gemini 3.5 Flash（README，lead 笔记核实） | |

## C. 是否更新模型参数：**否，完全无参数更新**

- §2/§3.1：harness 是唯一优化变量，backbone policy 冻结；整个方法是 test-time 进化搜索 + 规则选择。无 SFT/DPO/PPO/GRPO，无任何训练代码（git tree 中无 trainer/optimizer/checkpoint，见 H 节）。
- Limitations（附录 A）原文承认："Our study focuses on harness-level recursive self-improvement with **frozen backbone models**, and therefore does not address settings where model weights are updated during evolution."

## D. Harness 修改对象（§3.1 + Appendix D.2）

- 编辑空间**完全开放**（§3.1 原文）："prompts, control flow, configuration, context management, tools, skills, memory, and subagents may all be modified, added, or removed."
- 每个 edit 是原子三元组 (component, hypothesis, diff)（Appendix D.2 "Atomic edit representation"；代码 `rrsi/history.py`、`rrsi/propose.py`）。
- **修改粒度**: 组件级（component-level）bundle——每轮 proposer 从约 80-edit pool 起草，bundle 大小受退火预算 b_t 约束（b_max=4/3/4 → b_min=1，Eq.4 余弦调度）。早期可捆绑少数协同 edit，后期每候选仅 1 个 edit。候选以 **git commit/diff** 形式落地（`rrsi/gitops.py`，git worktree 评估）。
- 基础 harness: Terminus-2（coding）、MCP 网关上的 ReAct + 动态 toolbelt（workspace）、ReSum 式上下文管理（Harvey LAB / EngDesign）（§4.1）。

## E. Reward 定义（§2 Eq.1-3 + 附录 B）

- S(H;D) = 任务 verifier 分数均值（k 次试验平均）：TB2.1/SWE-bench 单测通过率；Harvey LAB/JobBench/APEX rubric criteria 比例（LLM judge）；GDPval 对人类专家胜率；EngDesign/Frontier-Eng 冻结模拟器确定性评分。C(H;D) = policy token 数（Eq.1）。
- **Evolve/OOD 划分**（§4.1）: coding 在 TB2.1(89 任务) evolve → SWE-bench Verified OOD；workspace 在 Harvey LAB 120 任务 evolve → 40 任务 ID held-out + JobBench/GDPval/APEX OOD；eng 在 EngDesign(61 任务) evolve → Frontier-Eng OOD。
- 超参（附录 E.1 Table 5）: T=20/20/40 轮，k=2/2/4 试验/任务，δ=0.017/0.004/0.020（实测非调参），b_min=1, b_max=4/3/4, w=3, m_draft=1/2 候选, n_prune=4/4/5, β0=0.10/0.10/0.15, β1=44.5/35.4/24.4。

## F. Credit Assignment / 失败分析机制（对本项目 H1 最关键）

- §3.2 "Evidence-Aware Credit Assignment"：每个 evaluated candidate 记录 (component, hypothesis, source diff, ΔS, ΔC, accepted)，写入 ledger，后续轮 proposer 条件化于此历史——"rejected mechanisms remain negative evidence, while successful mechanisms retain explicit credit"。
- **实质是历史簿记（bookkeeping），不是因果归因**：bundle 内多个 edit 共享同一次 (ΔS, ΔC) 测量；无单 edit 独立评估、无反事实干预、无 Shapley/交互项。作者自己承认靠 b_t 退火到 1 来**间接**逼近可归因性（§3.2 "As later rounds allow fewer edits per candidate, it becomes easier to identify which change is responsible"）。
- 失败分析: analyst（Claude Opus 4.8）写跨轮失败反馈（§4.1）；附录 F 定性案例（Table 8，例如 32 个候选 20 轮只接受 4 个 edit，全是复用基础 harness 已有的 pre-finalize bounce 机制）。
- Structural pruning（§3.3 Lasso 类比）: 基于 prune window 内组件级最大 ΔS（代码 `rrsi/history.py` 的 yield_g），仍是观察性证据。
- 消融（§4.3 Table 2, workspace 域, Evolve/ID-heldout/OOD-Avg/Tokens）: H0 89.4/86.9/39.7/1.56m；无正则化 92.8/88.9/**40.3**/3.80m；去 proposal 正则 90.7/88.8/41.9/2.69m；去 acceptance 正则 91.5/88.7/41.0/3.59m；完整 RRSI 90.5/89.2/**43.6**/2.42m——去掉任一组都会"evolve 分升高、迁移下降"，去掉全部则 OOD 退回 H0±0.6 分。

## G. 跨任务 / OOD 泛化（§4.2 Table 1 + §4.3 + E.2）

- 全部 6 个 held-out split 均提升、无一回退（§4.2）。workspace 域详细对照（Table 1）：

| Method | Harvey(evolve) | ID heldout | JobBench | GDPval | APEX |
|---|---|---|---|---|---|
| H0 | 89.4 | 86.9 | 36.0 | 48.8 | 34.2 |
| Meta-Harness | 93.0 | 89.2 | 37.1 | 49.1 | 35.7 |
| AHE | 90.7 | 88.7 | 37.2 | 47.2 | 33.1 |
| TTHE | 91.1 | 88.5 | 35.2 | 47.0 | 31.7 |
| HarnessX | 91.8 | 89.1 | 36.3 | 48.5 | 34.3 |
| **RRSI** | 90.5 | 89.2 | **40.7** | **52.3** | **37.9** |

- RRSI evolve-set 增益最小但 OOD 平均 43.6 是唯一超过 H0(39.7) 1 分以上者；Meta-Harness 仅 +0.9，HarnessX 持平，AHE/TTHE 低于起点（TTHE −1.7）。OOD 相对提升 7.2%–13.1%（workspace）、Frontier-Eng +24.3% 相对。
- **跨 policy 泛化**（Table 3）: Claude Opus 4.8: TB 74.2→80.2 / SWE 82.0→83.8；Gemini 3.5 Flash: TB 64.6→78.7(+14.1) / SWE 76.8→79.0(+2.2)。
- **跨 backbone 迁移**（Table 4）: 用 Gemini 3.5 Flash 搜索出的 harness 不变换 Gemini 3.1 Flash Lite（未参与搜索的小模型）：TB 11.2→14.6（+30.4% 相对）。
- 统计可靠性（E.2）: 任务级配对 bootstrap 95% CI（Table 6，如 TB +6.0 [+4.3,+9.3]，JobBench +4.7 [+2.9,+7.4]）；独立重复搜索（Table 7）OOD 平均 43.6 vs 43.7，任意 split 最大差异 1.8 分（TB）。
- 成本（§4.3/Figure 4）: RRSI 2.42M tokens/trial、26.3 步，是唯一比所有 evolved baseline 便宜且 OOD 更高的；AHE 最差（3.82M tokens，比 RRSI 贵 58%，OOD 低 4.4 分）；H0 1.56M/21.2 步——进化确实用 test-time compute 买了一部分增益。

## H. 论文声称 vs 实验 vs 代码 vs 承认的未完成工作

- **论文声称**: 正则化的 harness 进化可获得跨 benchmark/跨 policy 迁移且更便宜。
- **实验支撑**: 8 benchmark × 3 域，均有 bootstrap CI 和独立重复；跨模型迁移实验（Table 4）是"机制非 policy 特定"的证据。
- **代码实际内容**（git tree `https://api.github.com/repos/google-research/rrsi/git/trees/main?recursive=1` 核实）:
  - 完整 evolution loop 实现：`rrsi/loop.py`(33KB), `rrsi/propose.py`(21KB), `rrsi/critic.py`, `rrsi/selection.py`, `rrsi/history.py`, `rrsi/analyst.py`, `rrsi/digester.py`, `rrsi/calibrate.py`, `rrsi/schedule.py`, `rrsi/components.py`, `rrsi/evaluate.py`, `rrsi/gitops.py`, `rrsi/llm.py`, `rrsi/driver.py`, `tests/test_core.py`
  - 三域 adapter：`domains/coding|workspace|eng/`（adapter.py, briefs.py, render.py, rrsi.json, eval scripts, OOD 导出脚本 `domains/workspace/ood/run_*.sh`）
  - 基础 harness  vendored：`third_party/harbor_terminus2/`（含 terminus_2.py 82KB）、`third_party/archipelago/`（harness_eng/harness_workspace + runner）
  - **无任何训练代码**（无 trainer/optimizer/GRPO/DPO/SFT），与论文"frozen policy"一致。README 提供 4 条真实 evolution run 的逐轮记录（proposals、critic 决定、gate 决定、diff，见项目页 explorer）。
- **承认的未完成**（附录 A Limitations）: 不涵盖权重更新场景；依赖有限 evolve set 与多个正则化超参；更广的架构/工具生态/更长 RSI 过程未验证。

## 附录 C 四个 baseline 的描述（HTML Appendix C，一行目击）

- **Meta-Harness** (Lee et al., 2026b, arXiv:2608.13951 即 HELIX——见 helix.md): 把 harness 工程形式化为对可执行 harness 代码的外层优化；agentic proposer 可访问源代码、评估分数与前候的执行轨迹，用积累经验提出改进。
- **AHE** (Lin et al., 2026a): 面向 coding-agent harness 的 observability-driven 进化循环；把 harness 组件、执行经验、编辑结果组织成显式表示，使 evolving agent 能诊断失败、提出修改、评估先前编辑效果。
- **TTHE** (Nie et al., 2026): test-time 适应期间进化可执行 harness、权重冻结；维护多个候选 harness，从执行轨迹提修改，用 agentic judge 选择持续到后续输入的 harness。
- **HarnessX** (Chen et al., 2026, arXiv:2606.14249): harness = 模块化类型化原语（prompts/tools/memory/control flow）的组合；trace-driven adaptation 用执行反馈修改和选择 harness 配置。

## §5 Related Work 中与本项目相关的引文线索

- "delta attribution separates edits that install a reusable mechanism from those that merely fit the evolution tasks"（Ding et al., 2026）——直接相关于组件级归因。
- 并行工作：Zhang et al. 2026d（把泛化作为搜索显式目标）、Luo et al. 2026（diversity-preserving archive 替代贪心选择）。
- 单组件进化线索：skills（Yang 2026b; Xia 2026a）、memory（Tang 2025 等）、preference signal（Pan 2026）。

## 与研究问题（组件级 credit assignment + 训练 harness improvement policy）的对照

1. RRSI 占了 "credit assignment" 之名但实质是 **bundle 级历史簿记 + 稀疏化间接归因**——没有反事实单组件干预、没有交互估计、没有把 credit 转成可学习信号。组件级**因果**归因仍是空白，但论文命名必须在 related work 中直接处理。
2. Proposer 冻结（Claude Opus 4.8），**没有任何工作在此链条上训练 proposer**（RRSI 四个 baseline 是否训练见各自文件）。"训练 harness improvement policy" 的 H2 方向在 RRSI 及其 baseline 中均未出现（待 evo2/sbco 文件确认边界）。
3. 其 OOD 协议（evolve set / ID held-out / OOD benchmark 三分 + bootstrap + 独立重复）可直接复用为本项目评测协议模板。
