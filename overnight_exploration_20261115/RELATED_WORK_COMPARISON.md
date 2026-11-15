# 原文核验：COMA、组件信用与Harness学习

2026-11-15核对下列一手方法/附录。2026条目按预印本处理；下面是论文自报方法，
不是本项目复现成绩。六篇有限核验不支持“没有先例”或首创断言。

|工作与原文位置|修改对象；模型权重|反事实/信用定义；实际执行或预测|actor/决策输入与目标|迁移证据边界；成本口径|
|---|---|---|---|---|
|[COMA](https://arxiv.org/html/1705.08926v3)，§4 Eq4/critic表示|多agent策略与集中Q critic均训练|固定其他动作、按当前策略边缘化自身动作；critic预测Q，不逐项重跑环境|actor本地动作观测历史；score×集中critic优势，critic由经验训练|StarCraft多智能体实验，非Harness修改；critic调用省环境分支不等于省全部采集/训练费|
|[STACKFEED](https://aclanthology.org/2025.emnlp-industry.176.pdf)，§4.1–4.2、图2、附录MCTS|RAG知识库文档；方法未报告LLM权重优化步骤|自称COMA-inspired，集中LLM反思定位文档、给文档actor文字反馈；编辑KB后实际评分/MCTS搜索|critic看失败查询、专家反馈和KB；actor看文档及针对性反思，优化KB状态|固定任务KB的改进，不是训练可迁移Harness Proposer；不能把MCTS及LLM反思费用视作免费数值COMA baseline|
|[CANTANTE](https://arxiv.org/html/2605.13295v1)，§3.2、§4.1、附录D.2|固定工作流内各agent提示词；实例为CAPO等文本优化，不是actor权重RL|对同一query的K个联合配置真实轨迹作组内比较；prompted LLM输出各agent信用，未要求逐个单槽替换|归因器看query、各agent输出与系统分数；信用送局部提示词优化器|是直接重叠的组件信用先例，不是策略加权Q marginal；10M token口径含task、optimizer及attributer调用|
|[CHILL-Harness](https://arxiv.org/html/2607.25825v1)，§CIEL/ARCO、A.4、C.4|工作流干预与Skip/Light/Full、Keep/Change等决策；效果/决策模块离线训练|同checkpoint factual/candidate配对执行监督效果；测试使用冻结预测器，不再配对重放|输入当前context和原workflow；效果加权平方损失、干预/决策分类，轨迹弱标签另列|直接已有反事实Harness学习，不能只称在线规则；测试成本含main/planner，离线配对采集另记且不含在测试token中|
|[MultiPrompter](https://arxiv.org/pdf/2310.16730v1)，§3、A.1、A.2|多个GPT-2 prompter及集中value模型权重更新|轮流生成提示片段，value条件含后继prompter片段；GAE+PPO，非COMA当前策略动作边缘化|初始prompt与生成前缀；含图像相关性/美学和合作奖励|主要文生图，非递归Harness补丁迁移；不能把训练/图像奖励调用和本项目2-stage算术请求等价|
|[HarnessX](https://arxiv.org/html/2606.14249v3)，§5.1–5.4、§6.5|harness侧AEGIS非参数结构编辑；GRPO更新执行任务模型M|共享轨迹buffer跨harness按task组奖励；不是组件COMA；梯度作用于原harness上下文的任务输出token|meta-agent读执行trace；模型重放轨迹、cache行为logprob做clipped GRPO|训练对象是task model而非已确认训练Harness修改Proposer；复用rollout不是数据、重放或训练零成本|

## 对本项目的影响

CHILL-Harness要求撤回旧notes中把它仅归为“在线编排、没有离线反事实学习”的概括。
它明确区分配对效果标签与轨迹弱监督，并冻结评价模块；值得借鉴其数据角色与成本拆分。
但它的workflow效用/决策目标不等于我们的raw score-function组件梯度或S-CLOO。

CANTANTE允许分数全同情况下看中间轨迹给文字信用。它提供可借鉴的诊断方向，但
这种信用不是已执行反事实的识别量，也不自动无偏；不能拿它替代本项目的strict奖励后
声称“无需改变目标”。STACKFEED的文字critic同样不能冒充原版COMA数值Q-baseline。

MultiPrompter证明多prompter参数训练已有先例；引用COMA不代表使用其Eq4。
HarnessX必须区分task model参数RL和harness侧结构优化；它不支持“模型完全不训练”
或“训练的就是Proposer”两个笼统结论。我们不得以“RL+Harness+组件”关键词主张新颖性。

PRewrite、Retroformer、RetroAct、ScoreFlow、GEPA、TRUCE等既有对照继续保留，见
[既有原文调研](../paper/route_update_20261115/RELATED_WORK_AND_BRANCHES.md)。
本次不重新运行这些方法，不声称训练有统一必要顺序或S-CLOO必胜。

## 尚未核实与禁止外推

未复现任何一篇论文；没有独立审计其代码、统计或结果。CHILL完整离线数据量、
效果/决策模块具体网络规模与完整采集/训练费用尚未核实，不能推算其在8GB硬件上
的可行性或把测试效率当全成本回本。STACKFEED的LLM权重未更新表述限于所读方法
和算法，不能外推所有相关实现。没有确认六篇中哪篇实现了本项目完整同设定的
“固定Executor、训练修改型Proposer、组件信用、跨任务/父Harness迁移、等总预算”闭环；
这只是本次核验范围，不是全球空白或论文贡献已经成立。
