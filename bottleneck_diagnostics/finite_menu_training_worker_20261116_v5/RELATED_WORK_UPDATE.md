# 2026-11-16：直接相关工作与能力目标修订

本会话Astra阅读官方arXiv摘要及HTML方法章节；未复现以下论文。撤回“冻结Executor、
RL训练修改型Proposer、跨任务迁移”可作为首创的宽泛判断。该方向已有直接先例。

|工作、核实版本|训练/优化对象及与本项目的关系|
|---|---|
|[Harness Learning](https://arxiv.org/html/2609.35738v1) §4.3|只更新Proposer；输入任务、父Harness和执行报告，以修改后收益训练。测试时修改Harness并研究未见任务适应，是本项目最直接对照。|
|[Harness-R1](https://arxiv.org/html/2608.02276v1) §3.2|独立工程模型将失败轨迹改成可执行补丁，cold-start SFT后outcome GRPO，目标执行器冻结。不能宣称训练局部编辑器本身新颖。|
|[JIT-Agent](https://arxiv.org/html/2608.25593v2) §4.1|四模块Harness生成器，经历监督/偏好初始化、修复轨迹学习与在线进化；涉及档案和执行验证。不能以生成、修复、进化三阶段名称主张创新。|
|[ScoreFlow](https://arxiv.org/html/2502.04306v1) §3.2–3.4|执行分数建立偏好，Score-DPO更新workflow generator。是学习型生成器对照，不是仅固定模型搜索。|
|[metaTextGrad](https://arxiv.org/html/2505.18524v2) §3.3|优化优化器自身提示和结构；与直接更新1.7B LoRA不同，但“优化器也可优化”并非新贡献。|
|[CoHARL](https://arxiv.org/html/2610.36469v1) §3|跨Harness种群rollout训练共享任务策略，另一个Proposer根据轨迹和档案搜索程序；不能将共享policy权重更新写成Proposer RL。|

早期COMA/CANTANTE/CHILL/GEPA等边界仍保留；本表非穷尽新颖性审查。侧聊补充的
PRewrite、Mixture-of-Prompts、RouteLLM、TAMPO是后续更完整审查的来源线索，本轮
未另做多专家/Router实验，不能把未核实的方法细节当已复现结论。

研究主线收窄：在共同总执行预算下，怎样得到可靠且可迁移的修改，而非仅使训练集
平均分上涨。需要比较廉价整体reward、父配置基线、搜索/蒸馏以及学习型修改器。
组件信用、反事实和教师数据都要计费，不预设S-CLOO优越。当前G4 RLOO是工程学习
基线，不是ACL贡献；目前有限菜单与单H0父配置不能证明自由代码patch或跨父元能力。

本轮优先一个可判定问题：修复数值路径后，同一反馈条件的终点有限菜单策略，是否
在封存query上优于初始策略/H0且降低回归。既有full/masked对照只测评价输入干预。
有条件的救回/退步与逐题oracle差距不等于Router可学。多专家、持久档案、局部编辑
步长和坐标更新只作为未来假设，未叠加到本次预算中。

教师来源账本：Astra本会话提供代码审查、方案与文字分析；没有Astra外部API调用，
没有将人工归因作为因果标签，没有新增示范训练/SFT/DPO分支。人工gate系数仅检验
数值，不是任务收益或教师质量证据。
