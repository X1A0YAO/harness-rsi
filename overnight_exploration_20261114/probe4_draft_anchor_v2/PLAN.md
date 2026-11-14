# Probe4：唯一因素为draft内容存在/清空；条件性新题验证

这是夜间第四且最后一个模型probe，不新增第五个。问题：在相同fewshot数值接口、
REVIEW_RECOMPUTE和实际问题下，历史draft是否锚定了错误目标数量？前3轮结果不改写。

阶段A：4个原历史draft，PRESENT精确复现probe3的S1 prompt IDs；EMPTY只删除其
原始draft token段，DRAFT标签、所有其他prefix/suffix及review指令保持。每条件4次，
AB/BA平衡、greedy/cold KV/64token、不回退/截取/强制EOS。EMPTY必须严格数值接受
4/4且原gold正确4/4，PRESENT必须复现前轮4条生成IDs。否则完整记录8次后科学停止，
不进入下一阶段；不降低前轮门槛，亦不把probe3失败配置说成通过。

阶段B（仅上述新的EMPTY候选过门）：仍只操纵draft内容有/无，在同次模型加载内
用预先固定的8个新pilot题测局部效用。原CANDIDATE_SPLITS.json不变，pilot[8:12]
为4个新support、[12:16]为4个新query；均官方train，不冒充官方test或任务族OOD。
每题生成一次BASE draft（512token），再用相同review system/fewshot/RECOMPUTE/
numeric footer做PRESENT与EMPTY两次review（各64token），两者顺序交替。所有新
support完成后按严格正确数选配置，平局保留PRESENT父；落盘seal后才调用query。
query全部报告且不用于重选。此为2选项冻结流程搜索/能力诊断，不是Proposer学习。

EMPTY仍保留DRAFT空字段和提到draft的相同review指令，避免同时修改第二个因素；
所以结论仅是固定指令下删除draft内容的效果，不是最优direct-solver方案。新题
上EMPTY作为无需生成draft的便宜1调用对照，PRESENT为draft+review两调用；整个
probe实际还为对照生成一次draft，不能把历史draft或cache免费赠送。A为历史
draft条件效应，不拿其单次review成本冒充完整pipeline成本。

最大A8+B24=32请求，1模型/1REAL tokenizer，0Proposer/回放/反向/更新。输出/
forward最大5632（A8×64+B8×512+B16×64），输入65536，fed71136，单prompt2048。
1800秒包含准入/来源/加载/推理/收尾，内留15秒，最多10秒终止清理；工件32MiB。
所有边界按整轮最坏预留，A没过不使用B余额补请求，不再加载第二次模型。

先语法/CPU集成与真实ID权限/先seal后query/动态draft拼接/两条worker分支测试，
CPU问题最多3保留修复轮；通过后夜间累计预留和新鲜commit>=12GiB。运行<2GiB/
遥测未知、资源/CUDA/NaN/持久化/数值/计数/预算失败即停，不重试；资源/CUDA
故障停止本夜所有模型。不得绕过历史梯度失配启动训练，原四轮权重/日志全部保留。
