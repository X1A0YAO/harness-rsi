# Probe3：固定数值接口，检验真实review组件效用

独立问题：probe2 fewshot已严格4/4，但仍把Sophia吃掉的数量答成整份重量，联合门
只有3/4正确。主16请求中事先已由Proposer选出REVIEW_RECOMPUTE；相对REVIEW_BASE，
该可执行操作是否纠正所请求数量？这是历史draft条件下的真实组件效用，不是新训练。

S0精确复现probe2的S1输入；S1仅替换review槽位为现有catalogue逐字指令：
"Recompute the requested quantity from the original problem and compare it with the draft."
system/两个示例/实际题/历史draft/输出footer/greedy/mask/EOS/cold KV/64token全不变。
不根据gold改指令；不剥数字、不回退、不重采样，不把probe2联合门槛改写为通过。

四题×两条件8请求，AB/BA平衡；1个1.7B/seed42模型与1REAL tokenizer，输出/
forward512、输入16384、fed16888，0Proposer/概率回放/反向/更新；900秒含准入/
加载/收尾，预留15秒在内，最多10秒终止清理，16MiB工件。CPU先行，来源与旧
控制精确复现，新鲜commit>=12GiB，运行<2GiB/遥测未知/资源或数值失败即停不重试；
资源/CUDA故障停止夜间额外模型。预算作为第三probe独立累计，不重置。

主指标：严格数值接受、原gold精确正确各/4和配对差值，全部raw/概率/终止/费用。
预定候选门仍接受4/4且正确4/4才可将联合配置用于下一独立少量support/query。
S0生成IDs必须复现probe2相应treatment，否则停止单因素解释。不同slot反事实
只限这四个固定draft，不能外推为完整两阶段任务、RL学习、梯度质量或迁移。
