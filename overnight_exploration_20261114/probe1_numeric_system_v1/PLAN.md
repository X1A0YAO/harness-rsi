# Probe1：已有数值规则的 system 强化

独立假设：旧VALUE接口的user尾部规则已一致，但通用solver system仍使review产生
解释文字。在system中再写同一条既有数值输出规则，是否修复严格完整数值合规？

仅改变 system 文本：S0原通用system；S1=原system+原VALUE尾部规则逐字重复。
user正文、4个历史draft、父review槽位、末尾规则、贪心、cold KV、mask、EOS及严格
answer_value/既有gold metric不变。S0逐条复现历史VALUE的prompt IDs；不强制EOS、
不遇数字提前停止、不回退答案、不额外筛选。4题各S0/S1，顺序AB/BA平衡。

8个Executor请求、0Proposer；每次64新token，prompt2048，输入16384、输出512、
forward512、实际fed16888，0回放/反向/更新。一次同一1.7B/seed42本地NF4模型加载，
900秒含准入/校验/加载/执行/收尾，内含15秒收尾预留，另最多10秒终止清理。
工件16MiB，额外夜间累计账本预留该probe；失败即停、不重试，资源/CUDA失败后
停止整夜额外模型。先语法/CPU集成，内存>=12GiB；运行<2GiB或未知遥测即停。

主指标：strict数值payload接受与精确数值正确各/4，全部raw/终止/费用保存。
预先门槛：S1两项都4/4才允许把该接口固定用于下一小型真实效用测试；不降低。
配对救回/回归逐题披露，不作显著性或容量断言。S0若ID复现失败则停止解释干预。
这只是历史draft下的输出/正确性门；不是完整两阶段收益、学习或迁移证据。

CPU准备最多3个保留版本，每轮120秒/256MiB（需要时明确计数），不导入torch/
transformers/模型，不读取权重。本实现沿用已有loader/监督/严格parser，只新增
8请求system干预、512限额与账本。任何model运行失败不得在新目录原样重试。
