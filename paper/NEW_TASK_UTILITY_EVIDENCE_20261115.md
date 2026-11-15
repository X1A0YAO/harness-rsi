# 独立新题pilot与CPU数值检查：新增证据

2026-11-15，用户明确批准A线零更新效用pilot和独立B线CPU检查。
讨论稿原“尚未批准”不再适用于这两项；正式训练和B线GPU数值检查仍未运行。
原导师讨论文档、历史实验/失败/权重保持。

A线200请求、96条完整新draft/review pipeline、11639新token、1285.455秒、
1次基座加载、0反向/更新/API/模型重试。8support/16query取自固定GSM8K train，
排除项目记录题、归一化重复；不能声称基座预训练未见或任务族迁移。
H0/H1/H2 query严格格式15/14/15（分母16），正确11/9/10。H1救回1、回归3；
H2救回0、回归1；所有正确率回归均为严格合规的数值错误。H1support6/8的局部优势
未复现在query，不能凭小样本唯一归因。H2四候选均support5/8，按预定编号选C0；
query未参与选择。四候选合法，但三者全BASE重复，全部重新执行并完整计费。

接口筛查通过，预设H2探索效用信号失败。当前接口可以用于该小pilot的配置执行；
未证明Proposer学习、S-CLOO效率、自由文本RSI或等预算优势。query已变为开发证据。

B线CPU143000KiB/3.766秒，fp64合成VJP/有限差分通过1e−8，参数顺序/shape/实际
float32权重/reduction及合成loss scaling核对通过。但保存数组仍重现约3.97%/6.04%
失配；完整双logit上游张量未保存，不能说真实NF4反向已修复。32前向/18反向、
0更新的独立GPU方案只是待审，未借A线预算执行。

建议MODIFY，正式训练STOP。先审核新题反例、编辑空间和实际数值路径；不自动恢复
旧六小时矩阵或使用未用预算补采样。详见[A/B总报告](../bottleneck_diagnostics/newtask_utility_20261115_v2/REPORT_AB.md)、
[逐题与费用](../bottleneck_diagnostics/newtask_utility_20261115_v2/REPORT.md)、
[解读](../bottleneck_diagnostics/newtask_utility_20261115_v2/INTERPRETATION.md)、
[B线CPU报告](../bottleneck_diagnostics/training_numerics_cpu_20261115_v1/REPORT.md)。
