# Probe2：两个纯数值聊天示例是否修复整段边界

独立假设：probe1的system强化得到2/4但仍在正确数值后继续解释/给算式；在保持
该system与实际user全文不变时，加入两个通用user/assistant示例（2+3→5，6×7→42），
能否表达完整回答/终止形状？例子不含四个目标题的gold，不训练参数。

S0=probe1的S1逐条精确提示IDs；S1在system与实际user之间增加这四条示范消息。
只改变少量format demonstrations，实际题/draft/review/footer、贪心、cold KV、
mask/EOS、严格完整数值parser/serializer/gold均不变。四题×两条件、AB/BA平衡，
64新token，无强制EOS/数字截断/回退/重采样。门槛仍S1严格接受4/4且正确4/4。

最多8请求、1模型/1REAL tokenizer、0Proposer/回放/反向/更新；输入16384、输出/
forward512、fed16888，含准入/校验/加载/收尾900秒，内含15秒收尾、清理最多10秒，
工件16MiB。先语法与CPU集成、再独立夜间预留与新鲜>=12GiB准入，低于2GiB/
遥测未知/OOM/NaN/持久化/数值/预算失败即停止不重试；资源或CUDA失败后夜间不再
做模型。额外累计上限不重置，此为第二个不同假设探针，不重跑probe1。

S0必须复现probe1 treatment的4条生成IDs，否则停止单因素解释。报告全部接受、
正确、EOS/length、raw、费用、配对救回与回归。即使通过也只修复历史draft下接口，
不能当真实两阶段效用或学习证据；下一项才是独立预注册的少量真实support/query。
