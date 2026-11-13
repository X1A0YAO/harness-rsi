# GSM8K零训练能力与冻结搜索预检候选

**NOT_READY / NOT_AUTHORIZED_TONIGHT。** 这是供后续审核的新增真实任务范围，不
沿用任何旧GPU批准。今夜只执行源文件/CPU审计；大规模训练仍需用户批准。

目的：判断固定1.7B能否按统一答案合同运行两阶段Harness、冻结Proposer是否能
生成合法改动、预算日志是否可信，测量真实token/时间与非饱和信号。不以必须
看到候选获胜为门槛；不产生学习/迁移或统计显著性结论。

## 固定设计与公开最大预算

仅seed42，同一已有Qwen3-1.7B修订/4bit，最多加载一次。首个能力探针的Proposer
和Executor都用冻结基座、不加载LoRA、不更新参数；未来RL的adapter隔离另验证。
候选用完整分布温度1/top_p1/top_k0采样，Executor固定greedy；实际生成终止符、
输入表示、禁止控制token及score记账必须先实现并CPU检查后冻结，当前尚未完成。

从已冻结pilot16组中按现有顺序取前4作support、随后4作query；余8不使用，不根据
观察效果补题。全部正式train/dev/test清单仍不进入这个小探针。两条固定人工
Harness（父/结构化指导）加两个冻结Proposer子候选；两个槽位各独立生成一次，
不重采样非法输出。具体父文本/GSM8K模板尚未冻结，这是NOT_READY原因之一。

先评价父在4support的事实轨迹，再以相同不可变父与共同事实摘要生成两个候选
（4个组件生成）；摘要只含问题、父输出与数值正确性bit，不含gold数值/解答。
确定性截取上限须先冻结并全部计入输入，不能调用免费总结模型。
然后评价人工基线及两个候选在相同4support上的效果；选父/人工/两个子候选中
support数值EM最高者，平分顺序固定父→人工→候选0→候选1，不按query选。
最后在封闭4query上评价父/人工/所选三者；即使胜者重复也保留逻辑请求与cache命中。

| 项目 | 硬上限 |
| --- | ---: |
| model load / seed / 参数更新 |1 /42 /0 |
| support Executor episode |4Harness×4task=16 |
| query Executor episode |3Harness×4task=12 |
| Executor两阶段episode合计 |28 |
| Executor生成调用 |56 |
| Proposer组件生成 |4 |
| 总生成调用 |60 |
| 单次模型输入 / Executor新token / Proposer新token |2048 /512 /64 |
| 输入token总量 |122880 |
| 输出token总量 |28928 |
| 全局墙钟 / 终止宽限 |30分钟 /10秒 |
| 新工件（不复制既有模型） |128MiB |
| 付费API / backward / optimizer step |0 /0 /0 |

“60调用”指生成请求，不是60次逐token model.forward；生成内部forward/token均
另记。KV不跨角色/请求共享。最坏token数不是吞吐预测，当前不保证30分钟完成。
EOS计入实际生成费用，转入review的保留IDs/终止裁剪规则必须显式记录。最大值
不因cache命中而允许多采样；命中仍记逻辑请求，不能把省下调用用于扩大pilot。

## 准入、通过与停止

先通过GSM8K专用模板/tokenizer全组合长度、数据与指标/任务权限、独立槽位/RNG
设计、实际生成序列score来源及精确计费的CPU检查。现有IFEval分段合同不直接证明
GSM8K或实际采样器就绪。固定代码/来源/hash与预算后才能审GPU执行。

运行前Windows提交余量>=12GiB、GPU身份/无项目残留任务可读；运行中提交余量
<2GiB、CUDA OOM、依赖/权重/输入/终止/评分/计数不一致，立即停止保存、不重试。
每次调用前预留最坏资源，任何上限先到即停；不降低输出预算、换题/解码或延时补跑。
四次组件生成少于两次合法时停止后续模型调用，报告合法性失败；无联合重采样。
资源/门槛失败不重启新进程规避，保留部分日志与已消耗预算。

完成且日志守恒、答案合同可评价、独立上下文无泄漏则工程通过。若结果全对/全错、
大量格式失败/截断或没有合法效果变化，记录为后续设计限制，不自动投入RL。
query仅4题，逐题报告，不能作可靠效应量/显著性或新父/跨族迁移估计。

## 后续决策

通过只允许提报主实验，不自动开训。主实验需五臂强对照、多个初始父/seed、同
总预算曲线及真正迁移分布；预算必须依据实测成本重新提交。原toy长实验和已失败
优化器检查仍终止，本探针不会修改它们或把端点数值门槛放宽为通过。

## 2026-11-14 03:02 CPU实现附注

已另存[CPU编排实现](../gsm8k_pilot_cpu_v1/REPORT.md)：父/人工文本、公共答案合同、
实际pilot ID权限、支持反馈、四个独立请求、选择前后隔离与EOS计费/score接口均
具体化。42控制、194模拟调用、91合成评分一次通过，未加载实际tokenizer或模型。
完整预算仍28episode/60请求，没有因重复cache命中扩大规模。

本候选继续NOT_READY/NOT_AUTHORIZED_TONIGHT。手写byte codec不证明Qwen长度，
模拟logprob不证明实际概率正确；GSM8K专用Qwen长度、实际backend及GPU准入/全局
watchdog、RNG/KV仍未验证。下一步仅做有界CPU输入检查，不能直接执行GPU。

03:18附注：[实际Qwen预检](../gsm8k_tokenizer_v1/REPORT.md)已完成一次tokenizer-only
加载：176候选、Executor包络最大764通过，但原48-token父反馈经JSON重分词在
换行/tab压力夹具中变成3503tokens，调用前拒绝。故父反馈合同需MODIFY，当前
不能进入GPU。预设Unicode字符均单token，相应截断控制未覆盖，未用空占位冒充
通过。未修改旧编排代码或缩短反馈后重试；下一版应另存有证明的反馈输入预算。

03:38附注：[反馈v2修正](../gsm8k_feedback_v2/REPORT.md)另存后一次CPU检查通过53
控制；固定布局最大229+payload704给出933-token上界。换行/tab夹具3503→627，
UTF8原始字节控制补齐。旧实现/证据未改，28episode/60模拟调用仍不扩大。
Proposer系统角色与反馈表示已明确改变，不作单因素学习归因或统一省token声明。
当前仍NOT_READY/NOT_AUTHORIZED_TONIGHT：真实backend、mask概率、RNG/KV、准入/
watchdog与完整shared元数据持久化尚缺；下一项只准备这些代码与CPU验证。

04:20附注：[生成核心CPU验证](../generation_backend_cpu_v1/REPORT.md)已通过60控制、
20次参数为空的脚本callable调用，补齐显式mask/logprob/EOS、KV入口、局部generator
与完整shared/截断日志包装器。CUDA未初始化，未实例化Qwen，也未验证实际模型
或GPU分支。仍NOT_READY/NOT_AUTHORIZED_TONIGHT：宿主准入/一次加载/owned进程
watchdog与实际Qwen概率/KV/显存/吞吐门槛仍需具体化，不能直接按旧预算启动GPU。

04:52附注：[CPU监督检查](../pilot_supervision_cpu_v1/REPORT.md)完成45控制，6假worker/
2子孙/1哨兵清理、低/未知准入拒绝、超时pidfd收尾和单次加载门闩通过。04:43的
只读Windows提交余量57.30GiB仅作观测，未授权/启动模型。实际worker和最外层
watchdog组合、Qwen分支与具体额外验证预算仍待完成，本候选继续NOT_READY。

05:31附注：[组合worker](../frozen_pilot_ready_v1/REPORT.md)已一次通过CPU集成，103
控制含来源核对，52脚本生成+4原始score回放、28合成评分，实际tokenizer1次、模型0。
两种REAL拒绝、重复CPU门闩、single callback及owned清理通过。实际Qwen的概率/KV/
能力/显存速度仍未验证，近点质量夹具零差不能外推。新的[实现评审](../frozen_pilot_ready_v1/IMPLEMENTATION_REVIEW.md)
显式另计4回放，完整预算64高层请求/131072输入/28932根forward；非原60生成预算
下的隐藏验证。REAL默认批准false，仍NOT_AUTHORIZED_TONIGHT，不能自动进入GPU/RL。
