# 待审：冻结模型的能力与概率诊断

**准备完成CPU组装检查；NOT_AUTHORIZED_TONIGHT，尚未执行真实模型。**
本文件具体化后续的小型能力/工程探针，不授权恢复失败长训练，不是RL主实验。
已有[报告](REPORT.md)与[冻结清单](REAL_SCOPE.json)可检查。真实授权模板
[AUTHORIZATION_PENDING.json](AUTHORIZATION_PENDING.json)为false，默认worker/controller
拒绝执行。CPU_AUTH不能用于REAL；不能将已有小规模授权或旧GPU批准复制为新批准。

## 研究用途与固定设置

同一缓存Qwen3-1.7B revision70d244cc86ccca08cf5af4e1e306ecf908b1ad5e；NF4、double
quant、BF16、SDPA，模型eval且requires_grad=false，无adapter，无训练。固定seed42、
四support/四query ID与两阶段Executor、父/人工/两子候选文本/选择规则均复用已冻结
方案。支持事实反馈在子提议之前持久化；不暴露gold答案或query给Proposer。
支持选父/人工/候选0/候选1，平局固定该顺序；封存后才query，不按query重选。
GSM8K数据与精确有理数最终答案合同为候选用途，不冒充官方原字符串EM/任务族OOD。

## 完整预算（将回放单独计费）

| 项目 | 硬上限 |
| --- | ---: |
| seed /模型加载 /tokenizer加载 |42 /1 /1 |
| support episode /query episode /合计 |16 /12 /28 |
| Executor生成 /Proposer生成 /合计生成请求 |56 /4 /60 |
| 原始actor序列teacher-forced回放（0新token） |4 |
| 高层请求总计 |64 |
| 生成输入 /回放输入 /合计输入token |122880 /8192 /131072 |
| 新生成token（包括EOS） |28928 |
| 根forward尝试：逐token生成+score回放 |28928+4=28932 |
| 单生成prompt /Executor新token /Proposer新token |2048 /512 /64 |
| 参数更新 /backward /付费API |0 /0 /0 |
| 全局墙钟（含准入、校验和加载） /清理宽限 |1800秒 /10秒 |
| 新工件 /新增模型副本 |128MiB /0 |

以上是原方案的显式预算修订，旧60生成提议原件保留。不得把“生成调用”误称为
逐token forward次数。生成prompt费用与KV增量处理tokens分开记录，回放会重新读
完整prompt及generated[:-1]；固定最多4次，不产生新token、不修改选择。缓存命中
仍记逻辑episode，不补采样，不扩种子/题目/时限。这些上限不是30分钟完成预测。

## 数值与日志

每个Proposer槽位的raw序列含EOS，用独立局部Generator、temperature1、无topk/p
截断；屏蔽控制及padding IDs，float32归一化，保存逐token/序列logprob、原始IDs、
canon映射、prompt IDs、RNG前后哈希/状态与冷KV身份。随后一次整段无梯度回放，
只取末N个logits，按相同mask/targets重新计分。保存逐token与序列差。

回放数值差为**描述性结果，没有事后可调通过阈值，也不作为RL准入**。非有限值、
错误shape/位置/目标mask、请求/账本不一致是硬失败。CPU近点质量夹具的零差不能
替代实际Qwen验证。若将来要用生成概率做PPO，需另行定义和验证训练数值合同。

## 准入、停止与交付

执行前先人工/只读核对当前GPU占用和项目残留进程；可读且无冲突才使用本范围。
此项尚未被CPU夹具验证，不声称自动监督器覆盖所有共享GPU冲突。新鲜Windows
提交余量>=12GiB，型号RTX4060且总显存7–9GiB，缓存字节SHA、软件版本匹配；
无CPU offload或另一模型fallback。旧57.30GiB快照不作当前准入。

controller在准入之前消费run marker，组件marker在任何重导入/加载前消费；原生
缓存校验和两次新鲜内存查询均在1800秒内。运行中内存余量<2GiB、遥测未知、
OOM、源码/版本/权重不符、非有限/位置/mask/费用不一致、持久化失败、预算/时间
上限均STOP_NO_RETRY。四次提议合法少于两次即停止后续推理。默认不改输出上限、
解码、题目、组件或输入表示来挽救失败；不增加新worker或自动恢复训练。

最外层GNU timeout1800+10、内部剩余deadline和直接父退出guard结合；进程信号按
PID/start tick/PGID/SID/nonce复核后通过pidfd发出，不批量pkill/killpg。监督器
原本隐藏CUDA，只有匹配新REAL授权的同PID env exec才暴露device0。CPU授权不会
进入此分支。进程逃逸session、不可中断I/O或Windows互操作挂起不是已证明完全
可处理的情况；清理无法确认必须明确报告，禁止广泛杀进程或关闭用户应用。

保存完整输入/输出/费用/资源/异常日志、小型数值与逐题支持/query结果、能力限制、
终态和MODIFY/STOP建议；同步GitHub，不上传模型缓存或凭据。不产出不存在的效应
显著性/迁移结论。完成也只允许提出后续主实验，不能直接开始多seed RL。
