# GLM Responses最终答案合同v1

标识：glm-responses-final-message-v1；新bridge initialize版本1.1.0。保留原四工具、调用参数和六轮会话协议。

1. 顶层必须为object且status=completed；provider error拒绝，非空incomplete_details或长度截断标志拒绝。
2. output必须为结构化array。type=reasoning另存，不进入answer或下一轮assistant历史。
3. 必须恰好一个type=message、role=assistant、status=completed消息；phase仅接受缺省/null/final/final_answer。
4. 消息content为非空output_text字符串片段，按原顺序无额外分隔符拼接；不trim、不抽数字、不校正内容。
5. 多最终消息、错误role/phase、空答案、未知output类型、非文本content均invalid；refusal为refused；截断/未完成为incomplete。均不能送解析器计正常答错。
6. 顶层output_text只作raw审计，不作任何回退；即使是纯数字，只要缺结构化最终消息也拒绝。与最终消息不同仅记录disagrees，不用答案正确性选择字段。
7. 保留contract_version、state、answer、reasoning、metadata(id/model/usage/provider_status/incomplete_details/finish_reason)及raw_response。provider error文本不直接外露，防回显凭据；HTTP非成功原始body继续省略。
8. MCP外层status仍为running/completed/failed，失败有error与可取得response诊断。answer保持字符串兼容；新客户端必须核验response合同版本与完成状态再取answer。

response存在且state为invalid/incomplete/refused时属于响应合同失败，不能按“网络重试”重采样；格式不合格或答案错也不能重采样。网络错误使用安全error码且response为空，需由运行清单的退避/预算规则决定重试，桥接本身不自动重试。旧run_probe把所有failed粗称TRANSPORT_FAILURE_STOP，保留原脚本不回改；下一轮新驱动必须读取此状态分类。

client-contract.mjs的executorFinalText拒绝旧进程、未完成状态和外层/内层answer不一致，再将确定final文本交给原严格数字解析器。
解释性文本即使含正确数字，仍由原解析器拒绝；本合同仅分离服务端字段，不放宽评分。

一般研究会话仍可返回任意最终文本；仅Executor侧另用数值解析器。会话历史只加入最终assistant文字，reasoning不作为对话内容回传。

## 激活与边界

修复位于本地C:/Users/64313/codex-glm-bridge/server.mjs和responses-contract.mjs；副本保存在本目录。
现存MCP Node进程已缓存旧模块，不能因磁盘改动就声称全部热更新。为避免破坏在用研究会话，没有批量kill或重启现有服务。
新启动的bridge已用注入transport完成CPU集成测试。下一轮必须使用新进程或正常重连后的MCP，并检查initialize.version=1.1.0及返回contract_version；旧进程由客户端合同拒绝。
离线测试已足以覆盖此次字段错误，未做真实接口调用验收。没有数据集扩展、训练或重跑完整对照。

限制仍包括研究评审system、4096输出cap、角色文本化、无原512/64 greedy/seed控制。字段修复不使GLM与原Qwen成为严格同推理预算/同消息角色的比较。
