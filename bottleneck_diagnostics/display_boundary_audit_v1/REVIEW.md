# 待审：OP_ID菜单展示×末尾目标一致性的最小完整因子诊断

**未授权、未运行模型。** 先解决新发现的提示混杂，再评价接口能力，不启动真实
Harness/RL主对照。[CPU诊断](REPORT.md)证明当前坏前缀不能靠追加字符修复，但不能
从旧日志区分菜单展示与footer目标的因果效果。

## 两个预先固定的因素

| 因素 | 0：现有输入 | 1：唯一预定义替换 |
| --- | --- | --- |
| D：展示布局 | 三行`ID: description` | 独立ID列表，随后按相同顺序列出相同定义 |
| F：末尾目标 | `Return only the replacement instruction.` | `Return only the operation ID.` |

D1的完整形式：

```text
ALLOWED OPERATION IDS:
<同一slot的三个ID，顺序不变>
OPERATION MEANINGS IN THE SAME ORDER:
<同一三条指导语，顺序不变>
PARENT DRAFT:
```

占位说明只存在本文件中；待审请求已使用真实不可变ID和文本。D1改变的是一个明确
的布局bundle（包括分节文字），不是只删除一个冒号，因此即使有效也不能归为
“冒号字符唯一导致复制”。F1只改末尾目标名词，不新增few-shot例子、停止串或强制EOS。
ACTOR_SYSTEM、HEADER其他文字、问题/反馈token段、CATALOGUE、slot及采样政策保持。

4个条件为D0F0、D1F0、D0F1、D1F1。每个条件使用旧candidate0/1×draft/review的
全部4个stream，保留此前唯一合规的candidate1/review作为positive control。
**16请求是保留四个旧stream且估计两因素交互的最小完整网格**；不删成功/失败stream
凑成更小样本，也不增加重复。按stream分块，条件顺序循环轮换，使每个条件在四个
位置各出现一次。每个stream的四条件使用相同局部Generator初态、冷KV、temperature1，
不top-k/p截断。单seed42，无新反馈或query。

D0F0的输入IDs必须精确等于历史OP_ID；D1/F1只分别替换首个静态菜单片段和可逆
token对齐footer片段，二者之间的历史反馈IDs完全不变。CPU已验证这些输入隔离、
条件顺序及预算，见[PENDING_PROMPT_DIFFS.json](PENDING_PROMPT_DIFFS.json)。

## 预算

| 项目 | 上限 |
| --- | ---: |
| 基座 /REAL Tokenizer加载 /seed | 1 / 1 /仅42 |
| Proposer /Executor /模型请求总计 | 16 / 0 / 16 |
| 单prompt /每次新生成token（含EOS） | 2048 / 64 |
| 输入 /输出 /根forward尝试 | 32768 / 1024 / 1024 |
| 根forward实际喂入token上界 | 33776 |
| CPU任务评分 /概率回放 /候选执行 | 0 / 0 / 0 |
| backward /参数更新 /付费API /新模型副本 | 0 / 0 / 0 / 0 |
| 全局墙钟（含准入、校验、加载及收尾） | 900秒 |
| 总墙钟内收尾预留 /终止清理宽限 | 15秒 /最多10秒 |
| 新工件 /重试 | 64MiB / 0 |

同一Qwen3-1.7B revision70d244cc86ccca08cf5af4e1e306ecf908b1ad5e、NF4 double quant/
BF16/SDPA、eval/无adapter、现有RTX4060 Ti 8GiB，不换精度/模型或CPU offload。
当前CPU准备仅加载1次Rust Tokenizer；未来REAL另最多一次，分开记账。

16条实际待审输入已封存于[PENDING_REQUESTS.json](PENDING_REQUESTS.json)，最长614
token、合计9704token，canonical JSON SHA
`e658f021f7e684a472eef9f389153ceaace4df3e29c283b5864b04d9cbd227d2`。
15分钟是停止上限，不是完成预测；不把未耗额度补成新请求。

## 判断标准

1. 主指标：每条件严格、完整、角色匹配的ID数/4。解析器逐字沿用，不剥冒号说明，
   不把曾合法的前缀当实际输出，不用BASE填无效请求。BASE只在模型确实输出完整
   合法BASE ID时算该操作，仍不算改进。
2. D1F1接口门槛保持**4/4严格合规、每个slot至少一次真实非BASE选择**，不能把旧
   4/4门槛放宽成3/4。保留positive control的结果逐条披露。通过只支持提出下一项
   有限效用测试方案，不授权运行，也不修复本轮没有重测的VALUE门槛。
3. 展示/目标因素分别做8个配对比较（4stream×另一个因素的2水平）：至少净救回
   2例且无回归，才给出该因素在本小网格支持改善的描述；不足则只报计数、保持
   不确定。该阈值是工程筛查，不是显著性检验。
4. 同时报分层差值与交互：若只组合条件有效，不能把全部变化唯一归给D或F。
   四条件都差也不能推出模型普遍没有能力。报告所有BASE、非法ID与length结果，
   不挑最好的条件/stream扩大结论。
5. 辅助指标：完整catalogue整项发射率、合法ID前缀后越界率、首个不可逆token、
   EOS/length及费用。整项发射按同一不可变`ID:说明`字串定义，**不因D1把该字串
   从prompt移走就自动把复制率记成改善**。是否恰在prompt中另作描述。

## 停止条件与执行前置

- 原解析器、catalogue、来源/缓存/版本、D0F0复现、干预范围、paired stream或
  账本检查失败即STOP；不得按结果改prompt、放宽协议或重采样。
- 新鲜提交余量至少12GiB，GPU身份/占用可核对且无重复worker才加载；运行余量
  低于2GiB、遥测未知/超时、OOM、非有限logits/概率、mask/位置/计费错误、持久化
  失败、资源/时间超限即STOP_NO_RETRY，保存部分结果。
- 最终宿主查询最多10秒，不足窗口即停；15秒收尾在总预算内部。清理宽限只
  终止已拥有的进程。不能扩大cap、prefix截取、遇冒号停、强制EOS或语法约束来保合规。
- 非法raw、BASE、复制、越界和length是测量结果，仍完成固定16请求；技术失败才
  中止。输出prefix分析只用于报告，不成为新的runtime停止/接受规则。

保存完整prompt文字/IDs、分段差分、来源/授权SHA、角色与条件、stream/RNG状态、
逐token概率、prefix诊断、实际raw/完整解析原因/选中操作、token/墙钟/内存与显存、
异常、清理和controller终态。若EOS词表概率未额外记录则继续明确缺失，不推测。

当前仅CPU诊断和输入构造，新REAL worker/账本未实现、授权false。若用户批准执行，
先完成all-Proposer四条件worker及CPU集成，再绑定批准与最终实现SHA；改变已批准
预算或干预则重新审阅。不恢复旧失败训练，不自动进入下一阶段，等待用户审核。
