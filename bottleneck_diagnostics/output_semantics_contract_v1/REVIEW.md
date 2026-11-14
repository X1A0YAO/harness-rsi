# 待审：固定数值输出与受限提议ID的最小零更新诊断

**本次仅完成CPU验证，下一模型运行未批准。** 目的为测试同一1.7B是否能遵守两种
更简单且可严格检查的输出接口；不开始RL、真实Harness主对照或迁移实验。

[CPU报告](CPU_REPORT.md)显示：数值/角色/受限ID合同可检查，但自由文本筛查在手写
压力样本误放3条错误策略，不能用于自动质量准入。方案因此保留自由文本为对照，
把受限ID视作一个明确改变动作空间的新接口，而非宣称语义能力已修复。

闭集分支仅作接口正对照；即使成功，也不替代原自由生成Harness的能力验证。

## 固定对照

| 轴 | 两臂 | 固定设置 | 请求 |
| --- | --- | --- | ---: |
| A | F0原完整格式 / VALUE只输出数值，CPU严格序列化 | 原4道support、历史draft IDs、parent review、greedy | 4×2=8 |
| B | FREE_TEXT原P1删句提示 / OP_ID按slot选择固定操作ID | 历史反馈、ACTOR_SYSTEM、两个候选两个slot、相同局部随机流 | 4×2=8 |

A每题F0后VALUE；B每个旧stream先FREE_TEXT后OP_ID。全部16条输入在加载前封存，
B不使用A新结果。没有新draft、query、新反馈、子候选任务评价或选择；不补采样。
F0和FREE_TEXT的prompt IDs来自已验证历史对照，变体只替换末尾输出规则或用户HEADER。
系统角色、历史数据段和其他输入IDs保持不变；[差分](PENDING_PROMPT_DIFFS.json)已保存。

**两臂统一最多64新token**，不同于上一轮review最多512token，不能拿旧512预算臂当
本轮并行等预算对照。原4个F0已观察EOS最多56token，但本轮仍重新测量，不假定必然重现。

VALUE规则已固定为：

```text
Return only the computed numerical value as an ASCII integer, decimal, or fraction. Do not output explanation, labels, units, hash signs, or placeholders.
```

其整个raw payload由EXECUTOR_VALUE解析，不抽取正文数字；拒绝则无序列化答案、该题
计为不正确；接受后CPU写`#### 规范数值`，交给旧精确有理数判分。分别记录raw接受率、
有条件格式合法率、拒绝率、无条件正确率；不能只报程序生成的100%合法格式。

OP_ID每个slot提供3项，含BASE和2个固定数学指导语。模型仍按temperature1、无
top-k/p截断采样，**不做语法约束解码或强制选择有效ID**；之后才严格检查完整ID/
slot并查表。原自由文本走REJECT/REVIEW/CANDIDATE筛查，CANDIDATE不算质量通过。
两个新候选都不执行，表内操作的效用仍未知。

## 预算

| 项目 | 上限 |
| --- | ---: |
| 模型 /REAL Tokenizer加载 /seed | 1 / 1 /仅42 |
| review /Proposer /真实模型请求总计 | 8 / 8 / 16 |
| teacher-forced回放 /CPU任务评分 | 0 / 8 |
| 单prompt /每次新生成token（包括EOS） | 2048 / 64 |
| 输入 /输出 /根forward尝试 | 32768 / 1024 / 1024 |
| 根forward实际喂入token上界 | 33776=32768+1024−16 |
| backward /参数更新 /付费API /新增模型副本 | 0 / 0 / 0 / 0 |
| 全局墙钟（含准入、校验、导入、加载、收尾） | 900秒 |
| 总墙钟内收尾预留 /终止清理宽限 | 15秒 /最多10秒 |
| 新工件 /重试 | 64MiB / 0 |

保持缓存Qwen3-1.7B revision70d244cc86ccca08cf5af4e1e306ecf908b1ad5e、NF4 double
quant/BF16/SDPA、eval/无adapter、RTX4060 Ti 8GiB，不CPU offload、不换模型或精度。
本次CPU准备使用了一次Rust Tokenizer，未加载模型；未来REAL另最多一次Tokenizer，
不把准备与执行混计。15分钟是硬停止上限，不是完成预测。

CPU已构造[完整16条待审请求](PENDING_REQUESTS.json)：最大603token、合计6746token；
canonical JSON SHA为`27ad5083163ee0dda5d6e63db6e4fb9ab68253ca5534a56b56284b37653220ef`。
[待审scope](PENDING_SCOPE.json)绑定合同、目录、输入及CPU结果，授权仍false。

## 判断标准：与执行失败分开

以下阈值是4题/4draw的工程筛查，不作显著性、学习或效用证明：

1. A：VALUE raw至少3/4可解析，无条件数值正确数不低于本轮F0，且原正确题02635
   仍正确。接受但数值错误算失败，不因CPU序列化合法而通过任务。
2. B：4/4 OP_ID完整、角色兼容；两个slot各至少出现一次非BASE选择。全选BASE
   只表明可能遵守接口，不支持提议有改进空间。自由文本的triage分布完整披露，
   不把启发式CANDIDATE记成“有效策略”；OP_ID合规也不等于有用。
3. 若A/B均满足，只建议**提交下一项受限操作效用小对照方案**，不自动开始运行。
   任一未满足则MODIFY/STOP该接口路线，保留负结果，不增加样本直到过关。
4. raw非法数值、未知/错误slot ID、重复文本、BASE、格式/语义无效及length结束都是
   预注册测量结果，不重采样、不默认换BASE，仍完成固定16请求，除非触发工程停止。

## 工程停止与必须日志

- 来源/版本/缓存SHA、准备输入、干预范围、配对stream或权限检查失败即STOP。
- 新鲜提交内存余量至少12GiB，GPU身份/占用可核对且没有重复worker才加载；运行
  余量低于2GiB、宿主遥测未知/超时、OOM、非有限logits/概率、mask/位置/计费不一致、
  持久化失败、预算或deadline触顶，立即STOP_NO_RETRY，保存部分结果。
- 解析器接受后若违反旧metric的数值往返不变量，或opcode渲染改变不可变表，即属
  工程失败；模型本身返回非法payload只是测量失败，两者不能混记。
- 收尾复用已验证修复：本地检查不触发宿主查询；最终查询最多10秒，不足窗口则
  停止，worker在总deadline−15秒前结束。清理宽限只终止自有进程，不延长推理。

日志包括全局/worker deadline、授权及所有SHA、完整prompt文本与IDs及片段差分、
旧draft/反馈身份、arm/slot/stream/RNG前后状态、raw输出/逐token概率、解析原因/
CPU渲染结果/所选操作及catalogue哈希、旧metric结果、每请求计时、账本、资源、异常
与清理及controller终态。**同时保存完整prompt文字和IDs**，避免再缺动态复制审计。

新REAL worker和账本集成尚未实现。若用户批准执行，先完成接口/角色隔离、无默认
答案、无自动重采样和资源账本的CPU集成，再把批准与最终实现SHA绑定；预算/干预
若改变则先重新审阅。当前无worker入口、无模型/GPU作业，等待用户审核。
