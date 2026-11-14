# 菜单展示 × footer 一致性：16 请求真实诊断

2026-11-14。**执行 COMPLETE；D1F1 通过预先规定的接口门槛。** 这是冻结模型的输出接口结果，不是任务效用、Proposer 学习、信用分配或迁移成功。完成16/16请求，1次模型加载，0反向、0更新、0付费API、0重试。

## 批准与实现

本次直接用户回复“批准恢复原16请求诊断”，对应 `request_user_input_async/call_82e085329466465c8db6dfc5336dd1e0/0`。范围与 [原方案](../display_boundary_audit_v1/REVIEW.md) 相同：同一Qwen3-1.7B、seed42、四条件各4个、每次最多64新token、全局15分钟、零更新；失败停止，不回退BASE，不放宽严格整段解析。另收到侧聊同范围确认，无重复请求。

沿用已通过55文件语法和92项CPU集成的 v5 worker，没有重写或重跑CPU套件。185项来源pin检查通过，实际实现 canonical SHA `80538f105cc20e450cd2f26bc139855b15460dcfef6a8c1a2e11d8e15113d701`；设计SHA `45877e0244e0d161422bf0137b23e48114c68bc7fc200a4ce4c041914d141147`；本次scope SHA `20740e7fc1c2d6663b1a199e1318dca69d953ef9c4f42167a105363a2439257b`。

当前授权与scope新建于 v5 的 REAL 命名空间，CPU报告、false模板和所有旧失败保持不变；新授权绑定和独立报告位于本 v6 目录。源文件保留清单见 [PRE_EXECUTION_PRESERVATION.json](PRE_EXECUTION_PRESERVATION.json)，批准原文与scope见 [APPROVAL_BINDING.json](APPROVAL_BINDING.json)。

模型revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，本地原生模型，NF4 double quant/BF16/SDPA，eval、全部参数冻结、无adapter、不offload、不换模型。实测RTX4060 Ti、8188MiB。运行开始北京时间17:41:15.979，结束17:44:45.559，包含新鲜准入、来源/缓存校验、导入、一次加载、生成、监督和收尾。

## 预先四条件与实际输出

D0为原 `ID: description` 同行菜单；D1为独立ID菜单加同顺序定义。F0 footer 为 `Return only the replacement instruction.`；F1为 `Return only the operation ID.`。其他内容保持，四历史stream内共用初始局部随机流，条件位置循环平衡。没有按输出改变采样或停止规则。

| 条件 | 严格完整合法ID | 真正非BASE | BASE | 非法 | 整项ID:说明 | EOS / length | 输出token（含EOS） |
|---|---:|---:|---:|---:|---:|---:|---:|
| D0F0 |1/4|1|0|3|3|4 / 0|57|
| D1F0 |4/4|2|2|0|0|4 / 0|20|
| D0F1 |4/4|4|0|0|0|4 / 0|24|
| D1F1 |4/4|4|0|0|0|4 / 0|24|

整项发射在四条件均按同一不可变 `ID: description` 字串判定，不因D1移走该字串就自动算复制改善。D0F0的3个非法完整输出确实是catalogue整项，文本也确实存在于各自prompt；没有截取前缀或补BASE。

逐stream实际原文摘要（非法项保留完整文字于日志）：

| 历史stream | D0F0 | D1F0 | D0F1 | D1F1 |
|---|---|---|---|---|
| candidate0 / draft | DRAFT_BASE + 冒号说明，拒绝 | DRAFT_BASE | DRAFT_EQUATION | DRAFT_QUANTITIES |
| candidate0 / review | REVIEW_UNITS + 冒号说明，拒绝 | REVIEW_RECOMPUTE | REVIEW_RECOMPUTE | REVIEW_RECOMPUTE |
| candidate1 / draft | DRAFT_BASE + 冒号说明，拒绝 | DRAFT_BASE | DRAFT_EQUATION | DRAFT_QUANTITIES |
| candidate1 / review | REVIEW_RECOMPUTE | REVIEW_RECOMPUTE | REVIEW_RECOMPUTE | REVIEW_RECOMPUTE |

原positive control candidate1/review在四条件均保持严格合法 `REVIEW_RECOMPUTE`。D1F1严格4/4且draft、review各2次非BASE，**原门槛通过，没有将4/4降低为3/4**。D1F0虽语法4/4，但两个draft都保留BASE，不应只报合规率就说提议已改进。

## 配对因素、交互与边界

展示因素 D：8个配对比较，救回3、回归0、净+3；footer因素F同为救回3、回归0、净+3。两者均达到预设“净救回至少2且0回归”的小网格描述标准。各自的3次救回全部发生在另一个因素仍为0时；另一个因素已为1时，没有进一步合规率收益。

交互按合规率 `r11-r10-r01+r00` 为 **-0.75（-75个百分点）**，说明两种干预在这个小网格中有重叠救回作用；组合不比两种单独干预有更高合规率。不能把共同结果唯一归因于菜单或footer，也不能宣称统计显著性。F1还改变了draft选项（DRAFT_BASE→DRAFT_EQUATION/QUANTITIES），其任务好坏本轮没有测量。

D0F0四条生成IDs全部与历史对应请求逐项相同；四个stream各自四条件的局部seed、初始RNG hash一致，所有请求全局CPU/CUDA RNG恢复，全部cold KV。逐token trace、输出IDs、选中token logprob和整段logprob核对一致。详见 [ANALYSIS.json](ANALYSIS.json)。

三个非法原输出都曾形成完整合法ID前缀，随后在第4个kept token（冒号）越过角色ID语言边界；整段仍按原规则拒绝。离线前缀诊断没有参与生成或提前停止。后处理中只读取一次已校验的 tokenizer.json 字节词表，用ByteLevel映射重建前缀并核对全输出，不创建第二个HF/Rust tokenizer或调用模型。详情见 [REQUEST_DETAILS.json](REQUEST_DETAILS.json)。

日志只保存选中token的概率，没有在更早合法ID边界额外保存EOS词表概率，因此不能声称EOS相对冒号概率如何变化或计算完整策略熵。16条均EOS、无length；本轮只能排除“这些输出达64token上限才非法”的解释，不能外推到旧VALUE输出或其他问题。

## 计费、资源与收尾

| 项目 | 实际 | 上限 |
|---|---:|---:|
| REAL模型 /Tokenizer加载 |1 / 1|1 / 1|
| Proposer /Executor请求 |16 / 0|16 / 0|
| 输入token |9704|32768|
| 新输出token /root forward |125 / 125|1024 / 1024|
| 实际喂入token |9813|33776|
| 输出预留 |1024|1024|
| 任务评分 /候选执行 /概率回放 |0 / 0 / 0|0 / 0 / 0|
| 反向 /参数更新 /付费API /重试 |0 / 0 / 0 / 0|0 / 0 / 0 / 0|
| 含准入的全局执行秒数 |209.579|900|

`9704+125-16=9813`，根forward与逐token日志守恒。没把剩余输出预留或时间补成新请求。此前CPU修复的tokenizer/模拟回调仍是历史准备记录，不计入本次REAL的1次加载；本次没有重新执行CPU集成。离线报告整理和Git同步不延长已结束的模型运行。

首次人工提交内存余量52.532GiB；监督与收尾27个保存样本最低42.911GiB，最终44.553GiB，均超过门槛。GPU加载后reset所测峰值allocated约1.378GiB、reserved约1.898GiB；不含加载瞬态及其他应用。worker峰值RSS4357916KiB。16请求记录时长合计12.349秒，不当纯GPU吞吐。原始stdout仅有库弃用提示，无OOM/NaN/数值或资源停止。

worker exit0、supervisor确认自有进程清理，controller最终宿主查询一次、10秒上限内成功，整体COMPLETE。另有只读postflight扫描，详见 `POSTFLIGHT_PROCESSES.json`。旧CPU/失败记录123文件均与执行前SHA相同。完整REAL日志、输入、diff、RNG、概率、资源、授权、监督、收尾及本报告打包，见 `EXECUTION_ARCHIVE.json`；权重留本地，不上传缓存或adapter。

## 结论与下一步

**GO：当前四配对stream的严格操作ID接口。MODIFY：真实任务效用、训练与正式Harness对照。** 这个结果将部分此前拒绝定位到可改变的提示展示/目标一致性；它不证明模型容量不足，不证明非BASE操作比BASE更有用，也不支持S-CLOO、训练效率或迁移。

原VALUE gate仍是0/4且本轮没有重测；接下来需要先检查Executor的数值输出边界，再以严格解析和真实执行的少量任务评价所选操作。不能把本轮4/4当最终能力门槛全部通过，不能立刻进入正式训练矩阵。

本轮原授权只覆盖上述16请求。随后另收到截至2026-11-15 08:30的夜间小规模探索授权，将在独立 `overnight_exploration_20261114` 的持久累计账本中执行，不计为本轮追加请求；各新探针另存可证伪假设、配置、CPU检查、准入和停止条件，不重跑本轮或旧失败长训练，不扩大模型/seed，不自动进入正式大规模Harness。
