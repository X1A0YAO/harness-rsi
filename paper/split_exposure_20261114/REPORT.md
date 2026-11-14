# 已记录任务暴露与后续评估访问合同

2026-11-14。**PASS：已记录 ID 暴露审计与离线权限合同。真实学习与迁移证据仍缺失。** 不加载模型，不读取新的候选测试题正文或答案，不恢复待审的 16 请求诊断。

## 要解决的论文问题

原预检把一组题称作 `query`，该词表示它在本次流程中不参与 support 选择，不能据名称把它解释成官方测试集或任务族 OOD。已显示给研究者的 pilot 结果可用于接口诊断，却不能反复调参后仍作为新方案的封闭最终测试。后续学习与转移实验必须把“角色/阶段名”落实到真实任务 ID，而不是让调用者改一个 `phase` 字符串获得权限。

## 已记录的实际暴露

只读三次冻结模型探针的生成请求与 worker/flow 记录，不解码输入 token，不读取 corpus `sources/`，不调用任何 scorer。冻结候选清单 SHA256 为 `06c038d25416cfeb596f2f69013a601d9731a6862ee6cbbda4b70ac535079a19`；ID/组 hash 均保持原样，未重新划分或挑题。

| 冻结候选池 | ID 数 | 出现在三次探针生成请求元数据中的不同 ID |
|---|---:|---:|
| pilot（官方 train） | 16 | 8 |
| train（官方 train） | 64 | 0 |
| dev（官方 train） | 16 | 0 |
| transfer_support（官方 train） | 16 | 0 |
| iid_query（官方 test） | 32 | 0 |
| transfer_query（官方 test） | 32 | 0 |
| 总计 | 176 | 8 |

76 次历史生成请求包含 56 次 Executor 和 20 次 Proposer。Executor 元数据合计覆盖 pilot 的 8 个 ID，Proposer 元数据始终只覆盖最初 4 个 support ID。初始探针的 4 次概率回放对应已有 Proposer 请求，不增加任务 ID。对应 inventory 见 [INVENTORY.json.gz](INVENTORY.json.gz)，[RESULTS.json](RESULTS.json) 与 [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json) 给出来源和计数。

因此，**历史 pilot query 的 4 个 ID 都来自官方 train**；候选官方 test 的 64 个 ID 没有出现在所审查的真实生成请求元数据中。这不是证明模型从未见过那些公开题目：不覆盖预训练污染、人的已有知识、未记录的其他项目或任意编码提示文本。也不把 metadata 里没有某个 ID 等同于信息论隔离。现有全 corpus 的早期 CPU gold 检查不属于本轮模型任务暴露，也不证明盲测。

## 真实 ID 驱动的参考访问合同

[access_contract.py](access_contract.py) 是用于未来 runner 评审的离线参考，不是本次 GPU runner 的改动，也不是运行授权。它固定读取原清单的真实 ID 映射；拒绝未知 ID、角色、目的及不属于该目的的 ID。仅返回审计元数据，不返回题目、gold、分数、模型或训练权限。

| 目的 | 固定 ID 范围 | Proposer | Executor |
|---|---|---|---|
| pilot_feedback | pilot 最初 4 个 ID | 可 | 可 |
| pilot_query | pilot 随后 4 个 ID | 拒绝 | 可 |
| train_feedback | train 64 | 可 | 可 |
| dev_selection | dev 16 | 拒绝 | 可 |
| transfer_support | transfer_support 16 | 可 | 可 |
| iid_sealed | iid_query 32 | 拒绝 | 可 |
| transfer_sealed | transfer_query 32 | 拒绝 | 可 |

其余 8 个 pilot ID 默认拒绝，未把未用余额转成额外请求。pilot 池保留为开发用途；将来若需使用其余 ID，另行明确目的和预算。候选 train/dev/transfer 清单只是后续设计，不因存在允许项就表示相应训练或评分获得批准。

全量角色×目的×176 ID 共 **2464 个离线决策**：252 个允许、2212 个拒绝。6 个额外边界检查均拒绝，包括：Proposer 访问 sealed query、把官方 test ID 冒充 train_feedback、把历史 pilot query 冒充 pilot_feedback、伪造未知 ID、未知角色和拼错目的。全矩阵见 [ACCESS_MATRIX.json.gz](ACCESS_MATRIX.json.gz)。历史请求也逐个通过其对应的真实 ID/角色目的校验。

参考 API 不是操作系统沙箱：受信调用者可伪造角色、绕过 API 或直接读取数据文件。它不能独立证明 arbitrary prompt-content、CF 标签、selector、optimizer、缓存、日志反馈或跨进程安全隔离。真正接入新训练 runner 时仍须验证：只将 factual support 反馈传给 Proposer；开发选择不冒充梯度反馈；评估 query 不回流父选择、超参或早停；访问检查先于缓存命中；独立槽位与预算合同保持有效。本轮未修改旧 runner，也未把本参考检查当成完整训练隔离证明。

## 对下一阶段的约束

1. pilot 的现有 8 个已查看结果只作开发/诊断证据。不能用当前 4 题 query 反复改提示，再把最好结果当未见测试收益。
2. 后续可审查使用既有 train/dev/transfer 与 64 个候选官方 test ID 的方案，但必须冻结用途、父 Harness、总预算和访问图后申请正式规模。不能在看各臂分数后重新分池。
3. 同分布题目留出与未见初始 Harness 改进效率分开；GSM8K 官方 test 或 `transfer_query` 这个名字都不能补出任务族 OOD。跨分布/任务族仍需另一项预注册任务来源及真实结果。
4. pending 菜单×footer 16 请求仍只对应既有 4 个 support 的接口问题，不接入任何新候选测试池；仍等待用户审核，不加载模型或训练。

这些要求服务于原研究目标：公平比较组件信用的信息收益与费用，并检验学到的改进能力，而不是靠复用开发题或选择最有利定义获得正结果。

## 复现、边界与保存

单次标准库审计通过，程序内约 **0.135 秒**，外部 60 秒加 5 秒终止宽限；新模型/tokenizer/GPU/评分/更新/付费 API 均 **0**。原始 stdout 在 [audit.log](audit.log)，来源执行前后 SHA256 一致。本轮没有打开 corpus 题目/答案文件，守卫禁止 `sources/`、模型权重、模型/tokenizer 导入、子进程及网络。

全部输入清单、逐请求 inventory、决策矩阵、源码、原始日志、修改前稿件和审计报告保存于 `COMPLETE_ACCESS_AUDIT.zip`，成员 SHA256 与解压验证见 `EXECUTION_ARCHIVE.json`。gzip 与原始 JSON 解压 SHA 相同；不以压缩步骤重新评分或增加测试。稿件只新增证据范围和访问局限，不改旧 toy 数学、排名或历史实验。

**结论：GO 离线数据访问准备；模型 gate 等待审核；MODIFY 整体研究，论文仍未完成。**
