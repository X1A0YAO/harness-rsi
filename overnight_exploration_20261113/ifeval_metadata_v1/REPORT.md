# IFEval 离线元数据、候选划分与判分风险

**PASS_METADATA_ONLY；没有模型或verifier执行。** 已完成有界源文件获取与一次
stdlib JSON/AST检查，不安装依赖、不运行上游模块、不加载模型、不训练。

## 固定来源

官方google-research/google-research提交
`f8d6d14a1fc6eaef606d7d1e1fa4e96ee09afb81`，8个文件共308,885字节。
数据SHA256为 `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`。
获取8次源文件请求，另有2次修订元数据查询，无重试；约8.25秒。
全部字节数/SHA已核对。原始源缓存留本地，不再分发整份数据；复现可用冻结URL
重新取得，见[SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)。

上游[数据](https://github.com/google-research/google-research/blob/f8d6d14a1fc6eaef606d7d1e1fa4e96ee09afb81/instruction_following_eval/data/input_data.jsonl)、
[registry](https://github.com/google-research/google-research/blob/f8d6d14a1fc6eaef606d7d1e1fa4e96ee09afb81/instruction_following_eval/instructions_registry.py)及
[许可证](https://github.com/google-research/google-research/blob/f8d6d14a1fc6eaef606d7d1e1fa4e96ee09afb81/LICENSE)
归Google Research作者；本次仅做静态研究准备。

## 数据可行性

| 检查 | 结果 |
| --- | ---: |
| 原始题目 / 归一化prompt组 |541 /541 |
| 重复组 |0 |
| 数据出现 / registry登记的指令类型 |25 /25 |
| 约束族 |9 |
| 元数据可行子集 |513 |
| 排除题目 |28 |
| 缺失必需参数 / 未知参数 / 显式null参数 |0 /0 /0 |

过滤规则在执行前固定：含URL或元数据要求至少超过200词的题目排除。URL原因2条、
过长原因27条，有1条重合，所以合计28。全部ID/理由见[EXCLUSIONS.json](EXCLUSIONS.json)。
这一子集不等于完整IFEval，也不保证所有题目在512输出token内可完成；尚未做
tokenizer输入长度检查或确认自然语言要求与元数据完全对应。

所有题目/组/族/排除标记见[metadata_index.csv](metadata_index.csv)。未读任何模型
分数，没有据观察效果筛题。静态参数检查不等于checker运行正确或无随机性。

## OOD能隔离什么

原始题目的9个约束族共现图是一个连通分量。若保留全部多约束题并要求每个族只
属于train或test一边，就无法得到非平凡的完全族隔离；删去跨边题或采用其他
定义则需要另行说明。不能从不同prompt ID直接推出未见能力。

本次预先指定的是**单族缺席训练**：OOD题包含被留出的族，但可能也包含熟悉族。

| 留出族 | 可用OOD组 | 不含该族组 | 满足48/128容量 |
| --- | ---: | ---: | --- |
| change_case |81 |432 |是 |
| combination |64 |449 |是 |
| detectable_content |49 |464 |是 |
| detectable_format |148 |365 |是 |
| keywords |142 |371 |是 |
| language |31 |482 |否 |
| length_constraints |106 |407 |是 |
| punctuation |62 |451 |是 |
| startend |62 |451 |是 |

按事前字典序规则选中`change_case`，不是按模型表现选择。候选分配为pilot16、
train64、dev16、IIDquery32、transfer_support16、OODquery32，合计176组；其余
337个可行组保留但未分配。所有组互斥，被留出的族不在前四个集合中。
OOD的48个support/query题里有24个也包含其他熟悉族，故只能描述为单族holdout。
详见[CANDIDATE_SPLITS.json](CANDIDATE_SPLITS.json)。

候选ID已固定用于本次元数据审计，不代表正式实验已获准、整体方案已预注册，
也不保证基座预训练未见过公开题目。没有启动pilot、RL、搜索或迁移评估。

## 发现一个必须先审计的判分边界

固定版本的[instructions.py](https://github.com/google-research/google-research/blob/f8d6d14a1fc6eaef606d7d1e1fa4e96ee09afb81/instruction_following_eval/instructions.py)
中，ResponseLanguageChecker、CapitalLettersEnglishChecker、LowercaseLettersEnglishChecker
在语言检测抛指定异常时返回通过。对应位置为159–164、1417–1422、1449–1454行。
这是静态源码事实，不是本次观察到某个模型答案利用了它。

候选48个OOD support/query题中33个涉及这些checker。尚未安装langdetect或执行
checker，因此不知道真实短输出会以什么概率触发异常，也不声称已测到reward hacking。
静态AST分支和题目关联可由[独立计数文件](STATIC_RISK_COUNTS.json)及其源码复核；
该补充同样没有执行上游checker。
但训练前必须用空白、短串、无关但符合格式的回答以及有效回答检查判分语义和
退化风险。不能悄悄换掉checker或删除这些题来获得更好成绩；保留官方严格分数，
另预注册质量/退化指标及其成本。

同一版本的[instructions_util.py](https://github.com/google-research/google-research/blob/f8d6d14a1fc6eaef606d7d1e1fa4e96ee09afb81/instruction_following_eval/instructions_util.py#L133)
按需加载NLTK英语句子tokenizer资源；依赖清单没有版本固定。资源、随机性、异常
策略与实际判分一致性仍缺验证。此次没有自动下载NLTK资源或变更项目训练环境。

## 决策与复现

**GO：元数据与候选划分准备。MODIFY：先验证checker与退化输出，再审模型能力
探针。STOP：今夜任何GPU、重训练或把本次划分当成迁移实验证据。**

执行日志[acquisition.log](acquisition.log)、[metadata.log](metadata.log)及两个exit_code
均保留，获取与分析均为0。分析源码/计划/输入与输出哈希见[RESULTS.json](RESULTS.json)。
运行脚本拒绝覆盖；复现使用一个干净输出副本，不能在本目录删除结果后重跑。
原获取/分析脚本含当夜启动截止检查。今后复现需一个经授权的新输出副本和新的
运行时限记录；不得在冻结源码里静默删掉时间门槛或覆盖本次工件。
