# Probe4 draft 内容存在/清空诊断

执行 COMPLETE：8 请求、76 新 token、115.112 秒，1次加载、0更新/重试/付费API。

这是第四且最后一个额外模型探针；不恢复长训练，不增开第五个。

|阶段|条件|严格接受|数值正确|新token|
|---|---|---:|---:|---:|
|A|PRESENT|4/4|3/4|18|
|A|EMPTY|3/4|0/4|58|
|support|PRESENT|0/0|0/0|0|
|support|EMPTY|0/0|0/0|0|
|query|PRESENT|0/0|0/0|0|
|query|EMPTY|0/0|0/0|0|

阶段A新 EMPTY 联合4/4 gate：FAIL；阶段B实际执行：False。

PRESENT生成ID复现前轮；EMPTY只删除原draft内容段，未更改解析器、footer、fewshot和review指令。保留DRAFT空字段与提及draft的原指令。
历史A只测给定旧draft下的条件效应，不能按单次review费用报告完整draft+review流程。新题才实际生成draft并完整计费。

## 逐题结果

|阶段|题ID|PRESENT|EMPTY|奖励差EMPTY−PRESENT|
|---|---|---:|---:|---:|
|A|gsm8k/train/01444|1|0|-1|
|A|gsm8k/train/03992|1|0|-1|
|A|gsm8k/train/02089|0|0|0|
|A|gsm8k/train/02635|1|0|-1|

## 解释边界

以上为同一冻结模型的贪心输出和既有严格数值接口，不是训练曲线、策略期望收益或已学习Proposer。官方train内预先划分的pilot题不等于官方test、任务族OOD或无预训练污染。
若A未过则B全部缺失，不用剩余预算补样；若B已执行，则只按support选择且落盘后才访问query。两条件query全部披露，不按query重选。
删除draft改变工作流依赖，超出原仅修改guidance目录的同一编辑空间；此效果不能直接归因于Full/Sparse-LOO信用机制。
历史梯度数值失配仍未解决，0次反向和更新。缺少跨seed、未见任务族、等总费用学习对照，不能宣称ACL完整结果。

最小已观察commit余量44.692GiB；完整请求、生成ID、strict packet、原gold metric、token trace和遥测保存在real_execution/与real_supervision/。

## CPU修复记录

v1来源封存扫描错误地对保留的历史失败版本重新AST检查，命中了其旧语法错误；未进入CPU集成、未加载模型。v1代码和prepare.log保留。
v2只对新增可执行文件AST检查，旧证据继续哈希封存，97项CPU控制通过。CPU worker模型加载字段为明确标注的假回调，不能计作Qwen执行。
建议结合晨报给出整体MODIFY/STOP结论，而非以执行完成冒充科学gate通过。
