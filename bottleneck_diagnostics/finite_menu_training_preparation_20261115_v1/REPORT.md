# 最小真实任务RL：有限菜单策略的CPU准备结果

总体PREPARE/MODIFY，未加载模型、未执行GPU操作、未训练、未创建optimizer、未调用付费API。
本轮进展是实际loss核心与数据/访问/预算资产；不是已经可执行的完整训练程序。
初步训练范围见REVIEW.md，当前只作草案，不请求以它恢复训练。

## 已完成的独立CPU检查

1. `cpu_policy_check.py`：32项核心控制，13.908秒，峰值501704KiB（489.945MiB）。
   243个动作/收益情形验证RLOO归一化抵消；1458项energy差分最大误差2.548e-11。
   实际tiny scalar反向3次，完整菜单与已选序列的loss和梯度一致；49参数独立差分
   最大误差3.496e-10。省略EOS和长度平均负对照的梯度偏差分别约0.2094和0.1784，
   均成功检测。无优化器或参数更新；tiny模型不是Qwen。
2. `cpu_contract_check.py`：22项访问/预算控制，0.016秒；固定16组训练日程，支持与
   reward题组内分离；query封存前拒绝、封存后禁止训练、跨phase借预算及部分group
   归一化均拒绝。计数器测试不是实际optimizer step；此处评价episode使用fixture。
3. `prepare_assets_cpu.py`：88.232秒，峰值178840KiB；排除201个历史题ID及规范化
   重复和官方test重复，按问题哈希预留12道官方train题（4support/8query），不看
   答案/收益选题。训练仍为原8道已见support，不声称预训练未见或跨题族迁移。
   六规范ID含EOS长度为[4,6,6]/[4,6,4]；72个合成父反馈prompt探针最大895token。
   该探针不是所有可能模型输出的长度证明；实际input仍必须硬限制，无静默截断。
4. `finalize_preparation_cpu.py`：核对先前来源；将evaluation support/query gold拆成
   独立sidecar，phase reader在终点seal前拒绝打开query gold。预先准备20题Executor
   模板；真实HF tokenizer重建、实际LoRA/Executor隔离和NF4反向尚未检查。

完整实测耗时/RSS/来源及访问事件分别见cpu_execution/RESULTS.json、
CPU_CONTRACT_RESULTS.json、assets/RESULTS.json、CPU_FINALIZATION_RESULTS.json。
四类检查不合并冒充一个REAL worker集成PASS。新文件语法与资产包络检查范围有记录。

## 为何选择这个最小学习接口

两个slot各三操作，策略为“完整规范ID+EOS”的token logprob之和，再跨该slot三选项
softmax；与旧自由生成接口不同，也不等同于答案SFT或新增分类头。两个动作独立采样，
候选在support外的两个reward题上执行。G2 RLOO的advantage之和为0，slot log-normalizer
在loss中精确抵消；最多四条序列可形成同一直接scalar loss。CPU验证了该身份，而不是
宣称旧完整上游VJP夹具通过。两个旧B线失败版本未改动或重试。

Executor继续旧数值fewshot/greedy/strict VALUE接口，adapter必须禁用。拟议pilot先
验证Outcome基线能否学到修改；组件信用比较随后另立完整等预算方案，不预设优越性。

## 草案预算与实际支出

草案：同一1.7B、seed42、最多16组/16次step、232 Executor、212次Proposer
teacher-forced前向、17次参数反向、一次基座/Tokenizer加载、60分钟加最多30秒终止
宽限、512MiB新artifact。每一项费用及停止条件见REVIEW.md。
这不是当前已获准GPU范围，也没有从旧72请求、16请求或六小时授权借用余额。

本轮实际：0 Qwen模型加载、0模型请求、0 GPU、0参数更新、0付费API；只读本地
源语料、tokenizer与旧日志并完成新CPU工作。新的12题仅预留，不已发生模型评价。

## 距离开始训练还缺什么

需要把这些通过的核心连接到REAL worker：真实HF tokenizer对齐；一次NF4/QLoRA
加载与角色切换；全局预算/时限/失败即停；完整worker CPU故障注入；最后才形成
可审核执行scope。首次实际训练loss的同参数重复性gate须在任何step前通过。
全部实现与CPU集成完成后提交具体方案请求审核；本目录目前不具备直接启动资格。
不要求冻结Proposer先胜出，不以旧联合/分项重构误差无条件否决所有直接loss。

source pins在PREPARATION_MANIFEST.json；CPU检查代码与结果来源逐一保存。
AUTHORIZATION_PENDING.json为false。旧权重、模型日志、失败记录及正式讨论Word文档不变。
