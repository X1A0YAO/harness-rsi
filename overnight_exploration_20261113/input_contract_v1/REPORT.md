# 真实任务输入合同：一次仅tokenizer的CPU检查

**PASS：176个既有候选ID全部保留，541项控制通过。没有模型权重加载、GPU、前向/反向、判分或参数更新。**

目的不是再验证四状态toy，而是检查未来语言任务的真实tokenizer、两阶段输入长度、
删除恢复与组件独立接口。只用现有缓存加载一次tokenizer；无下载、安装或重试。
worker及launcher均exit0，耗时60.40秒（120秒上限），
进程峰值RSS约184.64MiB，地址空间上限2GiB。

## 实际检查

- 固定Qwen tokenizer三资产SHA、现有IFEval数据SHA与候选划分SHA，前后均一致。
- 全176任务，父/单槽位替换/联合替换四种Harness；每种一条draft输入和两条固定
  512-token ASCII第一稿对应的review输入，共2112个夹具输入。
- 另有352项父槽位恢复检查；每项重建输入并与父槽位对应输入的完整IDs比较。
- draft只读任务和draft槽位；改review槽位时draft输入hash不变。
- 两个Proposer上下文只接受任务、同一不可变父Harness与目标槽位名。API没有另一个
  已采样子组件参数。这是静态数据依赖证据，**不是实际采样随机流独立性的证明**。
- 空串、超64-token串及chat控制符在每个槽位独立回退至父文本；没有联合拒绝重采样。
  未来训练仍须保存原采样序列/终止token/mask/完整logprob；本次未实现训练器。

## 输入上界与数据保留

上界按固定模板分段token数+槽位最大64+review第一稿最大512相加，未根据模型成绩
筛题，未换任务ID或改变约束。所有候选任务的完整输入上界最大839，
Proposer实际固定上下文最大331，均低于原2048输入限制。

| split | 任务数 | 最大任务token | draft输入上界 | review输入上界 | 最大Proposer输入 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev | 16 | 103 | 205 | 728 | 220 |
| iid_query | 32 | 76 | 178 | 701 | 193 |
| ood_query | 32 | 214 | 316 | 839 | 331 |
| pilot | 16 | 70 | 172 | 695 | 187 |
| train | 64 | 97 | 199 | 722 | 214 |
| transfer_support | 16 | 69 | 171 | 694 | 186 |

这是**输入长度**结论，不保证512个输出token能完成全部自然语言内容/篇幅要求。
OOD prompt文本仅用于冻结数据的静态长度/模板检查，没有模型输出、奖励或响应反馈。

## 一个不能隐藏的表示区别

“先生成512tokens→解码文本→完整review重新分词”并不由数字512自动给出严格上界。
候选实现将真实chat模板的固定片段分词，插入独立canonical槽位IDs与保留的第一稿
生成IDs，再拼成review输入。如此长度可加，第一稿不会因文本重新分词而暗中变长。
任务和完整渲染文本的解码一致性在全部夹具中通过。

但在2112个固定输入中，1408个的IDs与完整文本
canonical重分词不同；这来自预先固定的重复ASCII长稿和分段边界，**不是模型输出的
发生率估计**。相同解码文本也可能是不同模型输入，不能宣称行为、概率或质量等价。
以`hello`单独分词和分片分词构造的控制也展示同文不同IDs；输入cache必须绑定完整
实际IDs、renderer修订和Executor身份。原哈希缓存审计不是这个真实renderer的性能证据。

候选renderer另存版本，不替换任何旧实验。若以后选择canonical重分词路径，必须
另证相应长度包络并明确费用；不能把本次839上界搬过去，也不能用联合超长筛选
悄悄改变组件分布。若采用分段路径，需固定该输入表示，并在能力探针中检验效果。

## 保护、复现与缺口

`USE_TORCH/USE_TF/USE_FLAX=0`，执行末核对三框架不在sys.modules；仅调用
AutoTokenizer。加载前屏蔽socket连接/DNS，Python open审计拒绝权重/checkpoint后缀。
这些是Python层防误用措施，不是OS沙箱或对原生扩展所有系统调用的证明。源码无模型
实例/GPU接口；本次所有模型/forward/backward/判分/更新/付费API计数均0。

实际包版本：transformers 4.57.1、tokenizers 0.22.2、
jinja2 3.1.6。资产/依赖/冻结源码/数据/划分hash保存在RESULTS.json与
PREPARED.json。AUDIT.json只读核对原进度行、全部ID、计数与源码，未再次加载tokenizer。

尚缺真实generation输出处理、EOS/控制token终止与计费、adapter隔离、RNG/完整score
保存、物理KV/缓存一致性、任务语义效用、模型能力、RL与迁移。这里没有最终真实
Harness runner，也没有训练收益或论文完成结果。IFEval形式约束与内容有用性缺口
仍需在下一项模型实验前明确，不能靠长度检查通过替代。

**GO：这个候选输入合同的离线准备。MODIFY：冻结输入表示、生成终止规则和有成本的
任务效用后再审能力探针。STOP：今夜模型/GPU/训练及所有已失败实验的自动恢复。**

完整文件：[计划](PLAN.md)、[实现](render.py)、[逐任务进度](progress.jsonl)、
[结果及全部控制](RESULTS.json)、[原始日志](cpu.log)、[独立审计](AUDIT.json)。
