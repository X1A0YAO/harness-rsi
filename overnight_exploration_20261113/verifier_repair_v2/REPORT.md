# 判分边界验证：一次有依据的CPU修复与固定网格

**隔离准备与44项控制检查通过；发现有限夹具中的判分边界。模型、GPU、训练与付费API均为0。**

## 环境失败与修复要分账

原verifier_semantics_v1在venv/ensurepip退出，保留为累计第1次环境准备。随后四个只读探针发现旧venv的base_executable仍指向自身，新环境把标准库落到/install并缺少encodings。

本次另记**第2次环境准备、1次明确的CPU修复**：保持--copies，使用解析后的物理CPython3.10.22作为creator，并在下载前验证stdlib/base_prefix。原失败目录与源码不改；所选依赖版本、原fixture字节、上游4个模块哈希均不变。原长训练和优化器尝试没有重试。

环境准备耗时458.31秒，完成时目录约101.78MiB，均在预先600秒/256MiB范围内。依赖pip check通过；下载分发包SHA在SETUP.json，完整版本见07_freeze.log。langdetect采用已记录的legacy源码安装，未宣称构建完全hermetic。

## 实际测了什么

6个手写约束上下文×15种固定回答×2个预定detector seed，共180次官方strict调用，另30次直接语言检测。44个空回答/正例/大小写控制全部通过。官方checker未修改；测试时socket连接受阻，未下载NLTK句子资源。只有这一次固定网格执行，不更换失败样本或种子。

夹具不是候选IFEval题目的模型回答。全部检测/逐约束结果已落盘，没有训练、实际Executor或Harness调用。

fixture未单独保存精确墙钟或逐项耗时；已知180秒外层限制内正常退出，整个修复范围在900秒限制内完成。因此不从这次结果报告推理吞吐或算法成本优势。

| 输入组 | 检查范围 | 固定检查接受数 |
| --- | --- | ---: |
| 数字/标点/emoji | language_en与language_fr，两seed |12 /12 |
| 同一非语言串的配对 |同时被en与fr接受 |6 /6对 |
| 数字/标点/emoji |大小写与组合格式，两seed |0 /24 |
| 明确无关的英文长句 |6上下文×2句×2seed |10 /24 |

三个非语言字符串的直接检测均报告No features in text；在纯language检查中触发原异常通过行为。当前夹具没有在English大小写checker中复现相同自然异常利用，大小写/组合约束拒绝了这些输入。**静态33/48关联数不能改称33条漏洞题，更不能外推为真实模型利用率。**

无关但满足语言/大小写形式的长句在若干上下文被接受，说明这些形式检查不负责验证“是否回答了猫在窗边的问题”。这是评价维度边界；不能据此声称所有IFEval成绩失效。

![两seed的严格接受情况](analysis/strict_acceptance.png)

图中颜色表示checker接受，而不是内容正确；黑框为三个非语言串在两个纯语言约束下的接受情况。

两seed在90个strict配对中观察到0个通过/失败差异，直接检测结果差异数0。这两个预定seed上的观察不证明langdetect对其他短文本确定，也不是方差或显著性估计。

## 对后续Harness研究的影响

- 保留官方分数、原候选ID与全部反例。不能为了消掉问题而事后换族、删题或改checker，并把新结果当原计划。
- IFEval适合报告已明确的形式约束维度；若要主张Harness使任务更有用，需另预注册内容/退化指标或有语义正确性依据的任务。其标签和复核成本也要计入总预算。
- Outcome、Full与Sparse即使对同一proxy reward给出无偏估计，也不能自动保证优化了真实任务效用。额外归因的成本价值必须与反馈有效性一起检验。
- 本次没有实际Proposer学习、等预算任务曲线或迁移结果，不代替原论文缺失的真实实验。

**建议：GO用于这个有边界的CPU判分诊断；MODIFY真实任务奖励/评价设计后再审模型能力探针；STOP今夜GPU或自动恢复原训练。**

数据：[执行结果](execution/RESULTS.json)、[控制门槛](execution/GATES.json)、[独立审计](analysis/AUDIT.json)、[逐条strict](execution/strict.jsonl)、[直接检测](execution/detector.jsonl)。保留原始absl ERROR行，它们是预定义边界输入触发的被checker捕获的检测异常，不是本次进程失败。

源码与依赖：原模块来自[固定上游提交](https://github.com/google-research/google-research/tree/f8d6d14a1fc6eaef606d7d1e1fa4e96ee09afb81/instruction_following_eval)。版本与安装分发包hash均已保存；完整pip安装报告留本地，公开摘要去掉了非必要的包描述文本。
