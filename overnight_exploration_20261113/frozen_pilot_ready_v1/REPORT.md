# 单次加载 worker 的 CPU 组装检查

**PASS，仅CPU工程夹具。真实Qwen、GPU、能力和训练未执行。**

2026-11-14约05:27完成一次固定检查，90.29秒，无修补重跑。103项控制包含来源与
清单SHA核对，不代表103个独立模型行为试验。CPU模式使用已有Qwen tokenizer、
人工题目/标签及无参数脚本callable，不能当作GSM8K得分或语言模型forward。
最初两种未授权REAL入口、最后一次重复CPU入口均在Torch/Transformers导入前拒绝。

| 项目 | 本次实际 |
| --- | ---: |
| 实际语言模型/权重/GPU加载 |0 |
| CPU tokenizer加载 / fake组件callback |1 /1 |
| 逻辑episode /合成评分 /cache命中 |28 /28 /4 |
| 脚本生成请求 /额外原序列score回放 |52 /4 |
| 脚本逐token调用 /回放调用 /合计 |626 /4 /630 |
| 生成prompt输入 /回放输入 /合计token |5760 /1950 /7710 |
| 新生成token，含EOS |626 |
| 峰值RSS |707.77MiB |
| backward /参数更新 /付费API /宿主内存查询 |0 /0 /0 /0 |
| CUDA初始化 |false |

完整流程保留事实父反馈、两候选各两槽位的配对请求、raw序列含EOS的logprob、
canonical槽位映射、支持集选择封存、query及cache命中。人工设计的两子候选重复，
所以调用数52而非60；不利用省下的调用补采样。人工支持结果父0/4、manual0/4、
两候选各4/4，固定平局顺序选candidate0；人工query中它反而更差，未按query倒选。
这些结果专门验证数据流，**没有学习/能力/泛化含义**。

四次零新token teacher-forced回放都对齐原始生成IDs、位置、mask与EOS，保存逐token
和序列logprob差。夹具最大差为0，但logits人为设为近点质量，float32选中logprob
舍入为0。这是弱数值夹具，只证明此次索引和账本对齐；之前小词表非平凡概率检查
亦不补成真实Qwen精度保证。真实cached decode与整段score replay差异仍须实测，
拟议GPU诊断仅描述差异，不据此放宽旧梯度门槛或准入RL。

单次controller marker在准入前消费，组件marker在Torch/HF导入前消费。scope绑定
源码/依赖SHA、固定输出目录、mode、run ID及完整资源上限。CPU授权kind与REAL
严格区分；真实批准文件仍是approved=false。门闩防误用/重跑，不被宣称为用户
授权来源的安全认证系统。CPU权重文件open与网络被拒绝，CUDA不可见且lazy-init
fatal；虚拟地址8GiB、RSS1536MiB、调用1024、输出工件32MiB、外部240秒限制。
Torch可能加载附带CUDA共享库，这不等同CUDA初始化或模型权重读取。

[只读审计](AUDIT.json)从已存请求、token、终态、185条账本链重新导出全部费用，
无再次importTorch/tokenizer或评分。所有源码与manifest保持冻结。完整日志无损
包[CPU_COMPLETE_LOGS.zip](CPU_COMPLETE_LOGS.zip)共73,570字节、成员SHA逐项核对；
原始约2.54MB文件仍留本地。[RESULTS.json](RESULTS.json)保存全部103控制与摘要。
监督器确认worker退出、无活跃拥有进程；未关闭其他应用、改OS或分页文件。

## 尚不能得出的结论

没有实际Qwen的KV、概率、合法指令率、显存/速度、GSM8K成绩、Harness改进、RL或
迁移证据。REAL加载与CUDA分支只做了源码准备；CPU成功不证明这些分支可运行。
旧六小时实验及优化器CPU失败仍终止，旧权重/日志未覆盖，今夜GPU有效额度仍0。

下一步可审阅[完整预算的实现评审](IMPLEMENTATION_REVIEW.md)。它新增4次回放，
明确为最多60生成+4回放，不沿用旧“60调用”描述隐藏验证费用。任何实际GPU工作
需要新的明确执行范围，并在执行前重新核对环境、占用与内存；当前不启动。
