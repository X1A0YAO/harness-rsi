# 待审：16组有限菜单Outcome-RLOO真实任务学习pilot

本目录实现此前草案的REAL worker与监督器。当前无GPU/训练批准；CPU检查结果与缺失项
以REPORT.md为准。不得用旧72请求、16请求、零更新或六小时批准激活本目录。

## 不变的目标与预算

目标是让同一Qwen3-1.7B/4-bit QLoRA Proposer利用support反馈选择旧三个draft操作与
三个review操作，在不同reward题上得到严格收益。训练8题均为已见开发题；另预留
12道项目记录新题（4support/8query），2个小型评价episode；父配置仅H0，不能证明
新父Harness迁移、广泛能力、S-CLOO优势或论文完成。

seed42；固定16采样组上限，每组两个独立联合动作、同样两个reward题；最多16次
AdamW更新（lr1e-5、betas0.9/0.999、eps1e-8、weight_decay0、clip_norm1）。不做
advantage标准化、PPO多轮、KL/熵奖励或奖励修改。零反馈前置组不更新，首次非零组
必须先过重复反向gate；前4组均无信号即整轮停止。通过gate后的零梯度组保留标准
AdamW step，日志记录历史状态造成的移动，不把它误称当前reward梯度。

固定费用：8训练parent/64训练候选/4评价parent/40外层query，共116新pipeline、
232 Executor请求。六个行为energy/组及所选序列反向、首次重复gate和8个评价策略
上下文合计最多212个Proposer teacher-forced前向，17次参数反向，16次step；
基座/Tokenizer各加载一次。每次输入≤2048，规范操作完成串含EOS≤16token。
Executor仍为原greedy、draft512/review64、strict VALUE；输出最多66816token，
root前向最多67028、实际fed token最多976128。检查点重算计算计入反向成本，不
伪装成免费CUDA工作；root计数不等同于内核调用总数。artifact512MiB。

全轮60分钟包括准入、来源/Tokenizer校验、加载、训练、评价和收尾；内留15秒收尾，
外层最多30秒终止宽限（实现cleanup10秒）。失败不重试、不补组、不换模型/精度/
解析/BASE/超参、不使用剩余预算运行新实验，0付费API。

## 对原草案的实现澄清

1. 有限策略以完整ID+EOS的全词表原始序列logprob为energy，跨slot三个energy归一化。
   不等于旧屏蔽特殊token的自由生成策略。G2优势和为0，两个slot的log-normalizer
   在同一直接scalar loss中精确抵消，至多四条所选序列重算；不依赖旧梯度重构近似。
2. 不调用会cast基座非量化参数的prepare_model_for_kbit_training。冻结原始NF4基座，
   保留其dtype，新增r8/alpha16/dropout0/q/v LoRA FP32，启用非重入checkpoint。
   这不是历史toy原训练精度路径的重放，必须接受首次实际loss gate。
3. Executor每次根前向强制eval且所有LoRA layer禁用；Proposer强制train/dropout0、
   adapter启用。审计原始基座tensor与quant_state前后SHA、dtype/shape/grad flag。
   不增加未登记的Executor parity调用；CPU固定输入fixture检查是结构控制，不伪称
   真实NF4响应重复实验。实际工程隔离证据为每根调用role/flag和基座/量化状态哈希。
4. 所有评价策略均在终点训练封存后产生；initial adapter只从内存恢复，不重新加载
   基座。八个策略上下文选择完成并落盘后，才允许读取外层query gold；不按query
   选配置、超参、训练步数或checkpoint。support与query gold独立sidecar。
5. 训练每组必须先预留完整8次Executor成本，禁止只预留一条pipeline再丢弃尾组。
   parent阶段固定16/8请求，query每策略episode固定8请求，禁止跨phase借用预算。

## 首次实际更新前gate

加载前最新host commit余量≥12GiB，核验GPU实际RTX4060Ti约8GiB、依赖与本地9权重/
Tokenizer文件SHA；无下载/系统资源修改。原CPU通过不等于真实NF4通过。

缓存六个行为energy、归一化概率、参数/context/completion SHA和CPU采样RNG。
每次反向所选energy与缓存abs差≤1e-5。首次信息组同参数/RNG重做所选序列scalar
反向，检查finite、global relative L2≤1e-3、cos≥0.999999；失败0次step停止。
无需旧完整上游VJP/加权margin重构先一致；该独立B线仍未运行。这里不会额外重算
未被选择的菜单序列，不能把缓存替换后的派生概率当完整实测重算分布。

## 保存与结论

完整请求/生成token、6菜单energy/entropy、采样/奖励/advantages、loss、梯度与裁剪、
更新量和AdamW状态/step、根调用、role、显存/host遥测、初始与终点adapter/optimizer、
失败与监督/终止日志保留。不能只报232 Executor而隐藏212次Proposer评分。

五种query策略为H0、initial_full、initial_masked、terminal_full、terminal_masked，
每种8题，重复配置仍付费重跑。报告救回/回归、终点相对初始与H0、full−masked差异、
菜单精确KL/熵和完整费用。工程通过且终点full比initial_full至少多对1题、相对H0
不退步、回归≤1时，才建议另审重复seed/episode；8题不作显著性或充分迁移断言。
不满足则如实MODIFY/STOP，不追加搜索或挑指标。更大矩阵与组件信用比较仍另行审核。

## 本轮CPU范围

stdlib虚拟context驱动真实worker入口与同一实验engine，模拟loader/生成/梯度/
optimizer回调；不加载Qwen、不执行Torch/AdamW、GPU或参数更新。虚拟16步不能计为
实际训练。另测role context、严格预留、过期/授权拒绝、监督器超时清理与收尾。
CPU整套180秒/384MiB，所有故障保留；真实硬件与NF4数值门槛仍待批准执行。
