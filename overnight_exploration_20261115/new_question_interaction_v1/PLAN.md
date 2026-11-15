# 一次有界零更新探针：新8题的draft×review条件效应

执行依据：2026-11-15 22:51侧聊转达用户同意自主有限探索，但不训练；新增模型工作
保守合计上限1加载/64请求/30分钟/0反向更新。不是旧实验重试，也不运行B线GPU。

预注册问题：旧开发题上QUANTITIES draft已正确时，RECOMPUTE review既可救回也可
引入回归。该方向不稳定性是否在项目记录新题中出现？不寻找旧四题正例，不评价
Proposer学习，不训练critic，不把逐题oracle当可部署或跨题复用收益。

数据：固定官方train语料，排除所有项目记录旧题ID/规范化重复、官方test重复及已
预留12题；对余题按SHA256('night-review-interaction-v1|42|'+规范化问题)排序取8题，
token长度≤384的过滤仅依问题。选择完才解析gold。不得按答案/输出换题。
8题在这次执行后转为开发证据，不再作为未见最终测试。

固定4配置：D0R0 BASE/BASE；D0R1 BASE/RECOMPUTE；D1R0 QUANTITIES/BASE；
D1R1 QUANTITIES/RECOMPUTE。指令字符串、系统提示、数值fewshot、严格评分、
greedy、draft512/review64、每请求输入2048均沿用原全网格。每题按索引循环轮换
配置顺序；32条fresh draft+review pipeline，重复draft仍重跑计费。

模型：同一Qwen3-1.7B，原NF4双量化/BF16/SDPA，frozen eval，无任何adapter。
8题×4配置×2调用=64 Executor，0 Proposer；最多18432新token、131072输入token、
18432 root前向、149504 root fed token，新增artifact512MiB。最多加载一次基座及
Tokenizer；30分钟包含准入/本地来源/加载/运行/收尾，内留15秒，最多10秒清理。
0反向、0更新、0付费API。没有余额补题、第五配置、自由文本修改或重试。

CPU先固定源文件/完整日程并检查实际engine、REAL worker入口的stub集成、预算、
错误停止和默认拒绝；加载前新鲜host commit余量≥12GiB，GPU/依赖/本地权重SHA
按原门槛核验。技术/资源/来源/超时失败即停止本次全部新增模型工作，不重新加载。
非法模型输出记实际0奖励，保留文本/finish/token，不放宽解析、不回退BASE。

主要描述量：四配置正确/strict计数，逐题review条件效应与difference-in-differences，
救回/回归是否共存，所有同draft操作的重复生成token是否相同；8题不做显著性或
能力上限断言。若D1R1净增不大或仍有回归，不以单例宣传普适收益；若方向一致，
只作为另批独立检验/改进经验搜集的线索，不自动进入训练。

不根据结果改题、prompt、gold、解析、阈值或继续采样。固定配置跨题复用与按当前
题选择配置是不同策略类；事后最大值必须另列而非声称可部署提升。
