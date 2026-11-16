# v5 Astra：根据实际警告修复确定性，有限菜单改进能力小试

新授权来自侧聊01a1d340-7fed-7a21-84ca-544dd438c3f7：Astra负责分析实现有界验证，
先最小定位修复，再原G4/seed42预算内训练，失败停止。v4已结束，本版一个新尝试。

证据：v4 real_supervision/worker.log明确提示Flash Attention默认非确定性反向，
要求torch.use_deterministic_algorithms(True,warn_only=False)。v4用warn_only=True。
本版仅在Proposer role的前向及backward启用严格确定性，finally恢复原全局设置。
冻结Executor的eval、adapter禁用、dtype、SDPA和原warn-only设置保留。禁止错误后
自动切backend、改精度或重试；若严格确定性不支持某算子，直接失败。未预先证明根因。

本次不增加教师训练路线，不改reward/解析/采样/优化器/模型；沿用v4完整G4方案：
四IID有放回候选，Ai=Ri−其他三项均值；整数numerator聚合/24，两槽normalizer抵消。
数学与CPU重验。8组/最多8真实更新；232 Executor；最多160评分(硬限212)；gate3+
训练8=最多11反向(硬限17)；一次加载；60分钟+最多30秒终止；512MiB；输出66816、
root67028、fed976128硬限不变。独立gate仍6cache+A1两前向+A2两+A3六，同阈值
relative L2≤.001、cos≥.999999、energy/loss/prob差≤1e-5，任一失败停止后续阶段。
测试系数非任务reward，测试不step，清grad和空optimizer/参数hash门槛保留。

能力目标：同一个H0父配置及support执行反馈，选择两个注册组件，产生可执行有限
配置；评价未见query的修改净收益、救回/回归、成功保留、修改组件数和full/masked
差异。将动作解释为父配置的显式delta，BASE表示该槽保持不变；不改变原策略支持集。
两槽都可修改，并不强制单组件；最多两个槽位，只能研究有限配置选择/编辑。
H0/initial_full/masked/terminal_full/masked五对照保留，各8query。query未用于更新
或选checkpoint。没有未见父Harness，也没有自由文本/code patch，因此对应迁移元
能力必须标缺失。没有新增Astra教师示范、伪因果标签、SFT/偏好训练或外部教师API。

执行前源码冻结。任何失败即终止、不继续消耗余额；保存新旧全部证据与权重、同步
GitHub后报告GO/MODIFY/STOP。改代码、LoRA实际更新和独立收益证据分别列出。
