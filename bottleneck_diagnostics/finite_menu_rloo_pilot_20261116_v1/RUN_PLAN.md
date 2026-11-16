# 已授权：单 seed 16 组 Outcome-RLOO 机制小试

授权来源：侧聊 01a1d340-7fed-7a21-84ca-544dd438c3f7 转交的用户指令：
“先通过真实模型的数值检查，再做单 seed、16 步的整体奖励 RL 小试，比较初始
Proposer、固定 BASE 和屏蔽反馈对照。检查失败就停止，不扩大训练、不调用付费 API。”

直接使用已审阅且源文件冻结的 finite_menu_training_worker_20261115_v2；不修改
reward、解析、模型、参数、阈值、数据或旧报告。新增授权单独保存，旧 pending 保留。

seed42；1 次模型/Tokenizer 加载；16 采样组、至多16实际更新；232 Executor 请求、
212 Proposer teacher-forced 前向、17 参数反向；60分钟全轮与30秒终止宽限；
512MiB实验产物。实际请求按既定 phase ledger 记账，不能跨阶段借用。

屏蔽反馈只用于评价，不新增训练：保留同样的两道support题目/ID、父配置及操作菜单，
将 parent_final、strict、correct 三字段同时替换为字面量 [MASKED]。比较initial_full、
initial_masked、terminal_full、terminal_masked与固定H0，各8个query pipeline、16请求。
屏蔽的输入长度可能变化，不能声称只隔离正确性一项或证明反馈训练因果。

训练8道开发题；另4support和8query按既定两个episode隔离。策略选择和终点adapter
封存后才读query gold；不选checkpoint、不调参、不更换题目。不存在第二条16步训练。

真实gate：新鲜Windows commit余量≥12GiB；RTX4060Ti约8GiB及固定依赖/本地文件；
有限且合法的六个菜单energy和绑定缓存概率；所选序列重算energy与缓存差≤1e-5；
首次非零信用的同参数/RNG重复scalar backward：relative L2≤1e-3、cosine≥0.999999、
energy/loss重复差≤1e-5、梯度有限且非零。通过前不step；前4组无信号也停止。
这是直接scalar loss重复gate，不是旧全上游VJP近似重构通过的宣告。

任一CPU/准入/数值/资源/运行检查失败，停止整项，不重试、不临时放宽门槛，不消费
剩余预算另开探针。结果无改善不构成单seed RL不可行结论；不预设组件信用优势。

报告固定greedy配对收益/救回/回归、精确菜单概率/熵/KL与BASE概率、full/masked变化、
训练advantages和梯度/AdamW日志及完整费用。每个query最多测到五种策略选定的配置，
未必覆盖九格，因此仅在完整格可用时给精确策略期望；否则明确缺失，可给已知质量
与未知reward在[0,1]下的上下界，不用greedy替代期望或额外补请求。

完成或失败均停止、保存原始证据和权重、同步GitHub，给GO/MODIFY/STOP建议。
