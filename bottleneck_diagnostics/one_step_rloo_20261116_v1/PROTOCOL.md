# 待执行的One-Step归因pilot

本目录创建于2026-11-16任务，收尾时已是2026-11-17，夜间模型截止时间08:00（上海）已过。
**本轮只做CPU准备，不启动模型；以下是未执行协议。** 没有借夜间672请求额度突破最新60任务调用限制。

接口：H0两组件指令，五个局部操作NOOP、DRAFT_QUANTITIES、DRAFT_EQUATION、REVIEW_RECOMPUTE、REVIEW_UNITS。
一次最多改变一个组件。不是自由代码编辑或工具流程能力，也不增加Memory Graph。
state保留task、parent、公开trace/failure字段以便后续多步扩展；隐藏答案仅供独立计分。

原模型Qwen3-1.7B，原4bit量化、LoRA及冻结Executor/严格数字解析/正确率reward。
初始仅seed42，K=2，最多3次更新；所有真实数值gate必须先通过，不以CPU夹具替代。
仅采用新的on-policy group，一次group最多更新一次，完整canonical ID+EOS energy之和；
有限合法菜单policy需显式归一化。Sequential scoring不用padding；批量版本mask包含EOS、排除padding/prompt。
CPU核心记录奖励、优势、old及重算logprob、版本、梯度范数和参数变化；相同奖励跳过step，禁止人工信号。

执行顺序与账本（一次draft+review=1任务，内部2请求，失败也计费）：

|阶段|任务调用上限|内部Executor请求|
|---|---:|---:|
|固定两道support H0反馈|2|4|
|3道固定开发题×Noop/Random/Untrained×3fresh重复|27|54|
|两道预定开发题×zero/one/two-step×每轨迹2执行|12|24|
|若pilot准入，3组K2×1reward题|6|12|
|若训练发生，2独立封存query×4对照|8|16|
|合计|55|110|

保留5任务尝试额度，只作失败/必要检查余量，不按结果补正例或重试。硬限60任务/120内部请求，
180评分、5反向（含首次真实重复性gate2次+3任务）、最多3更新、一次加载、90分钟、512MiB，
且模型阶段不得跨夜间截止。未来恢复须重新审核可用时间，原未运行额度不是无限余额。
如gate需更多调用，先减少训练组数，不能挤掉独立评价或突破反向预算。

数据先按ID/题目哈希固定，不根据本轮reward筛题。pilot可使用现有明确开发题，并记录历史曝光。
确认性query必须选新来源中的未用题，排除旧8题与64题整个预留集合及所有开发/训练使用记录；
CPU读取gold生成sidecar不用于选题。题目、分组、随机patch及所有候选必须GPU前封存。
目前没有生成或封存新数据，因此该协议尚不具备真实worker启动资格。

当前Executor为greedy。不同seed和fresh coldKV重复不构成有效的随机解码样本，结果仅能检验
固定确定性协议的重复性；方差为0不能推广为随机Executor无噪声。改变Executor采样方式会是
另一个因素，不能无说明更改原推理。若需测随机波动，应先另定可比的共同随机数/独立种子协议。

Pilot gate预先规定：至少2/3题出现不同条件的严格正确率差异，且至少1题初始Proposer相对Noop
有正向差异；runnable、strict-valid和correct分开。差异小于重复波动或大部分同分则不训练。
三次重复和三题无法建立稳定性，报告逐题成功数/次数、配对差及区间，不能挑最高一次。
该gate是运行准入启发式，不是显著性标准。通过后还必须出现真实非零任务梯度才step。

Zero/one/two-step探索：两道题固定在pilot前，三条轨迹各有2次任务执行；zero重复H0，one重复
同一个初始局部patch，two第一步同one，第二步可看第一步公开draft/final/format_valid，
用rloo.second_patch固定规则产生第二个局部修改。第二步不看gold、correctness或测试反馈。
不得用两次中事后更好者当输出；只比第2次结果，列出中间结果/总成本。两步多一个决策可能有
额外actor评分，必须计入；如one分配同额评分，应预定为无用额外评分对照并说明浪费，另报实际
部署成本。若不能匹配该成本向量，不能声称纯组合收益；探索不证明局部最优。

如有训练，在新query上比Noop、RandomValid、初始及RLOO终点，固定单一终点，不据测试选步数。
旧GRPO为不同接口/数据/目标时只作历史背景，不能强行同表宣称算法优劣；只有可比来源明确后
才加GRPO对照并从现有60任务额度重分配，不能额外加调用。

停止：内存不足、来源/role/数值失败、时间/任务/token限额、无真实信号立即停，不重试。
保存每次输入输出、patch、seed、收益、优势和全成本。禁止付费或教师API、critic、多seed及扩模型。
