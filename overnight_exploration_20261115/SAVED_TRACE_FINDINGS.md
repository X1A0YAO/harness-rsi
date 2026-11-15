# 旧全网格的四类情形：事实与推断分开

只读原4题×9配置的36条实测pipeline，未重新生成或评分。逐条draft/review文本、
token IDs、finish、strict原因、receipt和来源SHA在saved_trace_analysis。
这4题以及前轮24题均已见开发数据，不作新的最终测试。

## 全配置成功与全配置失败

Sara身高题01330：9/9 correct和strict；三种draft都得到45。该小菜单上奖励全同，
不能说明组件信用更有效或已经学会迁移。它也不是所有可能Harness的能力测验。

Soup题01438：9/9失败。原问题是做汤后第四天，gold5。BASE/QUANTITIES把制作日
标Day1，只做三次减半到10；EQUATION将80误作第四天已知量，反求初始640。
这些是可见文字中的索引/题意错误，不据此断言模型内部因果机制或容量不足。
当前三种draft均没有显示正确解；继续在这四题上搜正例没有可迁移证明价值。

## QUANTITIES+RECOMPUTE的救回与回归

|题|D0R0|D1R0|D0R1|D1R1|固定D1时的review效应|
|---|---:|---:|---:|---:|---:|
|03497 Emma/Fernando|60✓|60✓|60✓|40错|−1|
|03610 law-firm party|42错|4错|21错|1✓|+1|

关键证据：两题各自的D1R0/D1R1 draft生成token完全相同；两份QUANTITIES draft
都已写出正确计算。Emma draft明确写20+40=60，RECOMPUTE review却只输出40；
party draft明确写Mary22、其余21、差1，BASE review输出4、RECOMPUTE输出1。
因此Emma回归不能解释为draft先算错；party救回也不等于review独立从错误draft纠错。
该固定review修改的作用依题/中间轨迹而异，两个效应相抵，均值没有改善。

同时，BASE party draft误把全所43当作“其余”，这与QUANTITIES改善中间表达一致；
但它不是“QUANTITIES alone提高最终收益”的证据：D1R0仍错。两个组件存在条件效应，
不是可叠加独立收益。review没有可见推理链；注意力、内部读出和产生40/4的唯一原因
未记录，不能由最终数字反推。正确/错误review都可能面对`#### <number>`占位符，
没有专门干预，不能把它认定为方向翻转的唯一原因。

## 非法输出

唯一非法final为Soup D2R2：`80 × 8 = 640`，EOS结束、11token，原strict拒绝原因为
NON_ASCII_OR_CONTROL。它同时不是单一数值串，但不得更换解析顺序来重记原因、
截取640或回退BASE。640本来也不是gold5，放宽格式不会使这个观测成为正确策略。

## 可复用Harness与逐题router是不同目标

给同一批query只选一套固定配置，最好2/4；按每题gold选择的事后oracle为3/4。
后者依赖当前题结果，并不是前者可部署收益或已经学会的策略。支持集反馈到新query
的一次可复用修改，与看当前question/draft再选review的router，需要不同的输入合同和
评价。不能因为router更容易利用这两个反例，就把论文目标悄悄替换。

已有经验审计的22个正标签也仅来自两题；给弱parent修复或只学常数BASE即可得到
部分描述性提升。它不是22个独立成功任务或合格偏好训练集，成功与回归必须一起保留。
