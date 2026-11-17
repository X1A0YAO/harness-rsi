# 权重更新收益的可归因性补充

本补充仅分析已有记录，0新模型/API请求。P1对P0的同期分数差还须检查是否实际选择不同Harness：若配置相同，Executor并不读取Proposer adapter，GLM的新输出差不能归因为权重学习。概率分布变化本身也不保证贪心任务收益变化。

|Executor|相同操作配对数|其中rescue/regression|不同操作配对数|其中rescue/regression|
|---|---:|---|---:|---|
|qwen|0|0/0|0|0/0|
|glm|0|0/0|0|0/0|

|固定控制|Executor|跨轮相同操作配对|rescue/regression|draft文本变化|review文本变化|
|---|---|---:|---|---:|---:|
|BASE|qwen|0|0/0|0|0|
|P0|qwen|0|0/0|0|0|
|BASE|glm|0|0/0|0|0|
|P0|glm|0|0/0|0|0|

固定控制跨轮翻转可提示服务/执行差异；仅两轮、非共享随机数，不冒充完整Executor方差估计。若Qwen同配置也出现输出差，须标为可复现性问题，不能静默当训练提升。

训练中发现同一组、同一动作出现不同二值奖励的组数：0/16。这些组及完整样本在ATTRIBUTION.json保留。全相同动作的score-gradient相消必须跳过更新，即使该组reward受服务噪声而不同；不得用假的区分度推进Adam。

本分析不改变reward、候选选择、步数或checkpoint。有效候选的P0−BASE、本轮更新贡献的同期P1−P0、以及不变Harness的运行波动应分开报告；缺失配对不补采或填零。
