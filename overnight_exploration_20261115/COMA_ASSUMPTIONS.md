# COMA式信用的前提：能迁移什么，不能跳过什么

原版[COMA §4 Eq4](https://arxiv.org/html/1705.08926v3)使用集中critic，固定其他agent
动作，对当前agent动作按策略边缘化。这里的CPU核验是单步bandit简化，不是对其
完整长时域收敛理论的复现，更不是新的算法首创。

## 共同上下文下的独立槽位

设c为固定父Harness和support执行反馈，pi(a,b|c)=pi_d(a|c)pi_r(b|c)，
score_j=grad_theta log pi_j。边缘化基线
b_d(c,b)=sum_a' pi_d(a'|c) Q(c,a',b)满足E[score_d b_d]=0；review槽同理。
theta可以共享，条件score均值仍为0，故共享参数不破坏此无偏恒等式。

父组件替换R(a,b)-R(parent_d,b)也可提供有效baseline，但parent必须在当前采样前
固定。它不是COMA的策略加权边缘化，也不是删除None；三者成本、方差、语义不同。
这里不授权将非法输出回退BASE。base/parent的选择若用到当前候选分数，须重查独立性。

固定其他组件时若重用生成KV或环境状态，必须证明其中没有残留当前被替换动作的
内容；共同随机数需独立于当前动作。名字叫“counterfactual”不能替代状态/输入检查。

## 顺序生成会改变前提

若pi(a,b|c)=pi_d(a|c)pi_r(b|c,a)，未来b通常与a相关。不能将未来b当作draft
baseline的外生固定条件。精确反例：P(a=1)=1/2，P(b=1|a=0)=1/4、
P(b=1|a=1)=3/4，R=b。真实draft-logit梯度=1/8，但固定未来b、对a做朴素
COMA减法得到R-b=0，梯度被消掉。只依赖过去的baseline保留1/8。

这不证明MultiPrompter完整GAE/PPO方法错误；它只否定把本例的同时动作baseline
直接套到任意顺序生成接口。未来若训练两个slot，必须明确是独立请求还是自回归
第二个slot看到了第一个结果。当前待审有限菜单代码按相同c独立采样，区别已明示。

## critic近似、同批拟合与stop-gradient

原版COMA若以Qhat-Q=epsilon近似完整Q，baseline均值为0并不消除factual Q误差：
bias=E[sum_j score_j epsilon]。误差若与动作score相关，会偏；常数偏移可相消。
相反，使用真实factual R、只用冻结critic预测baseline，在上述独立性条件下仍无偏。
这是不同估计器，不能把两者的偏差/成本混算。critic的全局MSE并非唯一相关指标。

“baseline函数不显式输入当前动作”仍不足够：若用同一当前样本拟合它，输出可通过
拟合数据依赖动作。单Bernoulli例，R=a，拟合常数baseline=a，估计梯度变0而真实
梯度为1/4；独立fold样本baseline可恢复1/4。应冻结到当前batch前或明确cross-fit。

优势/baseline在actor loss中应detach。以b_theta=sigmoid(theta)的另一个例子，
正确ascent=0.25；让baseline参与微分的固定行为分布surrogate得到约0.423287。
CPU中心差分核对这个额外梯度，而非执行Torch/参数训练。

## 共享参数冲突不是估计器偏差

在p=q=1/2、R=a+b/2、两个logit对共享theta导数分别1和−2时，两槽参数贡献为
1/4、−1/4，总梯度为0。它们的独立动作坐标梯度均非零，但共享方向相消。
这只说明局部几何可以遮蔽信用优势，不是模型能力上限或当前Qwen失败根因的证明。
AdamW历史、clip、非线性步长又是另层问题；不能从本CPU恒等式推断真实优化结果。

## 实际CPU核验与费用

Fraction穷举144组二值奖励表/策略，576组固定parent baseline、432组共享参数方向、
288组critic误差检查；全部恒等式成立。顺序反例/同批拟合/stop-gradient另列。
原始结果在coma_assumptions/RESULTS.json，代码coma_assumptions_cpu.py；累计时间
如账本所记，远低于600秒上限。0模型加载/请求、0GPU、0参数更新；没有验证NF4。

critic训练需要配对/真实执行数据和校准费。与
[CHILL-Harness A.4/C.4](https://arxiv.org/html/2607.25825v1)一样必须拆开离线采集与
测试摊销口径。未来结论需同时与真实outcome、便宜factual/parent baseline、固定策略
和同数据蒸馏/偏好学习对照；不能只比昂贵Full与随机Sparse就宣布反事实值得付费。
