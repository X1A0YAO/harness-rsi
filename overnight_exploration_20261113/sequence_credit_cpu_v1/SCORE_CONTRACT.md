# 待实现训练合同：raw序列、回退与固定分母

状态：数学/CPU准备，未授权/运行任何新训练；不替代实际Qwen数值验证或原失败门槛。
对应[精确诊断](REPORT.md)，不是新算法、KL/PPO实现通过或模型能力证据。

## 学习对象必须先固定

固定父Harness、support及其事实反馈等公共上下文C，逐槽位独立采样raw序列a_j；
同一模型共享参数允许，第二槽位不能读取第一槽位新采样。每槽位有固定、与参数
无关的合法判断/canonical/回退映射M_j。目标是原无条件raw策略下的

    J(theta|C)=E_raw[R(M_0(a_0), M_1(a_1))].

保持同一父、另一组件、任务与合法配对的Executor噪声，对组件j恢复父槽位得到
b_j。满足独立baseline条件时，delta_j=R-b_j，Full与Sparse为

    u_j=grad_theta sum_{t in sampled decisions} log pi_masked(a_jt|prefix,C,j)
    g_F=(1/G) sum_i sum_j delta_ij*u_ij
    g_S=(1/G) sum_i sum_j 1{J_i=j}/p_ij * delta_ij*u_ij.

G为预先固定的组内候选数，不按本批合法数/token数/cache未命中数变动。参数在
一个估计组内固定，advantage detached。变策略/跨更新平均和预算停止另按已存
[预算边界合同](../budget_stopping_cpu_v1/REPORT.md)审查，不能把固定策略恒等式套
成AdamW/长期学习保证。Shared theta不等于采样相互依赖；随机流与上下文仍须核对。

## 采样、缓存与回放字段

- 原prompt IDs、生成的全部raw IDs、各位置、output mask身份、old-policy修订、
  独立流/RNG、逐token与整段sum logprob、EOS/length终止原因必须保存。
- EOS由模型抽中时计入概率和费用；达到确定性长度上限时不伪造额外EOS/score。
  prompt/padding不作动作；被禁止的控制ID不应生成。合法性失败的普通文本仍有
  原始采样概率，不能用canonical/回退父文本的logprob代换。
- 不以平均token logprob取代整段score。仅凭相同decoded字符串也不能假设raw IDs/
  score相同。canonical代表序列概率不等于诱导有效动作的概率总和。
- teacher-forced验证以原prompt+raw prefix、相同mask/targets/终止规则重新计分，
  保存数值差。实际模型分支的接受标准须预先定义；已有4回放方案只作描述，
  无RL准入。有限精度/缓存差异和随机抽样方差是不同问题。

## 合法性与纳入

每槽位固定回退父，不联合拒绝/重采样。Full中回退组件自己的delta为0时可置零
该分量、保留原固定分母；仍保存其raw轨迹和无效率。另一组件若有效，其信用
不能因同bundle里有无效组件而被丢弃。Outcome信号不能照搬这项零delta性质。

“收集直到K个合法”或“只对通过合法性gate的run统计梯度”都需要重新定义采样/
纳入机制，不能沿用无条件raw策略证明。现有能力pilot低合法性时停止且0更新，
属于工程止损规则；它没有验证将成功run筛入训练的无偏性，也不能复制为训练筛选。

## 与PPO/KL实现的关系

若将来选择组件级sequence ratio，应明确old/new整段masked logprob之差后取exp；
per-token ratio或token平均损失是另一种surrogate，不能当作等价实现。Clip/KL、
多epoch策略漂移、baseline/advantage规范及预算均应单独固定并验证，当前不选择
训练参数或实现新更新。此合同只规定原REINFORCE目标与记录字段，未证明某一种
PPO surrogate更有效，也未证明任何实际QLoRA反向路径正确。
