# 核心 RL 算法：PPO / GRPO / DPO —— 对 Harness Patch Optimization 的适用性

## 1. PPO — Proximal Policy Optimization Algorithms

### 准确引用
- Schulman, Wolski, Dhariwal, Radford, Klimov. *Proximal Policy Optimization Algorithms.*
- arXiv: [1707.06347](https://arxiv.org/abs/1707.06347) v2（v1 2017-07-20，v2 2017-08-28），cs.LG。arXiv preprint（从未正式投稿会议，属广泛引用的技术报告）。

### 核心机制（与本题相关）
- 交替"采样—优化"：clip 型 surrogate objective `L = E[min(r_t A_t, clip(r_t,1-ε,1+ε) A_t)]`（论文式 7），允许同一批数据多 epoch minibatch 更新，样本效率高于 vanilla policy gradient。
- 价值函数 GAE advantage 估计；在 LLM RLHF 中 PPO 是 RLHF 三阶段（SFT→RM→PPO）的标准优化器。

### 用于 harness patch 生成的利弊
- **利**：patch 生成是逐 token 的长文本动作，PPO 的 token-level logprob 梯度可以端到端训练 Proposer（H2）。on-policy 采样天然支持"每个 state 采 N 个 patch"的探索。
- **弊**：需要训 value/critic（对"harness 配置状态"这种非标准 state 空间，critic 难学）；patch 的效果要跑完整 agent eval 才知道，token-level credit 与 patch-level 因果贡献脱节——这正是 H1 要补的：把 Δi 转成 patch-level advantage，再广播到 token。
- Agent Lightning（arXiv:2508.03680 §3.3.1）以"单轮 RL for LLMs"为底座、PPO 类算法为兼容后端，说明 PPO 管线可复用到 agent 场景。

## 2. GRPO — Group Relative Policy Optimization（DeepSeekMath 提出，DeepSeek-R1 放大）

### 准确引用
- Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv: [2402.03300](https://arxiv.org/abs/2402.03300) v3（2024-02-05 v1，2024-04-27 v3），cs.CL。GRPO 定义在该文 §2.2.1（"Group Relative Policy Optimization"），GRPO objective 在论文公式 (3)–(5) 区段（advantage = 组内 reward 减均值再除以组内标准差），并去掉了 value network、用 KL 惩罚替代 reward penalty。
- DeepSeek-R1: Guo et al., *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, arXiv: [2501.12948](https://arxiv.org/abs/2501.12948)（2025-01，用 GRPO 做大规模 RL 训练推理模型；本条为已知信息，arXiv 页面本轮未逐一重抓——编号与标题为公知，标记：曾核对于既往知识，本轮未重新 fetch）。

### 核心机制
- 对每个 prompt/state 采一组（group）G 个回答，用组内 reward 的归一化值作为每个回答的 advantage：A_i = (r_i - mean(r)) / std(r)。无需 critic。
- 这本质是 **同 state 条件下的组内反事实对比**：组内成员互为对方的"对照"。

### 对 H1/H3（每 state 生成 N 个 harness patch 组内对比）
- **天然适配 bundle-level 优化**：把"state = (任务集, 当前 harness H, 失败轨迹摘要)"，一个 rollout = 一个完整 harness patch H'，reward = S(H')。组内 N 个 patch 的 reward 归一化后即 patch-level advantage，可直接作为 GRPO 的 group-relative advantage 训练 Proposer（H2）。
- **与 H1 的接口**：GRPO 估计的是"整个 patch（bundle of component edits）"的相对价值，无法区分 patch 内哪个组件编辑贡献了提升——组件级 Δi 需要 H1 的局部反事实（single-component ablation / Shapley over components）来补充，两者互补：H1 给组件归因，GRPO 给整体 patch 排序。
- 已有旁证：Agent Lightning 的 LightningRL 兼容 GRPO 后端（repo 文档/论文 §3.3.1 "fully compatible with existing single-turn RL methods"）。

## 3. DPO — Direct Preference Optimization

### 准确引用
- Rafailov, Sharma, Mitchell, Ermon, Manning, Finn. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* arXiv: [2305.18290](https://arxiv.org/abs/2305.18290) v3（2023-05-29 v1，2024-07-29 v3）。NeurIPS 2023（发表状态：NeurIPS 2023 接收，公知信息；arXiv 页本身未标注会议——标注：未在 arXiv 页确认，置信度高）。

### 核心机制
- 把 RLHF 的 reward model + RL 两步化简为一个闭式解分类损失：`L = -E[log σ(β log(π(y_w|x)/π_ref(y_w|x)) - β log(π(y_l|x)/π_ref(y_l|x)))]`（论文式 7），只用偏好对 (y_w, y_l)，无需在线采样。

### 用于 harness patch pair 偏好
- **利**：harness 优化中很容易拿到偏好对——同一 state 下两个 patch H'_1, H'_2 跑 eval 得 S(H'_1) > S(H'_2)，即构成偏好对。DPO 可离线训练 Proposer，不需要 reward model，工程上比 PPO 稳。
- **弊/区别**：DPO 只用二值偏好，丢掉了 reward 差的幅度（ΔS 可以很大）；且 off-policy 迭代多轮后分布漂移。对 H2 而言 DPO 是低成本的 baseline 变体，GRPO（用连续 reward 幅度）信息利用率更高。
- 与 H1 无直接归因关系：DPO 的偏好来自整体 patch 效果，不分解组件贡献。

## 小结：三者在 Harness Improvement Policy（H2）中的角色
| 算法 | patch-level 使用方式 | 需要 critic | 与 H1 的接口 |
|---|---|---|---|
| PPO | token-level on-policy，patch 逐 token 生成 | 是（或 GAE 近似） | Δi 广播到 token advantage |
| GRPO | 每 state N 个 patch 组内对比（最贴合） | 否 | 组内对比=粗粒度反事实；组件级仍需 H1 |
| DPO | patch 偏好对 (win/lose) 离线训练 | 否 | 无组件归因，仅整体偏好 |

## 检索记录
- 三个 arXiv 编号均于 2026-11-11 通过 arxiv.org/abs 页面核实（1707.06347 v2、2402.03300 v3、2305.18290 v3）。
- DeepSeek-R1 (2501.12948) 未在本轮重新 fetch，标记"未重新核对于本轮"。
