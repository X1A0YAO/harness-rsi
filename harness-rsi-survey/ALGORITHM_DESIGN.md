# ALGORITHM_DESIGN.md — 具体算法方案设计

> 前置结论（来自 NOVELTY_ANALYSIS.md）：H2 原始表述已被 Evo² 覆盖；本文档的方案按"H1 为核心、H1×H2 联动为主贡献"设计。所有方案以 mini-SWE-agent 为 harness 载体（组件边界清晰、线性轨迹、subprocess.run 语义利于反事实）、RRSI 的 Domain-adapter 模式为工程模板、Evo²/RRSI/SBCO/PRISM 为对照 baseline。
> 通用记号：H=(h_1,...,h_n) 组件化 harness；S(H;D) = 任务集 D 上 verifier 均值；组件集 K 对齐 RRSI（prompt/control_flow/config/context_management/tools/skills/memory/subagents）与 ModularRSI 五模块的交集，建议 n=5~8。

---

## 方案一（H1-a）：C³A — Counterfactual Component Credit Assignment（低成本组件级反事实归因）

**定位**：H1 的低成本方案。不追求交互项，把"bundle 共享测量"（RRSI 的簿记）升级为"组件修改的配对反事实估计"，输出带置信区间的 Δ̂_i。

### 数学定义

固定任务分布 D_cf（evolve 集的分层子集，按难度分层采样 |D_cf|≪|D_evolve|）、trial 数 k_cf。对候选组件修改 m_i（把 h_i 从当前版本改到候选版本）：

- **配对反事实估计量**：Δ̂_i = Ŝ(H+m_i; D_cf, k_cf, seed-paired) − Ŝ(H; D_cf, k_cf, seed-paired)
  - seed-paired：同任务同 trial 用同一随机种子族（temperature/采样种子对齐；mini-SWE-agent 的 greedy 模式 + 固定环境快照使配对可行，环境侧用 docker commit 快照保证状态一致）。
- **不确定性**：任务级配对差 d_x = Ŝ(H+m_i;x)−Ŝ(H;x)，报告 t 化置信区间或**置信序列**（Hoeffding/mixture 界），因为我们会序贯地决定"继续采样还是停止"。
- **序贯预算分配（best-arm 风格）**：每轮把新 trial 预算按组件不确定度 U_i = width(CI_i) 分配，CI 不覆盖 0 即早停判定显著/无效应。总预算 B_cf = Σ k_cf 上限（如 3× baseline 全量评估的 10~15%）。
- **零点对比（噪声锚定）**：同预算下对 H 自身做"伪修改"（identity edit）测量，得到噪声带 δ_cf（RRSI calibrate.py 的 bootstrap 思路），Δ̂_i 必须超出 δ_cf 才计入 credit。

### State / Action / Reward（归因器视角）
- State: (H, m_i 候选池 M={m_1..m_p}, 已积累的配对样本)
- Action: 选择下一个 (m_i, 任务子集, trial) 来评估
- Reward: −(测量成本) − λ·(最终归因误差)，即最优实验设计目标

### 伪代码

```
C3A(H, D_evolve, M, B_cf):
  D_cf ← stratified_sample(D_evolve, |D_cf|)          # 难度分层
  δ_cf ← noise_band(H, D_cf, 小预算伪修改)              # RRSI calibrate 思路
  for m_i in M: CI_i ← ∅; paired[d_x] ← []
  while budget(B_cf) 未耗尽:
    i ← argmax_j U(CI_j)                               # 不确定度最大的组件修改
    x ← next_task(D_cf, 轮转)
    r0 ← Ŝ(H; x, seed=s), r1 ← Ŝ(H+m_i; x, seed=s)     # 配对，同 seed/同环境快照
    paired[i][x].append(r1 − r0); 更新 CI_i (置信序列)
    if CI_i 下界 > δ_cf: mark m_i ↑显著; if CI_i 上界 < −δ_cf: mark ↓显著
    if 全部 CI 收敛: break
  return {(m_i, Δ̂_i, CI_i, verdict_i)}                 # 供 selection 与 H2 使用
```

### 训练/运行数据结构
- `attribution_ledger.jsonl`：{round, component, hypothesis, diff, D_cf_ids, seeds, paired_diffs[], Δ̂_i, CI_i, verdict}——与 RRSI history.jsonl 同构但 per-edit 独立测量（关键差异：RRSI bundle 共享一条测量记录）。
- 环境快照索引：task→docker snapshot id，保证反事实对可复现。

### 计算开销
- 每 m_i 约 |D_cf|×k_cf×2 次 agent run（|D_cf|=15~25, k_cf=1~2 → 30~100 runs/组件）；p=4~6 候选/轮 → 每轮 200~600 runs，约为一次全量 evolve 评估的 10~20%。序贯早停可再省 30~50%。

### 失败模式
1. 组件交互强 → 单修改反事实失真（mitigate：方案二；以及在 bundle 接受后做 leave-one-out 复核）。
2. 任务子集小 → Δ̂_i 方差大、对 evolve 集过拟合（mitigate：分层 + 轮转 + CI 惩罚进 selection）。
3. seed 配对在非 greedy executor 上失效（mitigate：温度 0/低温度；或 common random numbers）。
4. 归因准但端到端无增益（He 2026 警示）——必须监控"归因质量 vs 下游增益"相关性。

### 与现有方法的区别
- vs RRSI：bundle 内共享测量 → 每 edit 独立配对测量 + 置信推断；不依赖 b_t 退火。
- vs SBCO：贪心改进 → 显式归因估计；块贡献从未被 SBCO 量化。
- vs ModularRSI：观察性对比（成败轨迹）→ 干预性实验。
- vs naive ablation：序贯预算 + 置信序列 + 噪声锚定，预算受控且自适应。

---

## 方案二（H1-b）：S²IC — Shapley/Structured Interaction Credit（考虑组件交互的归因）

**定位**：H1 的完整方案。在 C³A 之上估计组件间交互，用 Shapley 值（采样近似）把 bundle 的总增益分解到组件。

### 数学定义

把"组件修改集合" T ⊆ {m_1..m_p} 的价值函数定义为 v(T) = S(H + T; D_cf, k_cf)（应用 T 中全部修改后的配对增益）。目标：
- **Shapley 值**：φ_j = Σ_{T⊆P\{j}} [|T|!(p−|T|−1)!/p!]·[v(T∪{j}) − v(T)]
- **采样近似**：permutation 采样（Castro et al. 2009 风格）——随机排列 π，沿排列逐个加修改测边际增益，per-truncation 早停；误差界用 ≥O(log p/ε²) 个 permutation 的 Hoeffding 界报告。
- **交互项检测（廉价预筛）**：2^k factorial 的分数阶设计（k=p≤6 时 Plackett-Burman/半分数设计）先检验主效应与二阶交互是否可分；若二阶交互不显著（多重比较校正后），降级回 C³A（诚实报告"交互可忽略"，省预算）。
- **与 selection 的接口**：接受 bundle T 当且仅当 v(T) 超噪声带且 Σφ_j 分解后没有负贡献组件（否则剔除负 φ_j 重评估——RRSI pruner 的因果化版本）。

### State / Action / Reward
同方案一（实验设计视角），Action 空间扩展为"选择下一个 (permutation, 截断点, 任务)"。

### 伪代码

```
S2IC(H, D_evolve, M, B_int):
  # 阶段1：交互预筛（分数 factorial）
  design ← fractional_factorial(M, resolution=III/IV)
  for cell in design: v(cell) ← paired_eval(H, cell, D_cf)     # 小预算
  if 二阶交互不显著(FDR校正): return C3A(H, ...)              # 降级，诚实报告
  # 阶段2：Shapley 采样
  for π in sampled_permutations(B_int 剩余预算):
    T ← ∅
    for j in π:
      marg[j] ← v(T∪{j}) − v(T)          # 配对、seed 对齐、序贯CI
      if CI(marg[j]) 收敛且=0: 跳过后续（截断，budget 转下一排列）
      T ← T ∪ {j}
  φ_j ← mean_π marg[j]; CI 用 permutation 间方差 + within 方差合成
  return {φ_j}, {二阶交互估计}, bundle 剔除建议
```

### 数据结构
- `shapley_ledger.jsonl`：{round, permutation_id, order, component, marginal_diffs[], φ_partial}；factorial 预筛结果单独存 `interaction_screen.json`。

### 计算开销
- 阶段 1：2^{p−1}~2^{p−2} cells × 小 D_cf（p=5 时 8~16 cells × 20 tasks ≈ 160~320 runs）。
- 阶段 2：每个 permutation ≤ p 次增量评估；20~40 permutations × 平均截断 3 步 ≈ 60~120 评估 × 20 tasks。总体 ≈ 2~4× C³A 预算，仍远低于全量搜索（DGM 类 8000 plans 预算的 1/10 量级——SBCO 数字参照）。

### 失败模式
1. p 大时 permutation 采样方差大 → φ 置信区间过宽（诚实报告；组件池先用 C³A 预筛到 p≤6）。
2. v(T) 本身噪声大 → Shapley 噪声放大（mitigate：common random numbers 跨 permutation；任务分层）。
3. 交互真实存在但高阶 → factorial 预筛漏检（报告检测功效；限定声明到二阶）。

### 与现有方法的区别
- vs SkillSV（2608.04562）：统计机器（paired deletion、rollout 预算化估计）继承自它并诚实标注；增量是回路内（进化每轮在线）、修改级（对 proposer 的 patch 而非 skill 静态单元）、credit 外传（供选择器与训练器消费）。
- vs CCI（2605.05716）：factorial+Shapley 的分析设计与它对话；增量是用于 bundle 信用分解与训练信号，而非静态子集选择。
- vs HiveMind（2512.06432）：粒度（harness 组件 vs agent 节点）× 动作（参数化 proposer 训练 vs prompt 重写）。
- vs CHILL-Harness（2607.25825）：离线 patch 优化 vs 运行时编排选择。
- DyLAN 的重要性分数是观察性的 agent 角色分数；SHAP 是特征归因（输入维）非修改归因（结构维）。
- 与 Co-Evolving (2609.09134) 的关系：他们报告 model×harness 交互现象，我们估计 component×component 交互并用于分解。
- （更早版本"无人对 harness 组件修改做 Shapley/交互分解"的表述已删除——与 NOVELTY_ANALYSIS §1.6 冲突，以 §1.6 口径为准。）

---

## 方案三（H2-a）：CCB-HO — Credit-gated Contextual Bandit（固定 Proposer 的黑盒方案）

**定位**：H2 的低成本臂——不训练任何模型，用 H1 的 credit 信号驱动冻结 proposer 的选择。作为"H2 是否需要训练"的 kill baseline（同预算对比训练方案）。

### 数学定义
- 上下文特征 x_t = (组件级归因摘要 [Δ̂_i 的 top-k 与 CI]、失败聚类质心——借 PRISM 思路、H 的组件指纹、轮次 t)
- 臂 a ∈ {component_i × proposer 生成的 m_ij 候选}（proposer 冻结，如 GPT-5-mini/DeepSeek-V3 API，生成 p×q 候选）
- 奖励 r(a) = C³A/S²IC 给出的 Δ̂（带 CI 截断：CI 下界 <-δ 的臂直接屏蔽）
- 策略： contextual Thompson Sampling（AEL 的快时间尺度思想推广到多组件），β 后验按臂维护；慢时间尺度用 H1 ledger 作为 proposer 的上下文反馈（RRSI 的 analyst 思路）。

### 伪代码

```
CCB-HO(冻结 proposer P, executor E, D_evolve, T 轮):
  for t in 1..T:
    失败分析 F_t ← analyst(E 的失败轨迹)                 # RRSI analyst 思路
    候选 M_t ← P(H_t, F_t, attribution_ledger, top-arm 历史)   # 生成 p 候选带 (component, hypothesis, diff)
    for m in M_t: (Δ̂_m, CI_m) ← C3A(H_t, {m})            # 小预算配对反事实
    a_t ← Thompson_sample(arms=M_t, posterior 由 Δ̂/CI 更新, CI 下界屏蔽)
    if CI[a_t] 下界 > δ_cf: H_{t+1} ← H_t + a_t else H_{t+1} ← H_t  # 噪声带门控
    ledger.append(...); proposer 上下文更新
  return H_T, ledger
```

### 数据结构
- `bandit_state.json`：{arm_id → (α, β) 或 (μ, σ²)，组件归属，hypothesis}；复用 attribution_ledger。

### 开销
- 每轮 p 候选 × 小预算反事实（30~100 runs）+ 1 次接受验证（全 evolve 集）≈ 300~700 runs/轮；20 轮 ≈ 6k~14k agent runs（无训练成本）。

### 失败模式
1. 冻结 proposer 生成质量上限（HUINHB：updating 能力 flat——但 flat ≠ 高；若 proposer 本身不产出能通过噪声带的修改，bandit 无米下锅）。
2. Δ̂ 小预算估计偏差 → 错误屏蔽好臂（报告屏蔽率与误杀率）。
3. 与 BoN（同预算 best-of-N + 全量评估）打平 → H2 训练方案失去意义（这是该方案的实验价值：kill test）。

### 区别
- vs AEL：arm=单组件检索策略 → 任意组件修改；引入归因门控。
- vs PRISM：聚类路由 → 统计归因 + Thompson 后验。
- vs RRSI：bundle 选择用 ledger 簿记 → 用独立反事实测量选择。

---

## 方案四（H2-b）：CI-GRPO — Credit-Informed GRPO（真正训练 Proposer 的方案，主推）

**定位**：主贡献方案。开源小模型 proposer（如 Qwen3-Coder-8B/14B 级）+ 强冻结 executor；用 H1 的组件级 credit 构造 advantage，对照 Evo² 的 outcome-only GRPO。

### 数学定义

MDP 形式化（对齐任务书，但 reward/advantage 换成 credit-informed）：
- State s_t = (H_t, D_t 的失败摘要 F_t, 归因台账 L_t, 历史 H_0..H_{t−1} 的 (Δ, CI))
- Action a_t = bundle B_t = {e_1..e_b}，每个 e_j 带 (component_j, hypothesis_j, diff_j)（RRSI 式原子表示）
- Transition H_{t+1} = Apply(H_t, B_t)
- **Reward 三层**：
  - R_out = V̂(H_{t+1}) − V̂(H_t)（Evo² 同款 outcome 项，全 evolve 集或大子集）
  - R_cred = Σ_j φ_j(B_t)（S²IC 的 Shapley 分解；或 C³A 的单组件 Δ̂，b=1 时两者一致）——组件级、小预算估计
  - R_fmt = 格式/可应用性惩罚（Evo² 同款：malformed/no-op 负罚）
- **最终 reward**：r = R_out + λ·R_cred − R_fmt；λ∈{0, 0.5, 1} 做 ablation（λ=0 即 Evo² 复刻臂）。
- **GRPO 训练**：对每个 state 采 G 个 bundle（组内共享 state），advantage 用组内标准化；token-level policy gradient（proposer 逐 token 生成 diff），KL 锚定 SFT 初始（GRPO 标准做法，DeepSeekMath §2.2.1 配方）。
- **Shapley→token advantage 的广播**：bundle 的 reward 按 φ_j 分配到 edit j 的 token span（每个 edit 是 proposer 输出的一个结构化段），段内 token 共享该段的 credit——这是"credit assignment 下沉到 token"的具体化，也是与 Evo²（整 rollout 一个 reward）的核心差异。

### 伪代码

```
CI-GRPO(proposer π_θ (开源小模型), executor E (冻结), SFT 数据warm start):
  # 阶段0：SFT——用 CCB-HO 或 RRSI 式搜索的成功轨迹蒸馏（EvoTIDE 思路）
  π_θ ← SFT(成功 bundle 的 (state, action) 对；含 Δ>0 的单 edit)
  for round r = 1..R:
    for state s_t (并行采 N_state 个):
      {B^g}_{g=1..G} ← π_θ(·|s_t)                      # G 个 bundle
      for g: (R_out^g, R_cred^g) ← eval(H_t + B^g)     # 全集 outcome + C³A/S²IC 组件级
      r^g ← R_out^g + λ·R_cred^g − R_fmt^g
    A^g ← (r^g − mean(r))/std(r)                        # 组内（GRPO）
    段级分配：A^g → {A_j^g = A^g·(φ_j/Σφ)} 或直接用 R_cred 段化
    θ ← θ + η·∇ Σ_g Σ_tokens(A·log π_θ(token))          # PPO-clip + KL(SFT)
    台账 L_t 更新；下一轮 state 采样（Evo² parent-pool 思路：保留高低分两端 harness）
  return π_θ（可部署的 improvement policy）
```

### 数据结构
- `trajectory.jsonl`：{state_digest, bundle:[{component, hypothesis, diff, token_span}], R_out, φ_j[], CI, r}
- proposer 训练语料 = 阶段0 SFT 集 + 在线 GRPO 组；全部 diff 落 git（RRSI worktree 模式），保证可审计。

### 开销（预估，不运行）
- 每 GRPO 步：N_state×G 个 bundle 评估。N_state=4, G=8, 每 bundle ≈ R_out(全 evolve 集 k=2) + 组件反事实(小预算) ≈ 250~400 runs → 每步 ~1e4 runs；R=20~30 步 + SFT 数据 ~5k 轨迹。8B proposer 的梯度更新本身便宜（LoRA 或全参均可行）；**瓶颈是 executor 评估**，故必须配 C³A 小预算协议与组件池预筛。这是实验计划中预算表的输入。

### 失败模式
1. R_cred 估计噪声进入 advantage → 训练方差爆炸（mitigate：CI 加权（宽 CI 的 φ 降权）、λ 退火、或只用 sign(φ)）。
2. Shapley 段级分配的偏差（交互高阶未捕获）（mitigate：与"整 bundle 平分"分配做 ablation）。
3. proposer 过拟合 evolve 任务（mitigate：RRSI 式泄漏筛查 + benchmark-disjoint 任务源（ModularRSI 的 2000 任务思路）+ OOD 评估）。
4. 与 Evo²-复刻臂（λ=0）无显著差异 → 主贡献不成立（kill test，诚实预设）。

### 与现有方法的区别
- vs Evo²：同 GRPO 底座，但 advantage 构造从 outcome-diff → 组件 credit（含不确定性）；段级 token 分配；executor/evolver 解耦（小 proposer + 强 executor）。
- vs Agent Lightning（2508.03680，v1.0 = 2608.17528）：它训练 agent 内 policy LLM（temporal credit 分摊到 LLM 调用，harnessed agentic RL 范式下 trainer 只见请求-响应对）；我们训练元级 proposer（structural credit 分配到组件修改），且其 in-context（APO）/parameter 双模式共享数据接口的思路被我们的 CCB-HO→CI-GRPO 两级路线继承。
- vs RLPrompt/FlowReasoner：单组件/一次性 workflow → 多组件持久 harness。

---

## H1 与 H2 的结合方式（总结）与优先级

1. **数据流**：C³A/S²IC 产出 (Δ̂, CI, φ) → 三条消费路径：(a) selection 门控（H1 独立可用）；(b) CCB-HO 的 bandit 奖励（黑盒路径）；(c) CI-GRPO 的 advantage 成分（训练路径）。
2. **论文最小闭环**：C³A（归因协议）→ 证明归因质量（directedness 复刻 He 2026 指标）→ CI-GRPO λ-ablation（λ=0 vs λ>0）证明 credit-informed 训练增益 → S²IC 交互消融（何时必要）。
3. **优先级**：C³A > CI-GRPO(λ) > CCB-HO(kill test) > S²IC（若时间紧，S²IC 可降级为 C³A 的 leave-one-out 复核）。
4. **风险对冲**：若 credit-informed 无增益 → 论文转为"归因质量诊断"（He 2026 路线的组件版，measurement paper 仍有价值）；若 GRPO 预算超限 → CCB-HO 承载 H2 黑盒结论。

## 5. 两个设计缺口的补全（阶段 0 补写，本阶段不实现）

### 5.1 ledger 摘要算子（state 溢出问题）
state 里塞全部历史 (Δ, CI) 会撑爆 8B proposer 的 context。摘要算子 Ψ 的固定结构：
- **top-k 组件**（k=5）：按 |Δ̂_i| 的 CI 下界绝对值排序，保留最大的 k 个组件的 (Δ̂_i, CI_i, 簇分解 top-2)；
- **最近 m 轮**（m=3）：时间近因窗口，防止 stale 信号主导；
- **失败簇质心**：每簇的代表性失败摘要（1–2 句），由 analyst 生成、按簇聚合去重。
- Ψ 输出 ≤1.5k token 的结构化摘要（JSON→NL 模板化）。消融：E5.8 对比 {top-k, 时间窗, 质心} 的组合贡献。

### 5.2 SFT 分布偏移（off-support 问题）
API proposer（DeepSeek-V3/GPT-5-mini）蒸馏的 SFT 语料会让 8B 初始 policy 落在**off-support 区域**：8B 自己 rollout 时到达的 (state, action) 分布与 API 高质量轨迹的分布不重叠，GRPO 初期 importance ratio 失控。Evo² 无此问题（executor=evolver 同模型，SFT 数据自产自销）；我们解耦了角色，必须处理：
- **方案（冻结）**：SFT 语料 = 70% API 蒸馏（质量）+ 30% 8B 自采样 rejection-sampling 成功轨迹（支撑集覆盖）。8B 自采样在 CCB-HO 阶段顺带产出（bandit 已在采样），无额外评估成本——只有被接受（通过噪声带）的 8B 轨迹入库。
- 验证：消融 E5.9（100/50/0% 混合比）观察 GRPO 前 5 步的 importance ratio 漂移与策略熵崩塌。
