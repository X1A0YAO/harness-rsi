# THEORY_APPENDIX.md — 阶段 0 数学与统计修正

> 本附录按工作令 T1.1–T1.4 逐项给出修正后的定义、推导与证明。所有模拟验证数字来自 `sim_results/`（跑前 prereg 见 `prereg_sim.md`，commit ae94c2d 先于任何运行）。文献引用仅用已一手核实条目；新增引用标 `未确认`。

---

## T1.1 归因目标：ATE → 分层条件效应（CATE）

### 1.1.1 缺陷形式化（为什么平坦 ATE 系统性偏置）

设失败模式簇 g ∈ G（|G|=6），任务分布 D 上簇比例 p_g。对组件修改 m，定义**簇条件效应**：

  τ_i(g) = E_{x∼D∩g}[ S(H+m_i; x) − S(H; x) ]

平坦 ATE 为 Δ_i = Σ_g p_g τ_i(g)。选择规则 max_i Δ̂_i 的偏置：

**命题 1（宽谱偏置）**. 考虑两个修改：m_A 在所有簇上 τ_A(g) ≡ +0.05；m_B 仅在簇 g* 上 τ_B(g*) = +0.25、其余 0，p_{g*} = 0.10。则 Δ_A = 0.05 > Δ_B = 0.025。若按 ATE 排序，窄域大修复 B 被淘汰——尽管 B 在其目标簇上的效应是 A 的 5 倍。harness 改进的真实分布是 B 型（RRSI 附录 F：32 个候选 20 轮只接受 4 个 edit，全部是特定机制修复；He 2026 的 target-repair 框架同样以"定向修复"为对象），平坦 ATE 的选择压力与此分布错配。

### 1.1.2 修正后的估计量

**分层估计量**：

  Δ̂_i(g) = Ŝ(H+m_i; D_cf∩g) − Ŝ(H; D_cf∩g)，每个任务 x 的配对差 d_x = S(H+m_i;x) − S(H;x)（同 seed/同环境快照）。

**聚合权重**：Δ̂_i = Σ_g w_g Δ̂_i(g)，w_g = n_g/n（样本占比）。可解释性：w_g = n_g/n 时 Δ̂_i 是**边际期望效应的一致估计**（ATE 的分层估计，stratified estimator）；若 n_g 按簇比例抽样，它是无偏的；若过采样目标簇（见下），它估计的是"假设加权效应"，此时**必须同时报告各层 Δ̂_i(g) 本身**，聚合值仅用于跨修改可比的摘要。

**方差表达式**（层内独立、层间独立抽样）：

  Var(Δ̂_i) = Σ_g w_g² · v_g / n_g，其中 v_g = Var(d_x | g) = p̂_g(1)(1−p̂_g(1)) + p̂_g(0)(1−p̂_g(0)) − 2ρ_g √(p̂_g(1)(1−p̂_g(1))·p̂_g(0)(1−p̂_g(0)))

（配对 Bernoulli 差的方差；ρ_g 为 trial 层 CRN 相关，见 T2 的 ρ 扫描）。

**预算分配规则（冻结）**：
1. 基线：Neyman 分配 n_g ∝ p_g·√v_g（方差加权比例抽样）。
2. **假设定向过采样**：proposal 三元组中 hypothesis 声明修复簇 g* 时，g* 获得双倍配额（从 n_g 基线翻倍，其余按比例缩减）。这是 C³A 的"先验注入"：proposer 的声明可能错，但作为采样先验（非结论）是合法的——归因结论仍由 CI 决定。
3. 层内停止：EB-CS 下界 > ε_eq 判正、上界 < −ε_eq 判负、预算尽未定。

### 1.1.3 directedness 的干预性版本

He 2026 的 directedness（观察性：修复目标失败 vs 其他失败）改造为干预性：

  Dir(m_i) = Δ̂_i(g_target) − max_{g≠g_target} Δ̂_i(g)

m_i 声明修复 g_target。Dir > ε_eq 表示"定向修复"成立（对目标簇的效应显著超过对其他簇的效应——控制了"广谱噪声增益"的解释）。这与 He 2026 原指标的对应：他们的"修复目标 vs 修复其他"对比在我们这里变成"干预目标簇 vs 干预其他簇"，即从行为观察升级为干预测量。

### 1.1.4 模拟验证（sim_results/power_grid.csv, fig_power_curves.png）

关键实测（ρ=0.3, ε_eq=0.10, α=0.05/30, 1000 reps/cell）：
- S4 反向分层场景（τ(g0)=+0.20, τ(g2)=−0.15, ATE≈0.005）：平坦 ATE 在全部预算格 power=0.000（正确地测不出——但**误判风险**在于：若 ε 检验通过"CI 含 0"判无害，会漏掉 g0 上 +0.20 的真实可修复效应）；分层估计在目标簇 g0 上预算 ≥320×k2 时 power>0.5。
- **真实预算-效应边界（实测）**：在最小簇（p=0.10）、Bonferroni α=0.05/30 下，power≥0.5 需要 δ≥0.40 且 n_cf≥320, k=2（oversampled）。**预注册的 |D_cf|∈{10..40} 档位与该边界差一个数量级**——这是 T3.1 预算修正的直接依据（详见 OBJECTIONS.md 第 1 条与 BUDGET_AND_SURFACE.md）。

---

## T1.2 Reward：消除 R_out / R_cred 共线

### 1.2.1 共线约掉现象（证明）

**命题 2**. 设 bundle 大小 b=1，R_out = V̂(H′)−V̂(H)（全 evolve 集评估），R_cred = Δ̂_small（小子集 D_cf 上的同差估计）。二者是同一真实量 Δ 的两次独立测量：R_out = Δ + ε_out，R_cred = Δ + ε_cf，Corr(R_out, R_cred) = Var(Δ)/[Var(Δ)+Var(ε)] > 0（只要信号存在）。

合成 reward r = R_out + λ·R_cred = (1+λ)Δ + ε_out + λε_cf。

GRPO 组内标准化 advantage：A_g = (r_g − r̄)/σ_r。对任意常数 c>0，(c·r − c·r̄)/(c·σ_r) = A_g——**标准化对正标度不变**。故 A_g(r) = A_g(Δ + [ε_out + λε_cf]/(1+λ))，即 λ 的净效果只是把噪声从 σ(ε_out) 换成 σ((ε_out+λε_cf)/(1+λ))：

- 若 Var(ε_cf) < Var(ε_out)：净噪声降低，advantage 信噪比**微弱提升**——但这是"用更贵的第二次测量做降噪"，与 D_cred 作为独立信息源的初衷无关，且远不如直接用 CUPED/CRN（见 T2 实测：CRN 的方差缩减比为 1.19–1.93，无需额外信息）；
- 若 Var(ε_cf) > Var(ε_out)：纯注入噪声。

∎ 推论：b=1 时 E3 的 λ-ablation 在"λ 提升=credit 有用"的解释下**不可判**：任何观测到的效应都可归因于降噪而非 credit。**λ=0 臂（真 outcome-only）与 λ>0 臂的对比在 b=1 时检验的是噪声结构差异，不是信息增量。**

### 1.2.2 修正：reward 必须落在 outcome 测不到的维度

三个维度（按工作令）：

**(a) 分解（b>1）**：bundle 内 per-edit credit 仅在 b>1 时提供 R_out 没有的信息（R_out 是 bundle 总分差，无法区分内含正负 edit）。此时 φ_j（Shapley 分解，见 T1.3）是增量信息。**适用条件**：bundle 策略不退火到 b=1。

**(b) 方差（control variate）**：r = R_out − β(Δ̂_small − E[Δ̂])，β = Cov(R_out, Δ̂)/Var(Δ̂)。这是 CUPED 标准形式——降方差但不加信息。**实测**（sim_results/variance_reduction.csv）：CUPED（协变量=任务难度）相对无配对的方差比 = 0.413/0.501 ≈ 0.82–0.83（即降方差 17–18%），CRN 相对无配对 0.84–0.93。可作为工程优化但**不能作为 credit 价值的证据**。

**(c) 泛化维度（主推）**：R_gen = Δ̂_i − κ·Var_g(Δ̂_i(g))。

  - 定义域：跨簇方差的惩罚项是 outcome **按定义不可见**的维度——R_out 只测总体均值，一个"g0 上 +0.25、g2 上 −0.15"的 patch 与一个"全簇 +0.10"的 patch 有近似 R_out，但前者过拟合训练簇（HDA/Ding 2610.22466 实测 54% 增益是 overfitting）。
  - κ 的选择：κ=1 时 R_gen 是"最坏簇保证值"的下界代理（min-guarantee），κ→0 退化为均值，κ→∞ 退化为最坏簇。**冻结 κ=0.5**（一半权重给跨簇稳定性），并在 E5 做 κ∈{0,0.5,1} 消融——κ=0 臂即纯均值（与 R_out 同信息但定义在 D_cf 上），κ>0 臂引入泛化维度。
  - **关键区别于命题 2**：R_gen 与 R_out 的相关性来自均值项，但 Var_g 项是 R_out 的函数空间里**不存在的泛函**——无论多少次 outcome 测量都构造不出它（除非按簇分解测量，而那正是分层归因）。故共线不成立，E3 的 λ 对比恢复可判性。
  - 与 HDA 的对接：R_gen 直接惩罚 HDA 所测的"artifact-driven overfitting"分量（54%）——在训练目标里内置反过拟合项，这是 outcome-only reward（Evo²）结构上做不到的。

**λ=0 臂的净化要求**：λ=0 必须是纯 R_out（全 evolve 集、bundle 级、无任何 D_cf 信息流回 proposer）——即 Evo² 复刻。特别地：λ=0 臂**不允许**用 D_cf 上的任何测量做选择或过滤（否则就是"去掉噪声的同一信号"），SFT 数据筛选标准也要同源（只用 outcome 分差排序）。

---

## T1.3 Advantage：段级分配公式修正

### 1.3.1 旧公式的四宗罪（形式化）

旧式 A_j = A · (φ_j/Σφ)，A 为 bundle 级 GRPO advantage：
1. Σφ → 0（正负贡献相消，efficiency 的正常情形）时分母爆炸；
2. Σφ < 0 时所有 A_j 符号整体翻转（正贡献 edit 被惩罚）；
3. Σφ_j = v(T)−v(∅) 是 Shapley efficiency；乘性重分配破坏 Σ_j A_j = A 的聚合语义；
4. 若 φ_j 是噪声估计，A_j 的条件期望不再是 ∇J(π) 的无偏估计——策略梯度方向被随机剪切。

### 1.3.2 修正：组内 × 段内双基线

**Segment-level MDP**。把 proposer 的一次 rollout 显式建模为段序列：action = 一个 edit 段 e_j（含 (component_j, hypothesis_j, diff_j) 的结构化输出段），一个 bundle = b 个段的序列决策。状态转移：段 j 的条件分布 π_θ(e_j | s_t, e_{1:j−1})。

**新 advantage**：

  A_j^{(g)} = (φ_j^{(g)} − μ_j) / σ_j

- g 索引 GRPO 组（同一 state 采 G 个 bundle）；
- μ_j, σ_j 在**组内、同组件/同 slot 位置**的 edit 上统计：μ_j = (1/G)Σ_g φ_j^{(g)}，σ_j = std_g(φ_j^{(g)})（slot 对齐：proposer 输出格式固定为 component→edit 段序列，slot j 上的组件类别可比）；
- 段内 token 共享 A_j（段是最小归因单位）。

**为什么防爆/不翻转**：A_j 是平移+尺度标准化，分母 σ_j → 0 时截断（σ_j ← max(σ_j, σ_min)，冻结 σ_min = 0.1·max_j σ_j）；无除以 Σφ 的结构，与 Σφ 的符号无关。

**为什么保留 Shapley 语义**：φ_j 仍由 Shapley/permutation 采样产生（S²IC），即段级 credit 满足 efficiency（Σ_j φ_j = v(T)）；标准化发生在 advantage 层而非 credit 层——credit 的可加性语义不被破坏，只有"组内相对比较"被标准化（这正是 GRPO 组内基线的本意，只是从 bundle 粒度下移到段粒度）。

**诚实声明**：这不是标准 token-level GRPO 的无偏估计。设 J(π) = E[V(H')] 的 bundle 级目标，token-level GRPO 的策略梯度 ∇J = E[Σ_tokens A·∇log π(token)] 以 bundle advantage 广播；我们的段级形式 ∇J_seg = E[Σ_j A_j·∇log π(e_j)] 定义的是**一个新的目标函数**（段级信用分摊目标，segment-credit objective），它与 J 的关系是：当 φ_j 无噪且组内采样充分时二者方向一致（A_j 与 bundle A 的加权平均相等，由 efficiency 保证），一般情形下存在偏差项 bias = E[Σ_j (μ_j−A)·∇log π(e_j)]。我们接受这个偏差，理由：(i) 它换来的是 bundle 内信用分辨率（b>1 时 R_out 无法提供）；(ii) 偏差方向与 credit 估计误差同号，而 E1 的 directedness 实验直接测该误差；(iii) 论文中作为"新目标"提出并实证其学习效率，不主张 GRPO 无偏性。

---

## T1.4 Factorial 预筛：设计分辨率与等价性检验

### 1.4.1 分辨率错误（修正）

原方案的 resolution III/IV 无法检验二阶交互：res III 主效应与二阶交互混杂（main ≡ 2fi），res IV 二阶交互互相混杂（2fi ≡ 2fi）。

**修正设计**：5 因子时采用 **2^{5−1}_V，分辨率 V，生成元 E = ABCD**（16 cells）。res V 下主效应与二阶交互均不与任何二阶交互混杂（仅与三阶以上混杂）——这是 16 cells 预算内可达到的最高分辨率，恰好支撑"检验二阶交互"的预筛目标。对照 CCI（2605.05716）用了 2^5 全因子 32 cells；我们接受 res V 在 16 cells 下对三阶交互的混杂（可忽略性由 CCI 的实测背书：三阶项量级远小于二阶）。

若组件数扩到 6–8：2^{k−V} 设计 cell 数增长受限，改用**最优子集设计**（NumPy 穷举 2^k 的最小混杂子集）并声明混杂模式。

### 1.4.2 等价性检验（TOST）替代"不显著→降级"

原推断错误：低功效下"未检出交互"被误当"交互不存在"。修正为双单侧检验（TOST）：

  H_01: 交互效应 θ_int ≥ +ε_eq'；H_02: θ_int ≤ −ε_eq'
  两者均拒绝 ⟺ 实践等价于 0（|θ_int| < ε_eq'）

**ε_eq' = 0.05**（交互项的实践等价边界，冻结；理由：交互项 <0.05 时对 bundle 信用分解的扭曲小于 credit 估计自身的噪声底）。仅当 TOST 通过（等价成立）才降级到 C³A 单组件路径；TOST 不通过且点估计超界 → 进入 S²IC 全路径；**其余情形（含"不显著也不等价"= 功效不足）维持 S²IC**——把"不知道"与"不存在"分开。

### 1.4.3 MDE 公式与预算-检测曲线

交互项估计（factorial 差分）的标准误：SE(θ_int) ≈ √(σ²·4/n_cell)（2^{5−1} 每交互对比 8 vs 8 cells，每 cell n/n_cell 任务）。可检测交互强度：

  MDE_int(β=0.8) ≈ (z_{0.975} + z_{0.8}) · SE(θ_int) ≈ 2.80 · √(σ²·4/n_cell)

实测曲线（sim_results/mde_scan.csv + fig_coverage_vr.png 右图，以单组件主效应为代理）：σ≈0.52（ρ=0.3 的配对差标准差，实测）、α=0.05/30 下，power≥0.5 的 (δ, n) 边界位于 δ=0.40 & n≥320·k2（oversampled）；按 √n 外推：δ=0.25 需要 n≈800、δ=0.15 需要 n≈2200（外推值，标注 [估算]）。**结论：预筛 factorial（16 cells × 每格 ~20 任务）只在交互效应 >0.4 的粗筛下有功效；二阶交互的精细检测在阶段 0 预算内不可达，S²IC 的交互项必须以"探索性"标注。**

---

## 附录：与 prereg 的偏差记录

所有模拟参数（停止规则、ε_eq、α、预算轴、场景）以 prereg_sim.md（commit ae94c2d）为准；运行中发现的实现缺陷与预算轴扩展**没有回改 prereg**，偏差与理由完整记录于 OBJECTIONS.md，结果文件未做任何挑选（所有 cell 原样输出，包括 power=0 的 97 行）。
