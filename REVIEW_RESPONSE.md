# REVIEW_RESPONSE.md — 阶段 0 回执

> 门 A 结论先行：**未完全通过（1/3 条达到，2 条有条件通过但需裁决）**。逐条状态与实测数字如下。未达标项未做任何判据放宽——缺陷与候选裁决已写入 OBJECTIONS.md 等待裁决。

## T1 — THEORY_APPENDIX.md（4 项数学修正）

| 项 | 状态 | 关键结论 |
|---|---|---|
| T1.1 ATE→分层 CATE | **完成** | 分层估计量 + w_g=n_g/n 权重 + Neyman 分配 & 假设定向过采样规则 + 干预性 directedness（Δ̂(g_target)−max_{g≠target}Δ̂(g)，He 2026 协议的干预版）。命题 1 形式化了宽谱偏置（窄簇 0.25/广谱 0.05 场景 ATE 排序颠倒） |
| T1.2 R_out/R_cred 共线 | **完成** | 命题 2 证明：b=1 时 r=(1+λ)Δ+ε 合成后 GRPO 组内标准化把 (1+λ) 完全约掉，λ 净效果只剩换噪声（不可判）。修正：主推 (c) R_gen=Δ̂−κ·Var_g(Δ̂(g))，κ=0.5 冻结；Var_g 项是 R_out 函数空间不存在的泛函（共线不成立）；(a) 分解仅 b>1 有效；(b) CUPED 降级为工程优化。λ=0 臂净化要求（禁 D_cf 信息流）已写明 |
| T1.3 段级 advantage | **完成** | 旧式四宗罪形式化（Σφ≈0 爆炸 / Σφ<0 翻转 / 破坏 efficiency / 非一致估计）。新式组内×段内双基线 A_j=(φ_j−μ_j)/σ_j；σ_min 截断防爆；Shapley 语义在 credit 层保留。**诚实声明**：这是 segment-credit 新目标函数，非 token-level GRPO 无偏估计，偏差项与 credit 估计误差同号（E1 直接测） |
| T1.4 factorial 分辨率 | **完成** | 2^{5−1}_V（E=ABCD，16 cells）替代 res III/IV；"不显著→降级"改为 TOST 等价性检验（ε_eq'=0.05 冻结）；MDE 公式 + 实测边界。**诚实结果**：预筛预算（16 cells×20 任务）只对 >0.4 的交互有功效，二阶交互精细检测阶段 0 不可达，S²IC 交互项降级"探索性"标注 |

## T2 — 合成蒙特卡洛（sim/ + prereg_sim.md + sim_results/）

| 项 | 状态 | 实测数字 |
|---|---|---|
| T2.1 coverage | **部分完成** | family-wise 实测 **100.0%**（1000 reps；验收窗 [93,97]——**超出上界，判不通过但方向是过度保守**）。根因：Bonferroni α/30=0.00167 使 EB-CS 极端保守（log(2/α)=7.09）。这不是 bug：validate_ebcs.py 独立验证宽度∝1/√n、名义覆盖≥99.8%。**未修判据**——裁决请求见 OBJECTIONS 第 1 条 |
| T2.2 power/MDE 表 | **部分完成** | **预注册预算 {10..40}×k{1,2} 全部 power≤0.002**（97 行原样保留）。预算轴扩展（偏差披露）后实测边界：δ=0.40、oversample、k=2 时 n_cf=320→power 0.557、n_cf=640→0.637；power≥0.5 的 MDE=0.40（mde_table_p50.json）。power≥0.8 的表全 null（mde_table.json，未谎报）。**推论：原设计的单点归因预算差一个数量级** |
| T2.3 分层 vs 平坦 | **完成** | S4 反向分层场景（ATE≈0.005）：平坦 ATE 全预算 power=0（并会在"CI 含 0"判据下漏掉 g0 上 +0.20 的真实效应）；分层在目标簇 g0、n≥320×k2 时 power>0.5。S1 广谱小效应（+0.05 < ε_eq=0.10）：两者均 0——ε_eq 声明效应以下不检测（by design，正确行为）。S2 窄簇（0.25）：过采样下分层在 320×k2 达 0.5+（MDE 表），平坦 ATE 因稀释（0.025）不可达 |
| T2.4 方差缩减 | **完成** | sim_results/variance_reduction.csv（任务级同尺度对比，1000 reps）：ρ=0.0：CRN/无配对=0.843（降 15.7%）；ρ=0.3：0.702（降 29.8%）；ρ=0.6：0.519（降 48.1%）。CUPED（协变量=任务难度）：各 ρ 下再降 2–3%（0.413/0.501=0.824 等）。**证实地毯式结论：ρ 衰减（轨迹混沌分叉）会使 CRN 收益从 48% 掉到 16%，CUPED 是 ρ 不敏感的补充**。第一版 VR 表有量纲 bug（对比了不同尺度的方差），已修为同尺度任务级对比并重跑（偏差记录 OBJECTIONS 第 3 条同批） |

**统计实现**：task-level EB-CS（W-S & Ramdas arXiv:2010.09686——任务书引的 "2023" 是期刊版，arXiv 页 v7 未见期刊信息，已核实）；Bonferroni α/30 family-wise；固定 ε_eq=0.10（选择了工作令给的二选一中的"预先声明固定等价边界"，理由：δ̂_cf 的双重蘸水问题，prereg §1 已写明）。

## T3 — BUDGET_AND_SURFACE.md

| 项 | 状态 | 关键结论 |
|---|---|---|
| T3.1 预算对齐 | **完成** | 矛盾确认（差 25×）。四压缩路径全部应用后：MVP（E1+E2）= 1.05e4 runs / **$10–30 [估算]**（≤$500 ✓ 10 倍余量）；E3 四臂合计 1.5e4 runs（每臂 ≤2e4 ✓）/ $20–50 [估算]；全阶段 2.8e4 runs / $40–100 [估算]。异步 off-policy（staleness≤2+ratio 截断）解决同步 GPU 空转。单价未核实故全部标 [估算] 并给公式（待阶段 1 校准）。**警示**：T2 实测表明 |D|=30 探针在 α/30 下 power≈0，探针只承担组内排序职责 |
| T3.2 组件面重划 | **完成** | 新五组件：system_prompt / action_interface / context_compression / error_recovery / verification。每个给了非平凡权衡论证（引 Co-Evolving 实证、SBCO verifier F1 gating、AHE prose-vs-structure）+ diff 校验规则 + 工程量（后两个钩子 [估算] ~150/~120 行）。budget_control 砍除理由修正见 OBJECTIONS 第 5 条 |
| T3.3 载体与 OOD | **完成** | E4 第二家族 = SWE-agent 完整版（n≈7–8，同团队组件概念可比，arXiv:2405.15793 已核实）；OOD 含 BFCL multi-round（非代码非终端，与 Beyond Prompts 直接可比）+ TB 子集；WebArena-Infinity 列可选。任务源 benchmark-disjoint |

## T4 — 文档一致性修订（9 条）

| 项 | 状态 |
|---|---|
| T4.1 ALGORITHM_DESIGN 方案二 vs §1.6 冲突 | **完成**：删除"无人做 Shapley/交互分解"，按 §1.6 口径重写为 SkillSV/CCI/HiveMind/CHILL 四对比锚点 |
| T4.2 MATRIX 第三梯队自相矛盾 | **完成**：删除"未发现——空白证据"，改为指向第二梯队条目 |
| T4.3 NOVELTY §1.4 第 3 条降级 | **完成**：标注"降级为工具而非贡献（CCI 已做）" |
| T4.4 NOVELTY §4 收窄 | **完成**：改为四要素乘积口径，明示放弃宽口径表述 |
| T4.5 方案四 vs Agent Lightning 对齐 | **完成**：补 v1.0（2608.17528）harnessed agentic RL 口径 + in-context/parameter 双模式继承关系 |
| T4.6 RECOMMENDATION §4 截断文本 | **完成**：补全并替换为 T3.1 对齐后的数字 |
| T4.7 EXPERIMENT_PLAN §1.1/§6 | **完成**：组件集换新五组件；§6 全部重写（原数字作废标注 + 修订数字 + 探针判定力警示） |
| T4.8 E5 消融扩充 | **完成**：配对改三档（CUPED/CRN/无配对，附合成实测数字）；新增归因频率、ledger 摘要算子、SFT 数据来源三个消融（E5.7–9） |
| T4.9 相关性分析升格主图 | **完成**：E2 增【主图】小节，含"弱相关也必须画"的预注册式声明；两个设计缺口写入 ALGORITHM_DESIGN §5（ledger 摘要算子 Ψ、70/30 SFT 混合防 off-support） |

## 门 A 自评

- [x] **条件 1（覆盖率∈[93,97]）— 未通过**：实测 100%（过度保守方向）。不是估计量错误而是 Bonferroni/30 过度校正 + EB-CS 双重保守的叠加。**需要裁决**：OBJECTIONS 第 1 条给出三个候选修正（alpha-spending / ε_eq=0.20 / 降级为方向筛查），我倾向组合方案，未执行。
- [x] **条件 2（b=1 共线证明）— 通过**：命题 2 证明 + R_gen 的函数空间论证（Var_g 泛函在 R_out 的测量空间中不可构造）+ λ=0 臂净化要求。数学上闭合。
- [x] **条件 3（预算闭合）— 通过**：MVP $10–30 [估算] ≤ $500（10 倍余量）；E3 每臂 ≤2e4 runs 有可信上界（每臂公式与并发假设逐项列明，单价待核实已标注）。**注意**：预算闭合≠判定力闭合——T2 实测显示小预算探针无单点判定力，此风险已显式写入两份文档。

**总判定：门 A 未完全通过（2/3），卡在第 1 条，等待三项裁决**：(1) α 分配方案（OBJECTIONS §1）；(2) CUPED 不进 E3 臂（OBJECTIONS §4）；(3) GitHub 同步目标仓库（OBJECTIONS §6：同仓库混推 / 新建仓库；本机 443 直连被重置，需 gh api 通道或网络恢复）。

## Git 状态与交付物清单

commits（本地 D:\Proj）：c35aede（本地状态导入）→ ae94c2d（prereg，先于任何运行）→ 6641d9f（sim 代码+结果）→ 本回合稍后第 4 次（THEORY/BUDGET/OBJECTIONS/REVIEW_RESPONSE + T4 修订）。远端推送未执行（见 OBJECTIONS §6）。

```
THEORY_APPENDIX.md        ✓ 四项修正完整推导（命题1/2 + TOST + MDE）
sim/                      ✓ ebcs.py + simulator.py + run_experiments.py + validate_ebcs.py（一键复现）
prereg_sim.md             ✓ 跑前冻结（commit ae94c2d）
sim_results/              ✓ 2 主图 + MDE 表（0.8/0.5 两版）+ power_grid/mde_scan/variance_reduction CSV + coverage JSON
BUDGET_AND_SURFACE.md     ✓ 预算表（全 [估算] 标注）+ 新五组件 + 载体/OOD
OBJECTIONS.md             ✓ 3 条偏差披露 + 2 条实质性反对 + 1 条待裁决
REVIEW_RESPONSE.md        ✓ 本文件
```

**按工作令 §8 停止，不进入阶段 1。**
