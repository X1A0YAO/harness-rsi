# BUDGET_AND_SURFACE.md — 预算对齐、组件面重划、载体与 OOD（T3）

> 所有金额与 run 数为 `[估算]`，推导逐项给出。单价来源：无已核实公开单价进入本表——API 定价页未在本阶段核实，故所有 $ 数字标注为**数量级估算**并以公式呈现，等单价核实后可直接代入重算。唯一已核实的实数锚点：RRSI 的 AHE baseline 3.82M tokens/trial（RRSI §4.3，notes/core-papers/rrsi.md）；DGM 系方法预算 4000–8000 plans（SBCO §4，notes/lead/sbco-fulltext-notes.md）。

---

## T3.1 预算矛盾的解决

### 矛盾确认（工作令正确）

- EXPERIMENT_PLAN §6 原文："每臂 ≤4e4 runs"；
- ALGORITHM_DESIGN 方案四自算：N_state=4 × G=8 × (250~400 runs/bundle 评估) ≈ 1e4 runs/步 × 20~30 步 = **2e5~3e5 runs/臂**，4 臂 ≈ 1e6 runs。
- **差 25 倍**。工作令判断正确：空中楼阁。根因：方案四把"每 GRPO 步的 bundle 评估"算成了全 evolve 集 + 归因子集的双重开销，且同步 GRPO 的 GPU 空转没有计入对 wall-clock 的影响。

### 修正后的可信预算表（压缩路径全部应用）

**共同假设（[估算]，标明并发）**：
- 自建脚本任务（3–8 步 bash/python，30s–2min/run）为训练载体；SWE-bench Lite（5–15 min/run）只做里程碑评测。
- Executor 并发：本地 API 30 并发（脚本任务）；wall-clock 按 30 并发折算。
- 单价：脚本任务 run 均摊 0.5k–2k executor token；DeepSeek-V3 级 API $0.3–1.0/M input token 区间 [估算：未核实定价页，数量级]。

| 实验 | run 数公式 | run 数 | token 量 [估算] | $ [估算] | wall-clock @30并发 [估算] |
|---|---|---|---|---|---|
| **E1 归因质量**（缩微后） | 30 修改 × (gold LOO 2×40 + C³A 2×15 + RRSI簿记 0) × k=2 | 30×95×2 = **5.7e3 runs**（脚本任务） | ~10M tok | $5–15 | ~6 GPU时 + 2天墙钟 |
| **E2 搜索增益**（三臂×8轮×2seeds） | 3 臂 × 8 轮 × (1 全集接受验证 40 + 门控归因 15×4) × 2 seeds | 3×8×100×2 = **4.8e3 runs** | ~9M | $5–15 | ~3 天墙钟 |
| **E3 GRPO**（压缩后） | 每臂：SFT 语料 2k 轨迹（复用 E2 的 bundle 流）+ GRPO：N_state=2 × G=4 × R=15 步 × 每 bundle 探针评估 | 见下行分解 | | | |
| — E3 每臂 bundle 评估 | 2×4×15 = 120 bundles × 探针集 |D|=30 × k=1 = 3.6e3 runs | ~7M | $5–10 | 1.5 天/臂 |
| — E3 里程碑全集 | 每 5 步一次 × 3 次 × 全集 60 × k=1 | 180 runs | ~0.4M | <$1 | 小时级 |
| — E3 4 臂合计 | （λ=0 / λ=0.5 / BoN / 冻结72B 无训练仅推理） | **1.5e4 runs** | ~30M | $20–50 | ~1 周 |
| **E4 evoker 泛化** | 训练后 proposer × 2 新 harness 家族 × 5 轮 × 40 | 400×2 = **8e2 runs** | ~2M | $2–5 | 半天 |
| **最终 ID/OOD 评测** | 5 臂 harness × SWE-bench Lite 100 + TB 子集 40 + BFCL 子集 40，k=2 | 5×180×2 = **1.8e3 runs** | ~15M（SWE 类任务 token 大） | $10–30 | ~2 天 |
| **MVP 总计（E1+E2）** | | **1.05e4 runs** | ~19M | **$10–30** | **≤$50 ✓（门A第3条：MVP≤$500 有 10 倍余量）** |
| **全阶段总计（+E3+E4+评测）** | | **~2.8e4 runs** | ~66M | **$40–100** | 2–3 周 |

**关键修正**（相对原方案四）：
1. 载体换自建脚本任务（30s–2min）后单 run 成本降 5–10×；
2. R_out 全 evolve 集 → |D|=30 固定探针集 + 轮换（每步换 1/3），全集只在每 5 步里程碑跑——GRPO 的组内相对 advantage 只需探针集的相对排序噪声可控；
3. G=8→4、N_state=4→2（组内方差估计仍有效：G=4 的组均值估计 SE 为 G=8 的 √2 倍，可接受）；
4. **异步 off-policy GRPO**：rollout worker 池（30 并发）+ staleness ≤2 步 + importance ratio 截断（ε_clip=0.2 标准值）——同步实现里训练 GPU 在等 rollout 时空转 >95%，异步后 wall-clock 由 rollout 吞吐决定，训练步延迟被 staleness 容忍吸收；
5. **每臂 ≤2e4 runs 达成**（E3 四臂合计 1.5e4）。

**与 T2 模拟结果的对接（重要）**：MDE 实测表明 |D|=30×k=1 的探针评估在 α=0.05/30 下**对任何现实效应都不可判**（power≈0）。因此上表探针集的**统计角色必须降级**：它提供 GRPO 组内相对排序（相对比较的噪声要求远低于 CI 停止判据），**不提供单点归因判据**；归因判据只在 E1（gold 对照、预算 95×2 runs/修改）与 E2 门控（每轮 4×15×k2）处发生。若采纳 OBJECTIONS 第 1 条的 (a)+(b) 修正（α-spending + ε_eq=0.20），E2 门控的 15×4×2=120 runs/轮 才能重新获得判定力——**预算表在两种 α 方案下均闭合，但判定力不同**。

---

## T3.2 组件面重划（新五组件）

| 组件 | 内容 | 非平凡权衡论证 | diff-to-component 校验规则（RRSI components.py signals 风格） | 工程量 |
|---|---|---|---|---|
| `system_prompt` | YAML system/instance template | 具体 vs 泛化指令的权衡（RRSI 附录 F：prose-level strategy 不迁移而 structure 迁移——AHE 实测同向） | diff 只触碰 config YAML 的 `system_template`/`instance_template` 键 | 零（已有） |
| `action_interface` | actions_text vs toolcall vs response 模式 | 结构化调用精度 vs 兼容性/延迟（mini 三模式实测行为差异，docs/reference/models/*） | diff 限于 model config 的 action 模式键与 `models/utils/actions_*.py` 的接线 | 零（已有） |
| `context_compression` | 截断 vs 摘要 vs 分层保留 | token 预算 vs 信息保真（Co-Evolving 2609.09134 实证 harness-context 失配导致 −4~−30pt 的非单调交互） | diff 限于 history 处理钩子（mini v2 线性 history 的处理器位）+ config 截断参数 | 小：需在 DefaultAgent 加 1 个可配置 history processor 钩子 [估算：~100 行] |
| `error_recovery` | 失败命令的重试/回滚/换策略钩子 | 鲁棒性 vs 步数/token 预算（重试消耗 budget_control 边界）；错误分类器本身可学习 | diff 限于新增 `on_error` 处理模块及其注册 | 中：mini 无此钩子，需在 step 循环加错误分支 + 可插拔策略结构 [估算：~150 行] |
| `verification` | 提交前自测/检查（测试运行、lint、断言） | 召回错误提交 vs 额外执行预算 + 假阳性拦截好提交（SBCO 的 verifier F1 gating 是同款权衡的 planning 域版本） | diff 限于 pre-submit 检查模块（新文件）+ 其调用点 | 中：新增 pre-submit 钩子 + 检查器接口 [估算：~120 行] |

**砍掉的两个组件**（工作令结论执行，理由修正见 OBJECTIONS 第 5 条）：env_execution（基础设施切换）、budget_control（单调旋钮 + 权衡已被 RRSI/SBCO 占用）。

**与既有工作的对齐**：新五组件 ⊂ RRSI 的 K 集（prompt/tools/memory/context/skills/subagents）∪ ModularRSI 五模块 ∪ CCI 五组件——E1/E2 的组件粒度可与三者直接对话。

---

## T3.3 载体与 OOD

**主载体**：mini-SWE-agent v2（组件面如上）。
**E4 第二 harness 家族**（n>5 证明 C³A 可扩展性）：**SWE-agent（完整版）**——其 harness 组件数天然 >5（agent-computer interface 的工具集、模板系统、history processor、过滤策略、lint/parse 反馈环——arXiv:2405.15793 已核实）。理由：同团队血缘（组件概念同源可比）、n≈7–8（超出 mini 的 5）、文档化组件边界。备选：自研轻量 Terminal-Agent（n=6）——不推荐（toy 质疑）。

**OOD 域（≥1 个非代码非终端）**：
1. **BFCL multi-round 子集**（工具调用域；Beyond Prompts/PRISM 2609.05736 用其主战场——直接可比其 +14.2pt 基线，已核实）；
2. WebArena-Infinity（浏览器域；Evo-Harness 2608.15071 使用，已核实）——列为可选第二 OOD，浏览器环境工程量大 [估算：+1 周]，仅当 BFCL 差异化不足时启用。
3. 跨域 terminal（Terminal-Bench 子集）保留为主 OOD（与 RRSI/AHE 直接可比）。

**任务源纪律**：进化/归因任务 = 自建脚本任务池 + SWE-bench Lite 训练半区，与全部评测集 benchmark-disjoint（ModularRSI 2000 任务思想的缩微版；防 HDA 所测 54% overfitting）。

---

## 附：单价核实的待办（阶段 1 前完成）

上表 $ 全部为数量级 [估算]。阶段 1 启动前需核实并代入：DeepSeek-V3 / GPT-5-mini / Qwen3.8-27B(自托管折算) 三档的当前官方定价页（本阶段未 fetch 定价页——避免把未核实数字写进表）。token/run 的分布（脚本任务 0.5–2k）也需在 E1 缩微版首日实测校准 10 个 run 后回填。
