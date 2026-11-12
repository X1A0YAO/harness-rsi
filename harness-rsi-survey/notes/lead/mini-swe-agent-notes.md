# Lead 复核笔记：mini-SWE-agent

## 基本信息（已核实）
- 仓库: https://github.com/SWE-agent/mini-swe-agent （当前为 **v2**，README 有 v2 迁移指南；v1 在 v1 分支）
- 团队: Princeton & Stanford（SWE-bench/SWE-agent 原班人马，John Yang, Carlos E. Jimenez 等）
- 定位: "The minimal AI software engineering agent"——约 100 行的 agent 类（src/minisweagent/agents/default.py）+ 环境/模型/run 脚本
- 论文状态: 仓库 README 的引用指向 **SWE-agent 论文 (arXiv:2405.15793, NeurIPS 2024)**，而不是 mini-SWE-agent 自己的独立论文。mini-SWE-agent 本身是否有单独论文：**未确认**（docs 站 mini-swe-agent.com 未见独立 paper 链接；应标注"工具论文/无独立论文（未确认）"）。

## 架构事实（已核实 README + docs + 代码树）
- Agent 只有 bash 一个工具，不用 tool-calling 接口也可运行（text-based）
- 完全线性 history：trajectory == 传给 LLM 的 messages（README: "Has a completely linear history ... Great for debugging & fine-tuning"）
- 动作用 subprocess.run 独立执行（无状态 shell 会话）
- v2 组件: src/minisweagent/agents/default.py, interactive.py; environments/(local, docker, singularity, bubblewrap, contree, swerex_docker, swerex_modal); models/(litellm, openrouter, portkey, requesty + utils/actions_text, actions_toolcall, actions_toolcall_response —— 支持 text 和 toolcall 两种动作模式); run/(mini CLI, swebench 批量, swebench_single, programbench, inspector 轨迹浏览器)
- 配置: YAML config 文件 + 全局配置（docs/advanced/yaml_configuration.md）——**system prompt / step constant / step limit / 安装模板等都在 config 中**，这使它适合作为"被改进对象 harness"
- 性能: >74% SWE-bench Verified（README）；被 Ramp SWE-Bench、DataCurve DeepSWE 采用为评测 harness
- 明确研究定位（README "Should I use SWE-agent or mini-SWE-agent?"）: "You are doing FT or RL and don't want to overfit to a specific agent scaffold" —— 社区已把它当作 FT/RL 的标准轻量 harness

## 对我们研究的意义
1. **作为 H_H（被改进 harness）的理想载体**: 组件边界清晰（prompt 模板 / 模型接口动作模式 / 环境沙箱 / 步数与上下文截断策略 config），线性 trajectory 使失败分析容易；YAML config = 天然的组件化参数空间
2. **作为执行环境**: subprocess.run 独立执行 + docker 沙箱使反事实干预实验（同一任务、同 seed、只改一个组件）可复现
3. 与 RRSI 的关系: RRSI 的 coding 域用的是 Terminus-2（harbor）+ git worktree 编辑；mini-SWE-agent 更轻、更可控，适合学术预算下的组件级归因实验
4. 注意: mini 本身**不含任何 self-improvement 机制**——它是静态 harness；我们的改进循环须自建（可参考 RRSI 的 Domain adapter 模式：harness_path + SKILL.md/PATTERNS.md + rrsi.json）

## 组件划分建议（用于 H1 实验，源自其 config 面与代码结构）
- h1 system prompt / 安装模板（config: system_template, instance_template, action_template, step_limit 等 YAML 键，未逐键核实——标注：具体键名以 docs/advanced/yaml_configuration.md 为准）
- h2 动作接口模式（actions_text vs actions_toolcall vs actions_toolcall_response）
- h3 上下文管理（线性 history + 截断/压缩策略；README 提及 interleaved thinking 支持）
- h4 环境/执行（local vs docker vs swerex；subprocess.run 语义）
- h5 步数/预算控制（step_limit, cost_limit 类配置）
- 未确认项: v2 config 的完整键列表未逐一核对；ProgramBench 细节未读。
