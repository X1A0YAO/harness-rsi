# Lead 复核笔记：He 2026 "Does Failure Feedback Direct Agent Self-Modification?" (arXiv:2610.14662)

## 基本信息（已核实 abs 页）
- 标题: Does Failure Feedback Direct Agent Self-Modification?
- 作者: Rong He（单作者）
- 版本: v1, 2026-10-10 提交，28 页 8 图 8 表，**附带全部代码+数据+复算脚本**（ancillary files 含 prereg 注册文件、factorial 实验数据、DGM 日志解析代码）
- 发表状态: 仅 arXiv (cs.SE)，未确认会议。
- 链接: https://arxiv.org/abs/2610.14662

## 核心发现（摘自 abstract 原文，逐句核实）
- 问题: 自改进 agent 用失败反馈修改代码/指令，但**选择后的增益不能证明"定向修复"（target-specific repair）或泛化**
- 方法: 定义 directedness = 比较修复随机选定目标失败 vs 修复父代其他失败的差异
- 结果 1（DGM 日志分析）: **145 个 DGM 公开日志中的合格修改里，未检测到目标特定的优势**——DGM 的失败反馈实际上不定向！
- 结果 2（受控 instruction-revision 实验，小开源模型）: 相关反馈可提升目标修复：预注册分析下，Qwen3-4B 目标反馈比匹配的同类别反馈高 20 个百分点；Phi-4-mini 的 7 点提升不显著
- 结果 3: **目标修复不必然带来 held-out 改进**；held-out 增益集中在"可识别、可修复失败机制"的场景（planted errors、自然 tool-interface failures）
- 结果 4: edit localization 与 regression screening 的收益因场景而异；8 步修订循环与 GEPA 的最终 held-out 准确率相近
- 建议: 评测应分开报告 target repair / transfer to related failures / held-out net change

## 对我们研究的价值（极高）
1. **H1 的最强动机证据**: 整体 reward + 自由文本失败反馈（DGM 式）被实证证明不产生定向修复——组件级反事实归因正是把"定向性"从运气变成机制的路径
2. **评测协议模板**: 其 directedness 指标（target repair vs others）、preregistration、factorial 设计（code/v2/factorial.py）可直接借鉴到我们的 Credit Assignment 消融
3. **风险预警**: "target repair did not reliably imply held-out improvement"——即使 H1 归因准确，也不保证端到端收益；实验设计必须包含 held-out 分离指标
4. 该文本身**没有提出组件级 credit assignment 方法**——它是诊断性/实证性工作（measurement paper），留下"如何让反馈真正定向"的方法空白 = 我们的位置

## 与 H1/H2 对照
- H1: 直接支持动机（现状归因无效），且提供了 directedness 度量工具；我们需在实验中复用/对比该指标
- H2: 结果 2 显示相关反馈对小模型（Qwen3-4B）有 20pt 定向增益——支持"训练小型 proposer 可以学会利用反馈"的可行性；GEPA 对比提示我们需与 GEPA 类 prompt 优化器比较
- 引用位置: Introduction 动机 + Related Work（evaluation/measurement 类）+ 实验协议设计
