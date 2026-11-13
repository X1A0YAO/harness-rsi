# 从二值动作到序列动作：score、EOS与回退的精确检查

**数学合同通过；十种估计器并非都在估计同一个梯度。没有运行模型或训练。**

一次固定CPU枚举0.5609秒，27策略点、675原始序列对、7668带权估计器结果，2843
控制包含逐对/逐矩阵身份与源检查。无随机采样、tokenizer、Torch、LM、GPU、真实
任务评分、backward、更新、付费API或重试。人工reward表与所有策略仅在新目录，
未修改旧reward或训练文件。[摘要](RESULTS_SUMMARY.json)与[预注册计划](PLAN.md)。

## 人工序列策略与解析目标

给定同一固定上下文，两个槽位独立采样、共享五维参数：第一步的三个softmax
logit，以及A/B分支第二步终止概率q_A/q_B的logit。每槽位只有五条原始轨迹：

| raw序列 | 概率 | 映射后的动作 | 合法 |
| --- | --- | --- | --- |
| EOS |p_E |父P |否，空提议回退 |
| A EOS |p_A q_A |G |是 |
| A C EOS |p_A(1-q_A) |G |是，与上一行合并 |
| B EOS |p_B q_B |B |是 |
| B C EOS |p_B(1-q_B) |父P |否，固定回退 |

第三步EOS在此人工树中是概率1的固定事件，score为0；第一/二步EOS是学习中的
随机选择，其score必须保留。这不等同于真实decoder长度上限处额外强插EOS。
G的两条raw路径模拟多对一canonical映射，父的两个raw来源模拟逐组件回退。
这是人工符号策略，**不是自然语言语义映射或模型生成率的测量**。

有效动作概率m=(p_E+p_B(1-q_B),p_A,p_B q_B)。固定对称utility表见PLAN，目标
J=m^T R m，通过m的解析导数计算共享参数梯度。因为m不含q_A，真实q_A-logit
梯度恒为0。枚举三组第一步概率、q_A/q_B各0.2/0.5/0.8，共27个预设点。

## 结果：Full/Sparse相等仍可能一起偏离目标

| 估计器 | 等于解析目标的策略点 | q_A方向非零的点 |
| --- | ---: | ---: |
| Outcome raw整段score之和（无RLOO基线） |27/27 |0 |
| Full raw整段score之和 |27/27 |0 |
| Sparse raw score +HT |27/27 |0 |
| Full按各自raw token长度平均score |0/27 |27 |
| Sparse平均token score +HT |0/27 |27 |
| Full遗漏学习中的EOS score |0/27 |27 |
| Full用canonical代表轨迹score替换raw score |0/27 |27 |
| Full只mask无效组件且分母固定 |27/27 |0 |
| Full丢掉含无效组件的整个bundle并按接受数归一化 |0/27 |0 |
| Full使用精确有效分布的score（oracle） |27/27 |0 |

Outcome这里是单bundle REINFORCE，**不是已有G4 Outcome-RLOO**，不能用其方差
直接重排旧方法。所有bias均针对原无条件回退目标J；丢bundle不只改变样本量，
也改变条件分布，不能将其结果称为同一目标梯度。

逐bundle验证Sparse期望等于对应Full，raw和错误的token平均两种情况都成立。
五维协方差也均满足

    Cov(Sparse)-Cov(Full) = E[(h_0-h_1)(h_0-h_1)^T].

右边半正定。因此“Sparse正确恢复Full”以及“Full方差更低”可在**错误目标**上
同时成立，不能据此单独验证学习梯度。此点不否定旧独立二值toy的无偏结论。

## 可直接手算的长度方向

取第一组p=(0.2,0.5,0.3)，中间q_A=q_B=0.5（case4，不按最大效果挑选）。
J=213/400，真实共享梯度为

    (-59/1000, 43/200, -39/250, 0, -27/800).

令D=E_other[R(G,other)-R(P,other)]，此点D=29/80。q_A-logit的估计均值为：

| score用法 | 解析表达式 | case4 |
| --- | --- | ---: |
| raw整段sum |0 |0 |
| 按raw token长度取均值 |p_A q_A(1-q_A)D/3 |29/1920≈0.015104 |
| 丢EOS score |-2 p_A q_A(1-q_A)D |-29/320=-0.090625 |
| G统一用A EOS代表轨迹score |2 p_A(1-q_A)D |29/160=0.18125 |

这些是平均估计本身的偏差，不是Monte Carlo噪声；27点都由独立闭式核对。
平均token score下，即使表示成某种长度加权目标，原Full baseline仍会产生
E[b*u/L]项，一般不为0，不能直接称为对原任务收益无偏。

case4的Full/Sparse raw协方差trace分别1129199/16000000与2261983/16000000。
它们是此固定人工策略的单bundle统计，不含任何真实评价成本、G4基线、clipping、
AdamW或学习路径；不构成成本效率/模型训练结论。

## 哪种canonical score确实有效

若有效动作e=M(raw)的概率能够精确求和，正确score为

    grad log P(e) = E[grad log P(raw) | M(raw)=e].

本人工树只有五条路径，可直接算出它。Full使用该条件score仍无偏，且协方差
满足Rao-Blackwell分解；逐矩阵验证RawCov-InducedCov等于对应残差外积的期望。
case4诱导score的trace为571699/16000000，低于raw的1129199/16000000。

这是**oracle身份检查**，不是可免费计算的语言模型边际分布，更不是新算法。
对canonical文本重新分词/前向得到一个代表序列的概率，一般不是所有raw前像的
概率总和；该错误在case4产生上述0.18125的虚假长度方向。

逐组件回退时，无效组件的事实动作已是父，故它自己的删除信用恰为0；仅将这个
分量置0、保持固定分母，本例逐样本等于Full。若整个bundle有一组件无效就丢弃，
会连带删除另一组件本来有效的信用。case4只接受169/400的概率质量，均值已偏；
全部27点均有偏。不能把“mask无效组件”与“丢弃/重抽无效候选并改分母”混为一谈。

## 复现、保存与下一步

[独立只读审计](AUDIT.json)从675条已存atom重新用中心化公式计算270张完整5x5
协方差/均值，并核对长度方向闭式；1.0163秒，不再次枚举政策或调用奖励。
[完整无损日志](COMPLETE_EXACT_LOGS.zip)56,868字节，包含RESULTS的全部27点矩、
2843控制名、每个估计器atom、attempt/终态与源hash；成员SHA逐项通过。大JSONL/
原始JSON留本地，GitHub提供同字节zip与小摘要，不删历史数据。

建议将[序列信用合同](SCORE_CONTRACT.md)用于后续实现评审。当前实际Qwen的cached
概率/反向精度、KL/PPO更新、吞吐、合法指令率、学习和迁移仍未验证。本数学gate
不恢复旧16步训练，不解释6.04%重建失配，不授权模型加载或额外GPU。今夜仍只做
离线工作；GO仅限完善可审阅协议，模型/RL建议保持MODIFY。
