# 第三轮学习与等预算对照

**中断披露：seed43 O48仅保存46/48步，无最终adapter/summary/退出码；seed44未启动。没有重训，部分轨迹不加入配对结果。只有seed42完整，不能支持跨seed稳定性或显著性主张。详见INTERRUPTION_STATUS.json与RESEARCH_CONCLUSION.md。**

完整配对seeds=[42]。全部完成产物8次；不完整seed不混入配对均值，原始失败/部分日志保留。Stage A及GPU检查通过后按预设运行，无调参。

## 全部主实验

| seed | 臂 | updates | conditions | initial J | final J | ΔJ | 自身预算nAUC | 秒 | 熵bits | allocated/reserved GiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 42 | O48 | 48 | 192 | 0.074675 | 0.086967 | +0.012292 | 0.079168 | 61.6 | 0.921527 | 2.034/2.113 |
| 42 | S48 | 48 | 384 | 0.074675 | 0.092896 | +0.018221 | 0.085201 | 56.1 | 0.931213 | 2.034/2.113 |
| 42 | F48 | 48 | 576 | 0.074675 | 0.091516 | +0.016841 | 0.079572 | 54.0 | 0.970819 | 2.034/2.113 |
| 42 | O144 | 144 | 576 | 0.074675 | 0.154365 | +0.079690 | 0.103606 | 173.2 | 0.952830 | 2.034/2.115 |
| 42 | S72 | 72 | 576 | 0.074675 | 0.112279 | +0.037605 | 0.095320 | 77.3 | 0.929006 | 2.034/2.113 |

自身区间nAUC不能跨不同终点直接排名。以下配对AUC仅在两条曲线实际共同区间做分段线性梯形积分，无外推。equal48updates比较的终点J为同更新，不是同条件；其AUC共同区间O/F为192、S/F为384。equal576conditions比较才是576条件区间。

## 逐seed配对差：F减对照

| seed | 对比 | 共同条件区间终点 | Δfinal J | Δcommon nAUC |
|---:|---|---:|---:|---:|
| 42 | equal48updates_F-O | 192 | +0.004549 | -0.013344 |
| 42 | equal48updates_F-S | 384 | -0.001380 | -0.012250 |
| 42 | equal576conditions_F-O | 576 | -0.062848 | -0.024035 |
| 42 | equal576conditions_F-S | 576 | -0.020763 | -0.015748 |

## 三种方法共同区间汇总

| 控制组 | 横轴 | 共同终点规则 | 各seed的共同终点 | O nAUC均值 | S nAUC均值 | F nAUC均值 |
|---|---|---|---|---:|---:|---:|
| equal_updates | conditions | 每seed取三臂实际共同终点 | 192.00 | 0.079168 | 0.077906 | 0.065824 |
| equal_updates | optimizer_updates | 每seed取三臂实际共同终点 | 48.00 | 0.079168 | 0.085201 | 0.079572 |
| equal_updates | wall_seconds | 每seed取三臂实际共同终点 | 54.05 | 0.077897 | 0.084325 | 0.079529 |
| equal_budget | conditions | 每seed取三臂实际共同终点 | 576.00 | 0.103606 | 0.095320 | 0.079572 |
| equal_budget | optimizer_updates | 每seed取三臂实际共同终点 | 48.00 | 0.079168 | 0.085201 | 0.079572 |
| equal_budget | wall_seconds | 每seed取三臂实际共同终点 | 54.05 | 0.078141 | 0.084680 | 0.079529 |

wall-time AUC每seed的共同时间长度不同，是描述性效率读数，不是完全匹配GPU计算；监控间隔之间采用预设线性插值。O144/S72与短臂复用相同初始化及随机流，不能当作额外独立seed。SDPA backward非确定性仍限制位级复现。完整逐state、逐checkpoint q与entropy见state_probabilities.csv。

![Equal updates](D:/Proj/harness-rsi/round3_credit_assignment/equal_updates.png)

![Equal budget](D:/Proj/harness-rsi/round3_credit_assignment/equal_budget.png)

## 边界

等步数与等评价预算必须同时解释；便宜的合成reward不是真实API成本。无付费API、真实Harness、GRPO附加臂、模型扩大或参数搜索。历史全部哈希保留检查见AUDIT.json。数学方差不能直接等同共享LoRA参数方差；最终机制判断见RESEARCH_CONCLUSION.md。
