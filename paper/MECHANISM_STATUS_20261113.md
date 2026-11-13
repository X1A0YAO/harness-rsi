# 机制证据状态更新：2026-11-13

这是追加的当前状态，保留旧路线、旧证据清单及其冻结哈希；不是ACL论文完成声明。

| 问题 | 当前证据 | 尚缺什么 |
| --- | --- | --- |
| 同一1.7B是否能改善已知映射 | seed42 CE48的8项q全部改善且贪心全对；精确J=0.27933；Exact-J48的J=0.32075但3项退化 | 全八项高置信拟合、跨seed稳定性 |
| 共享参数冲突是否真实可见 | Exact-J48独立端点的两个XOR项：原J方向自项被负交叉项压过；CE/NoQ可局部翻转，但牺牲其他项 | 历史轨迹及有限步有效性，不把局部线性方向当训练效果 |
| AdamW历史是否解释旧退化 | 旧48步缺失矩和逐步位移；新六小时实验仅完成seed42 Exact-J16，t=16重建门槛失败后停止 | 非零历史对照尚未完成；不能用t=0零历史恒等检查代替 |
| 数值门槛为何失败 | 保存数组CPU分解：绝对误差近似不变，净梯度变小且抵消比增大；误差主要在LoRA B；全局缩放与CPU求和精度不足以解释 | 反向缩放路径、kernel/精度、非严格确定性等尚未区分 |
| 信用估计的方差优势是否值成本 | 既有数学/七个冻结策略点支持Full相对Sparse的条件方差改进；唯一完整seed42的等训练条件学习仍Outcome更高 | 多seed、总成本公平对比、实际参数/优化过程的可靠测量 |
| Proposer是否能迁移改进Harness | 仍只有受限四状态toy与既有数学/工程诊断 | 固定Executor真实编辑、独立任务测试、冻结Proposer同预算搜索基线与迁移实验，尚未获本轮执行授权 |

可支持的当前论文方向是“组件归因的方差收益与预算/优化收益并不等价，需同时计成本、参数几何与评价覆盖”；这是待继续检验的研究问题，尚不是已完成的普遍结论或创新性证明。不能将工程数值失败包装为S-CLOO无效定理，也不能将解析无偏/低方差包装成学习与迁移优势。

优先事项：用零更新、固定端点的小型路径诊断验证测量工具；当前长实验保持停止，不放宽已失败门槛。之后才审议新的轨迹协议。真实Harness和大规模投入仍需单独审核。

来源：[正对照](../bottleneck_diagnostics/resume_seed42_v1/REPORT.md)、[端点诊断](../bottleneck_diagnostics/endpoint_geometry_v1/REPORT.md)、[中断长实验](../bottleneck_diagnostics/optimizer_history_execution_v2/REPORT.md)、[已有数组CPU定位](../bottleneck_diagnostics/gradient_mismatch_cpu_v1/REPORT.md)、[待审核路径协议](../bottleneck_diagnostics/gradient_mismatch_cpu_v1/PATH_REVIEW.md)。
