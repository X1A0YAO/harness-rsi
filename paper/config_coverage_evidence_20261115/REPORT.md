# 4开发题全配置覆盖：新增证据及路线更新

2026-11-15用户批准后一次执行，原数据/失败/权重不覆盖。4题按ID哈希从上一轮已见
24题固定，3个原support、1个原query；全部只作开发证据。CPU168项通过，REAL72
Executor/36完整新pipeline、一次基座加载、4475新token、567.303秒、0更新/反向/API/
模型重试。B线GPU数值检查未执行。

|Draft / Review|BASE|RECOMPUTE|UNITS|
|---|---:|---:|---:|
|BASE|2/4|2/4|2/4|
|QUANTITIES|2/4|2/4|1/4|
|EQUATION|2/4|2/4|2/4|

没有固定配置胜H0，H2的候选覆盖和原池内事后差距均0。逐题oracle3/4为用gold逐题
挑配置的开发上限，不能当可部署收益。QUANTITIES+RECOMPUTE在一题救回、另一题
回归，+1/−1交互互抵，不能把平均交互0说成无干扰。汤题9配置全错；35/36输出
strict合规，瓶颈不能只归为格式，也不能据4题判模型能力上限。

建议MODIFY，正式训练STOP。当前不优先增加同目录候选数量或改排序，也不立即把
oracle成功当可靠偏好/SFT样本。先设计有跨题稳定效用的任务/语义动作空间与验证
经验收集，再按证据选蒸馏、偏好或RL；组件反事实仍只是待检验候选，费用/偏差/
方差与真实数值工具都要单独验证。所有新模型实验另审，不自动启动。

详细[报告](../../bottleneck_diagnostics/config_coverage_20261115_v1/REPORT.md)、
[逐题解读](../../bottleneck_diagnostics/config_coverage_20261115_v1/INTERPRETATION.md)、
[资源终态](../../bottleneck_diagnostics/config_coverage_20261115_v1/FINAL_RUN_STATE.json)。
修改前路线完整副本保存在本目录，不覆盖原导师Word讨论稿。
