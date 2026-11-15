# 2026-11-15 A/B线结果总览

用户已批准本次独立新题pilot与CPU数值检查；讨论稿的旧“尚未批准”状态不再适用于这些范围。未启动任何正式训练或独立GPU数值检查。

## A：独立新题、冻结模型效用

96条新执行完整pipeline，200请求、11639新token、1285.455秒，1次模型加载、0更新/反向/API/模型重试。8support+16query在评价前固定，旧题及重复排除，query选择前隔离。

|配置|support正确|query格式|query正确|相对H0救回/回归/净增益|
|---|---:|---:|---:|---|
|H0|5/8|15/16|11/16|参考|
|H1|6/8|14/16|9/16|{'rescues': 1, 'regressions': 3, 'net': -2}|
|H2|5/8|15/16|10/16|{'rescues': 0, 'regressions': 1, 'net': -1}|

接口筛查：True；H2前瞻探索信号：False。这些不是统计显著性或训练准入。单seed、有限操作目录、费用不等；未证明学习/等预算方法优劣/迁移。

A详情与逐题/全部费用：[REPORT.md](REPORT.md)、ANALYSIS.json、完整请求/响应/trace/资源日志。新query此后属于开发证据，不能当最终测试。

## B：CPU数值检查单独记录

CPU耗时3.766秒，peak RSS143000KiB；fp64行求和误差1.04e-16、有限差分误差4.32e-11，通过≤1e−8。
保存数组仍复现B/A误差3.96967858%、C/A误差6.03825316%。参数顺序/shape/实际float32上游权重/reduction与合成loss scaling核对未消除此失配。完整双logit上游残差缺失，不能推测。

B详情：[CPU报告](../training_numerics_cpu_20261115_v1/REPORT.md)。独立GPU待审方案最多32 pair前向、18参数反向、1logit导数、1加载+1快照安装、600秒、0更新，不借用A预算；未执行。

## 建议

MODIFY；正式训练STOP。A的实际格式与收益决定是否值得扩大独立验证，不能替代B；B CPU数学通过不能宣称真实NF4路径修复或证明任务有效。先审阅两线证据，再决定新的具体小诊断；不自动恢复旧六小时矩阵。

所有旧数据保留；v1数据准备失败及v2修复单独保留，没有失败GPU模型重试。完整归档含这两个准备版本和B线报告，不上传模型缓存/旧adapter/大梯度数组。资源账本FINAL_RUN_STATE.json及flow/ledger.jsonl，源码/data/授权封存与逐token根调用守恒有效。GitHub提交/远端SHA核验见本地SYNC_RECEIPT.json。
