"""Write failure report and partial curves from saved JSON only."""
import json
from pathlib import Path
BASE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
summary=read(BASE/'execution/summary.json');audit=read(BASE/'STOP_AUDIT.json')
assert summary['status']=='STOP_NO_RETRY' and audit['status']=='PASS_STOP_AND_PARTIAL_ACCOUNTING_ONLY'
curves=[json.loads(s) for s in (BASE/'execution/seed42/EXACT_J/curve.jsonl').read_text().splitlines()]
gate0=read(BASE/'execution/seed42/EXACT_J/probe0/gradient_gate.json')
gate=read(BASE/'execution/seed42/EXACT_J/probe16/gradient_gate.json')
cpu=read(BASE/'execution/cpu.log');events=read(BASE/'execution/windows_event2004.json')
out=BASE/'analysis';out.mkdir(exist_ok=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
x=[p['update'] for p in curves]
axs[0].plot(x,[p['J'] for p in curves],marker='o');axs[0].set(title='Exact expected return (partial)',xlabel='Completed updates',ylabel='J')
axs[1].plot(x,[p['min_correct_probability'] for p in curves],marker='o');axs[1].set(title='Minimum correct probability',xlabel='Completed updates',ylim=(0,1))
axs[2].plot([0,16],[gate0['relative_l2'],gate['relative_l2']],marker='o');axs[2].axhline(.05,color='red',ls='--',label='stop threshold');axs[2].legend();axs[2].set(title='Gradient reconstruction gate',xlabel='Pre-update checkpoint',ylabel='Relative L2')
fig.suptitle('STOP at t=16 gate; 16 updates completed; no CE or later seeds')
for ext in ('png','svg'):fig.savefig(out/f'partial_curves.{ext}',dpi=130)
plt.close(fig)
text=f'''# 六小时多 seed 实验：检查失败后停止

**STOP。本轮未完成，不构成CE/Exact-J长训练或多seed对照结果。**

按用户批准顺序，先实现并完成CPU检查，再检查内存准入并运行seed42。预先规定的梯度一致性门槛在更新前t=16失败；整个序列立即停止，没有重试、放宽阈值或扩大规模。

## 停止原因

| 检查点 | 重建梯度相对L2 | 上限 | 余弦 | 下限 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| t=0，更新1之前 | {gate0['relative_l2']:.9f} | 0.05 | {gate0['cosine']:.9f} | 0.995 | 通过 |
| t=16，更新17之前 | {gate['relative_l2']:.9f} | 0.05 | {gate['cosine']:.9f} | 0.995 | L2失败，停止 |

这里比较真实联合八前向/一次反向得到的loss梯度，与八项margin梯度按解析权重重建的loss梯度。两项门槛必须同时满足，余弦通过不能抵消相对L2超限。更新17的联合反向和逐项求导已经完成，但**optimizer.step未调用**，因此只有16次真实参数更新。

这是数值一致性检查失败；没有记录到CUDA/OOM或NaN失败。尚未区分误差来自低精度/联合与分开反向路径、非严格确定性或实现细节的多少，不能未经进一步检查直接指定根因，也不能把5%工程门槛改成6.1%后继续。

## 完成与未完成预算

| 项目 | 实际 |
| --- | ---: |
| 基座加载 | 1 |
| 真实优化器创建 | 1 |
| 已完成参数更新 | **16 / 3072上限** |
| 已完成顶层pair forward | 200 |
| 已完成完整模型backward | 33 |
| logit-only导数检查 | 17 |
| 监测点 / CPU toy reward枚举 | 6 / 96 |
| 输入token | 14700 |
| CPU历史映射 | 4，仅t=0 |
| 完整训练臂 / 完整配对seed | **0 / 0** |
| CE / seed43 / seed44 | 未启动 |
| 完整性审计后自动重试 | 0 |

CPU toy验证另执行5次小向量优化器更新，不是Qwen训练；期间CUDA未初始化。CPU AdamW公式最大误差为{cpu['adam_formula_max_error']:.3g}，float32位移核对通过；真实首步AdamW位移核对也通过。完整CPU记录保留于cpu.log。

整轮执行{summary['elapsed_seconds']:.2f}秒后停止，远低于六小时上限。seed42初始提交余量54.681477 GiB，最低采样余量{audit['minimum_sampled_commit_headroom_gib']:.6f} GiB。Windows event2004查询{events['status']}，事件数{events['event_count']}。launcher与worker均exit1；所属进程组已确认退出，未启动后续seed。资源无压力不改变数值检查的停止条件。

## 部分学习结果与机制限制

seed42 Exact-J从J={curves[0]['J']:.12f}到第16步J={curves[-1]['J']:.12f}，最低正确动作概率为{curves[-1]['min_correct_probability']:.9f}。这只是中断前的部分轨迹，没有512步终点，也没有同seed CE配对。不得补全其余时间点、计算伪配对平均或据此判断长时间训练优劣。

![部分曲线与失败门槛](analysis/partial_curves.png)

t=0的H/M0/V0/MV0具有相同零历史，主要验证公式和记录路径。t=16在非零历史映射之前停止，因而本轮**尚未完成非零AdamW历史影响的有效对比**。不把失败点的重建梯度或未计算的历史映射写成机制证据。旧Exact-J48端点结论依然是此前独立实验的局部证据，不能替代本轮缺失数据。

## 权重、日志与保留情况

- 最新完整可审计训练状态：`execution/seed42/EXACT_J/probe16/before.pt`。包含第16次更新后的LoRA权重、step16的一阶/二阶矩、RNG和原始梯度；CPU只读加载核对step均为16。
- 最新权重张量哈希：`{audit['saved_weights_at_update16_sha256']}`，与steps.jsonl第16步after哈希一致。
- 第0、1步权重/状态、两处逐项梯度数组及原始联合梯度全部保留。本轮没有生成完成512步的最终adapter，不能标注为最终训练模型。
- [完整张量工件清单及SHA-256](execution/seed42/artifacts.jsonl)、[独立停止审计](STOP_AUDIT.json)、[失败栈与真实计数](execution/seed42/failure.json)、[监督器](execution/seed42/supervisor.json)、[全轮终态](execution/summary.json)、[逐操作日志](execution/seed42/events.jsonl)。
- [固定授权和源哈希](AUTHORIZATION.json)、[CPU日志](execution/cpu.log)、[实际训练步骤](execution/seed42/EXACT_J/steps.jsonl)、[全部监测点](execution/seed42/EXACT_J/curve.jsonl)。

旧待审核方案、旧报告、权重和日志均保留，冻结来源哈希检查通过。完整新权重/optimizer/梯度张量留本地，按批准方案向GitHub同步代码、完整文本日志、报告、图和大工件哈希。保存checkpoint不授权自动恢复。

## 建议

**本轮STOP；后续MODIFY。** 首先可另行安排仅使用本轮已有CPU数组的只读误差定位，核对真实与重建梯度的逐层/逐参数差异及符号稳健性，再决定数值方案是否需要修订。本报告不授权额外加载、求导、改变阈值或恢复训练。
'''
with (BASE/'REPORT.md').open('x') as f:f.write(text)
print('Saved partial report; no model operations')
