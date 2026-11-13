"""Read saved finite analysis; generate a report/figure without recomputing experiments."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
assert not (BASE/'REPORT.md').exists()
data = json.loads((BASE/'results.json').read_text())
check = json.loads((BASE/'VALIDATION.json').read_text())
rows = data['aggregates']
methods = ('O','F','S','S_fixed_oracle','S_parent_oracle')
labels = ('Outcome','Full','Sparse uniform','Sparse state oracle','Sparse parent oracle')
colors = ('#009E73','#0072B2','#D55E00','#CC79A7','#E69F00')
fig, axes = plt.subplots(1,3,figsize=(16,5.2))
keys = ('within_state_trace','within_trace_times_nominal_cost','random_trace_times_nominal_cost')
titles = ('Conditional variance (balanced states)', 'Conditional variance × nominal cost',
          'IID state sampling: variance × nominal cost')
for ax,key,title in zip(axes,keys,titles):
    for idx,(m,label,color) in enumerate(zip(methods,labels,colors)):
        ax.bar([i+(idx-2)*.16 for i in range(7)], [r['methods'][m][key] for r in rows],
               width=.15,color=color,label=label)
    ax.set_xticks(range(7),labels=[r['policy'].replace('round2_','').replace('_seed','\ns') for r in rows],fontsize=8)
    ax.set_title(title,fontsize=10)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
axes[0].set_ylabel('Exact logit-gradient trace, G=4')
handles,names = axes[0].get_legend_handles_labels()
fig.legend(handles,names,loc='upper center',bbox_to_anchor=(.5,.91),ncol=5,fontsize=9)
fig.suptitle('Frozen-policy allocation bounds — oracle acquisition costs excluded',y=.99,fontsize=13)
fig.text(.5,.015,'IID-state panel is a counterfactual sampling design; historical training used balanced round-robin states.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.06,1,.84))
for ext in ('png','svg'):
    fig.savefig(BASE/f'allocation_bounds.{ext}',dpi=170)
plt.close(fig)

lines = ['# Sparse-LOO 组件采样能挽回多少梯度质量？', '',
'**结论：在这七个冻结策略点，仅优化独立组件抽样概率无法接近 Full-LOO 的条件梯度方差。**',
'即使免费知道两个组件的真实贡献，最优抽样也只消除均匀 Sparse 总条件方差的 1.92%–24.50%；',
'其余方差仍是 Full 的 4.36–16.07 倍。这是特定估计器族和 logit 坐标下的精确界，',
'不是所有单查询方法的下界，更不是神经网络学习效率结论。', '',
'## 范围与信息成本', '',
'使用第三轮保存的初始策略和第二轮 S0/S3 × seed42/43/44，共七个完整概率表。',
'所有策略、reward、训练参数和已有文件保持不变。一次 CPU 解析执行，G=4，',
'枚举 112 个父动作点与 7,168 个 Outcome 四父样本组合；336 次纯 CPU toy reward 函数计算',
'仅核对原始删除语义，不产生新 Executor 评估。GPU、模型加载、前向、反向、训练和付费 API 均为 0。',
'运行前边界见 [PLAN.md](PLAN.md)，可复现命令为 `bash credit_allocation_diagnostic_v1/run.sh`。',
'该命令拒绝覆盖已有输出；复现须使用另一个干净输出副本。绘图脚本只读已保存结果。', '',
'state oracle 知道每个状态下两个贡献的二阶矩；parent oracle 知道当前父动作的两个真实删除贡献。',
'它们使用额外完整信息，未训练或验证任何低成本预测器。在黑盒 Harness 中获取这些信息需要成本。',
'下表仍乘名义 Sparse 每组 8 条件，只是刻意乐观的成本下界诊断；不能当成实现后测得的成绩。',
'七个策略点不是七个独立训练 seed，本次也不报告显著性或新的学习曲线。', '',
'## 数学：保持同一个 HT 删除估计器', '',
'令 `h_j = (a_j − p_j(action=1)) δ_j` 为第 j 个 logit 坐标贡献；两个贡献方向正交。',
'给定父动作，Full 为 `(h0,h1)`，Sparse 以概率 `ρ_j` 返回 `h_j e_j / ρ_j`。',
'抽样概率作为固定选择设计，不对它求策略梯度，且各父样本的组件抽样独立。', '',
'```text',
'E_J[g_sparse | parent] = (h0,h1)',
'trace Cov_J(g_sparse | parent) = h0²/ρ0 + h1²/ρ1 − h0² − h1²',
'parent-optimal ρ_j = |h_j| / (|h0|+|h1|)',
'minimum conditional selection trace = 2|h0 h1|',
'state-fixed optimal ρ_j ∝ sqrt(E_parent[h_j²])',
'Cov(group Sparse | state) = Cov(group Full | state) + E_parent[Cov_J]/G',
'```', '',
'最优值由 Cauchy–Schwarz 得到；所有缓存点的概率及贡献非零，因此没有零概率除法问题。',
'按梯度范数进行重要性采样是既有方法，不是本项目的新算法；参见',
'[Katharopoulos & Fleuret, ICML 2018](https://proceedings.mlr.press/v80/katharopoulos18a.html)。',
'本项目新增的是在现有策略上量化这类采样改进的上限。', '',
'该下界只覆盖独立单组件 Horvitz–Thompson 抽样，不覆盖跨父样本相关/分层抽样、',
'改变基线、残差控制变量或新的奖励估计器。优化 logit trace 的概率不保证优化 LoRA 参数',
'trace；共享 Jacobian、范数裁剪、AdamW 和策略变化未在此模拟。', '',
'## 条件方差与采样上限', '',
'下表为四个状态条件 trace 的平均（G=4），不混入状态选择方差。', '',
'| 冻结策略 | Outcome | Full | Sparse 均匀 | state oracle | parent oracle | parent 相对均匀降幅 | parent / Full |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    vals=[r['methods'][m]['within_state_trace'] for m in methods]
    lines.append('| '+r['policy']+' | '+' | '.join(f'{v:.8f}' for v in vals)+f" | {100*r['parent_oracle_reduction_fraction_of_uniform_total']:.2f}% | {r['parent_oracle_to_full_trace_ratio']:.2f} |")
lines += ['', 'Full 到均匀 Sparse 的差额是组件选择噪声。parent oracle 只能消除这一差额的',
          '2.04%–29.63%，即 70.37%–97.96% 的选择噪声仍保留。这里的“仍保留”仅针对上述估计器族；',
          'Sparse 的总体期望梯度仍无偏，不能表述为永久丢失期望信息。', '',
          '## 名义评价成本与 seed 配对', '',
          'Outcome、Full、Sparse 每组名义训练条件为 4、12、8。以下乘积描述重复冻结策略',
          '梯度估计的渐近条件噪声成本，不含监控、模型计算与 oracle 信息获取，也不预测终点 J。', '',
          '| 冻结策略 | O ×4 | F ×12 | S ×8 | state oracle ×8* | parent oracle ×8* |',
          '|---|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append('| '+r['policy']+' | '+' | '.join(f"{r['methods'][m]['within_trace_times_nominal_cost']:.6f}" for m in methods)+' |')
lines += ['', '*oracle 获取成本排除。Full 的条件乘积在七点均最小。parent oracle 仅在 seed42 的',
          'S0、S3 两个端点低于 Outcome，初始及 seed43/44 四个端点仍高于 Outcome；因此即使',
          '忽略额外信息成本，也不能获得所有点的一致优势。这个点数统计不是独立重复的胜率推断。', '',
          '| seed | S0 parent-oracle 相对均匀降幅 | S3 同指标 | S3 − S0（百分点） |',
          '|---|---:|---:|---:|']
for seed in (42,43,44):
    pair=[next(r for r in rows if r['policy']==f'round2_{arm}_seed{seed}')['parent_oracle_reduction_fraction_of_uniform_total']*100 for arm in ('S0','S3')]
    lines.append(f'| {seed} | {pair[0]:.2f}% | {pair[1]:.2f}% | {pair[1]-pair[0]:+.2f} |')
lines += ['', '以上配对比较的是两种已训练策略上的解析噪声上限，不能当作改变采样方法后的训练配对收益。', '',
          '## 状态采样与预算解释', '',
          '真实的四状态独立 logit 表是 8 维，不能把不同状态的两个 logit 当成同一参数。',
          '对于另一个假想设计——每组独立均匀抽一个状态——所有估计器共享状态选择 trace：', '',
          '`T_state = E_s ||μ_s||² − ||concat(μ_s)/4||²`。', '',
          '随机状态总 trace 为条件 trace 均值加 `T_state`。增加每组条件成本也减少同预算',
          '状态样本数，因此应再乘各自成本。在这一假想设计下，Outcome 在七点均优于其他四项：', '',
          '| 冻结策略 | 状态选择 trace | O 总 trace ×4 | F 总 trace ×12 | parent oracle 总 trace ×8* |',
          '|---|---:|---:|---:|---:|']
for r in rows:
    vals=[r['methods'][m]['random_trace_times_nominal_cost'] for m in ('O','F','S_parent_oracle')]
    lines.append(f"| {r['policy']} | {r['state_selection_trace_8d']:.6f} | "+' | '.join(f'{v:.6f}' for v in vals)+' |')
lines += ['', '**历史第三轮采用平衡 round-robin 状态顺序，而非上述 IID 状态设计。**',
          '不能把随机状态面板解释为历史 Full 训练较差的原因。冻结策略下，每个状态各一组后',
          '平均的 8 维 trace 为条件 trace 均值/4，总条件成本是每组的 4 倍，二者乘积恢复前表。',
          '真实训练每步改变参数，不能把四步更新直接当成这个冻结策略平均估计器。', '',
          '![Allocation bounds](allocation_bounds.png)', '',
          '## 验证与限制', '',
          f"- 精确均值对解析梯度最大误差：{check['max_mean_error']:.3e}。",
          f"- 重新枚举的 O/F/S 协方差对历史数组最大误差：{check['max_archived_covariance_error']:.3e}。",
          f"- 中心差分最大误差：{check['max_finite_difference_error']:.3e}。",
          '- 所有 28 个状态策略点验证条件期望、协方差分解、选择协方差半正定和解析最优值；999 点概率网格独立交叉检查。',
          '- 输入哈希执行前后相同；缓存来源逐一核对；没有重新加载 adapter，本次只使用已有概率。',
          f"- 主分析 Python {check['python']}，计时 {check['elapsed_seconds']:.3f} 秒（不含 WSL 启动与绘图）；外层退出 0。",
          '- 缺少参数 Jacobian、实际自适应采样实现、信息获取成本和新训练轨迹，不推测相应收益。', '',
          '完整 per-state 概率、父动作贡献、协方差和 8 维矩阵见 [results.json](results.json)；',
          '哈希与误差见 [VALIDATION.json](VALIDATION.json)，原始标准输出见 [analysis.log](analysis.log)。', '',
          '## 研究决策', '',
          '**MODIFY：不把简单非均匀组件抽样当成当前主要修复路径。** 当前精确结果显示其改善',
          '上限有限，且需要额外信息。可以保留为后续方法的对照，但不据此扩展 GPU 种子或规模。',
          '优先解决宿主机资源限制后完成同模型正对照，确认接口能否学习状态条件策略；再判断',
          '是否值得研究具有独立验证信息流和成本核算的残差信用。',
          '本轮没有解除任何特定训练暂停，也没有启动真实 Harness。真实任务、冻结 Proposer 搜索',
          '对照、未见任务迁移和论文完整证据仍缺失，ACL 目标保持进行中。', '']
with (BASE/'REPORT.md').open('x',encoding='utf-8') as f:
    f.write('\n'.join(lines))
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(BASE.iterdir()) if p.is_file()}
with (BASE/'ARTIFACT_SHA256.json').open('x') as f:
    json.dump(manifest,f,indent=2)
print(json.dumps({'status':'REPORT_AND_FIGURE_RENDERED','matplotlib':matplotlib.__version__,'files_hashed':len(manifest)}))
