"""Report saved-vector calculations; no model or optimizer operations."""
import json
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
r=json.loads((BASE/'RESULTS.json').read_text());assert (BASE/'exit_code').read_text().strip()=='0'
assert r['status']=='PASS_SAVED_VECTOR_CERTIFICATES'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
rows=r['responses'];y=np.arange(8)
axes[0].errorbar([v['proxy_inner_product'] for v in rows],y,xerr=[v['cauchy_bound'] for v in rows],fmt='o',capsize=3,label='Proxy +/- Cauchy bound')
axes[0].scatter([v['joint_A_inner_product'] for v in rows],y,marker='x',color='red',label='Direct saved-vector product')
axes[0].axvline(0,color='gray',ls=':');axes[0].set(yticks=y,yticklabels=[v['pair'] for v in rows],xlabel='Inner product',title='Fixed G: signs survive measured mismatch');axes[0].invert_yaxis();axes[0].legend(fontsize=7)
for name,label in [('raw_spectrum','Raw Gram'),('unit_row_spectrum','Unit-row Gram')]:
    axes[1].plot(range(1,9),np.cumsum(r[name]['trace_fractions']),marker='.',label=label)
axes[1].set(ylim=(0,1.02),xlabel='Number of eigen-directions',ylabel='Cumulative trace fraction',title='Concentration, not exact rank');axes[1].legend(fontsize=8)
names=['constant','x','y','xy'];x=np.arange(4)
for j,offset in [('0',-.17),('1',.17)]:axes[2].bar(x+offset,[r['state_contrast_energy_fractions'][j][n] for n in names],.34,label='Component '+j)
axes[2].set(xticks=x,xticklabels=names,ylim=(0,1),ylabel='Frobenius energy fraction',title='Action-1 margin state contrasts');axes[2].legend(fontsize=8)
fig.suptitle('CPU analysis of fixed seed42 t=16 saved arrays; no new model operations')
for ext in ('png','svg'):fig.savefig(BASE/('robustness.'+ext),dpi=140)
plt.close(fig)
text=['# 现有向量的符号稳健性与状态对比','',
 '**仅CPU读取已有t=16数组。没有模型加载、前向、反向、参数更新或新增历史映射。**','',
 '本分析不重试已结束的GPU诊断，不恢复长训练，也不更改其5%门槛。输入A为已测联合loss梯度，G为已测未缩放margin梯度行，d_proxy=Σw_i*G_i，d_A=-A。','',
 '## 固定向量的确定性界','',
 '比较 `G_i·d_proxy` 与直接计算的 `G_i·d_A`。其差恰为 `G_i·(d_A-d_proxy)`，绝对值≤`||G_i||*||d_A-d_proxy||`。这是固定G下的向量不等式，不是统计置信区间，且不覆盖G本身的反向测量误差。','',
 '| 项 | 重建内积 | 与A的直接内积 | 仅用重建及误差界给出的区间 | 符号判定 |','| --- | ---: | ---: | --- | --- |']
for v in rows:text.append(f'| {v["pair"]} | {v["proxy_inner_product"]:+.6f} | {v["joint_A_inner_product"]:+.6f} | [{v["interval"][0]:+.6f}, {v["interval"][1]:+.6f}] | {v["certificate_from_proxy_only"]} |')
text += ['', '八项区间全部排除0，且其符号与直接内积一致。01/c0、10/c0仍为负，10/c1为正。这加强了**该t=16端点、这些固定向量**下存在相反方向的证据；不能据此宣布5%全局误差门槛已通过，也不能把另一Exact-J48端点的符号自动视为校验完成。','',
 '实际联合上升方向是已保存的向量d_A，但G_i是独立未缩放backward所得向量。在已观察到缩放非线性/数值路径差异的条件下，`G_i·d_A`不能未经有限步验证直接称为正确概率的真实方向导数。它同样不是AdamW实际位移：本次没有创建优化器或执行下一步。','',
 '## 八项梯度是否分散在许多方向','',
 f'原Gram前两个特征方向解释{r["raw_spectrum"]["top_two_trace_fraction"]:.6%}的trace；先将每行归一化后，前两方向仍解释{r["unit_row_spectrum"]["top_two_trace_fraction"]:.6%}。对应participation ratio约为{r["raw_spectrum"]["participation_rank"]:.6f}和{r["unit_row_spectrum"]["participation_rank"]:.6f}。八个特征值均为正，因此这里是能量集中，**不是精确rank=2**，更不是整个模型的容量上限。','',
 '将正确margin梯度按正确标签符号变为同一action1−action0梯度，再按四状态做正交Walsh变换。constant、x、y、xy四个对比的能量和等于原四行总能量。','',
 '| 组件 | constant | x | y | xy |','| --- | ---: | ---: | ---: | ---: |']
for j in ('0','1'):text.append('| '+j+' | '+' | '.join(f'{r["state_contrast_energy_fractions"][j][n]:.6%}' for n in names)+' |')
text += ['', '组件0目标为XOR，对应xy对比；组件1目标为1−y，对应y对比。两者的相关状态对比能量分别约1.410%和1.640%，共同方向各占约93%。这说明当前记录的局部梯度更多共享一个输出方向，提供了共同输出偏好漂移的候选几何背景；非共同方向不是0，且CE已改善全部八项，不能将其写成模型学不会XOR的证明。','',
 '![符号界、谱与状态对比](robustness.png)','',
 '## 对研究结论和下一步的影响','',
 '- 不应把6%总体失配一概解释为所有符号证据均无效；逐项需要显式误差界和直接向量校验。',
 '- 也不能因本点符号稳健，就证明Jacobians可对任意权重复用、消除原测量门槛或确认AdamW历史根因。',
 '- 当前可写入论文的是：固定参数点的梯度向量高度集中，共同方向与状态区分方向强度悬殊；其与训练效率的因果联系仍未被验证。它不是Full/Sparse参数梯度方差或等预算收益的新测量。',
 '- 如另审下一项真实参数更新，应预注册实际Δmargin/Δq与投影的差，并记录真实optimizer矩；不能把投影当作已执行的反事实训练。新增模型操作仍需遵守独立预算和停止边界。','',
 '输入SHA-256、全部Gram/谱、逐项界和源码哈希见 [RESULTS.json](RESULTS.json)，执行日志见 [cpu.log](cpu.log)，exit_code=0。原始.npy未复制或修改，原报告保留。','']
with (BASE/'REPORT.md').open('x') as f:f.write('\n'.join(text))
print('Saved fixed-vector robustness report')
