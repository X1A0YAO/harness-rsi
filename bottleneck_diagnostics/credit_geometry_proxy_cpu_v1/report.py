"""Render the completed CPU proxy result without rerunning its enumerator."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).resolve().parent;r=json.loads((B/'RESULTS.json').read_text())
assert r['status']=='PASS_FIXED_LINEAR_MAP_PROXY' and (B/'exit_code').read_text().strip()=='0'
for n in ('REPORT.md','cost_geometry.png','cost_geometry.svg'):assert not (B/n).exists(),n
A=r['aggregates'];row=lambda metric,m:next(x for x in A if x['metric']==metric and x['method']==m)
metrics=['identity_logit','diagonal_saved_map','saved_shared_map'];methods=['O','F','S','P']
colors=['#009E73','#0072B2','#D55E00','#CC79A7']
fig,axes=plt.subplots(1,2,figsize=(11.5,4.3))
for ax,key,title in zip(axes,['balanced_variance_times_conditions','IID_variance_times_conditions'],
                       ['Balanced four-state cycles','IID state selection (different design)']):
    for i,m in enumerate(methods):
        y=[row(mt,m)[key]/row(mt,'O')[key] for mt in metrics]
        ax.bar(np.arange(3)+(i-1.5)*.18,y,width=.17,color=colors[i],label=m)
    ax.axhline(1,color='black',linestyle='--',linewidth=.8)
    ax.set_xticks(np.arange(3),['Logit identity','Saved row norms','Saved shared map'])
    ax.set_ylabel('Variance x nominal conditions / Outcome');ax.set_title(title)
    ax.grid(axis='y',alpha=.2);ax.legend(ncol=4,fontsize=9)
fig.suptitle('Fixed theta16 linear-map proxy, not measured neural gradient covariance\nP uses saved-map parent-oracle information; its cost is optimistic',fontsize=11)
fig.tight_layout();fig.savefig(B/'cost_geometry.png',dpi=180);fig.savefig(B/'cost_geometry.svg');plt.close(fig)
shared={m:row('saved_shared_map',m) for m in methods}
ratio=lambda m,key:shared[m][key]/shared['O'][key]
p_s=1-shared['P']['conditional_trace_mean']/shared['S']['conditional_trace_mean']
L=['# 共享梯度几何下的信用方差成本：固定线性代理', '',
'**结论：在已有 seed42 t=16 向量组成的固定线性映射下，Full 的名义方差成本优势仍存在，均匀 Sparse 仍不如 Outcome。这个结论不等于实际 QLoRA 反向方差或学习效率。**', '',
'本次只读取已有概率、Gram 和审计锚点；无模型加载、GPU、前向、反向、参数修改、训练或付费 API。共枚举34,816个加权组估计，96次纯CPU toy reward调用校验删除语义；解析执行约'+f"{r['elapsed_seconds']:.3f}"+'秒。没有新 Executor 评估。计划见 [PLAN.md](PLAN.md)，代码、完整数值与日志均在本目录。', '',
'## 为什么补这个检查', '',
'早期七个策略点给出了 logit 空间的信用方差。共享参数将不同组件/状态映射到相关方向，仅凭 logit trace 不能推断参数 trace 排序。现在已有八个独立 margin 梯度的 Gram，可在不重新测量模型的条件下检验一个更接近参数几何的**线性代理**。这是新的单端点描述，不是补齐第三轮的其他 seed，也不是为旧学习对照生成缺失参数梯度。', '',
'## 定义、预算与校验', '',
'以正确动作margin为坐标，score为 `1[action=target]−q`。每state有四条独立父样本，O用其余三条return作baseline；F对两个组件做None删除；S独立均匀选择每条父样本的一个组件、乘2。P以当前父样本的真实信用与已保存行范数设 `rho_j ∝ |h_j| ||G_j||`，其中 `h_j=score_j*delta_j`。P只是有额外信息的oracle，不能当成可免费实现的方法。', '',
'对条件系数协方差Σ_s，固定映射的参数trace为 `tr(K_ss Σ_s)`，K为保存梯度的Gram。穷举每state256个父group及每group16个选择配置；S/P的选择期望逐组等于F。F协方差还与独立单父样本协方差除4核对；S/P减F均核对全方差公式和半正定性。', '',
f"精确均值与解析导数最大误差 {r['checks']['max_mean_error']:.3e}；条件选择均值最大误差 {r['checks']['max_conditional_sparse_mean_error']:.3e}；协方差恒等式最大误差 {r['checks']['max_covariance_identity_error']:.3e}。原24次已保存前向概率完全一致，输入SHA256全部通过。exit_code=0。", '',
'O/F/S/P每group的**名义训练评价条件**成本为4/12/8/8。该计算没有将既有梯度采集、监控、oracle信息获取成本视为已支付的公平算法预算；它只比较固定策略上理想重复估计的方差系数，不是全流程效率成绩。', '',
'## 名义成本结果', '',
'均衡四state各采一group再平均，variance为平均条件trace/4，成本为4倍group成本；两者乘积等于平均条件trace乘group成本。IID state每次随机选一个state，还要加上参数空间的跨state均值方差。两种采样设计不能混用：历史训练为均衡轮转，IID列不是解释旧学习差距的实测证据。', '',
'| 度量 | 方法 | 平均条件trace | 均衡周期 variance×cost | IID variance×cost |',
'| --- | --- | ---: | ---: | ---: |']
for mt in metrics:
    for m in methods:
        x=row(mt,m);L.append(f"| {mt} | {m} | {x['conditional_trace_mean']:.8f} | {x['balanced_variance_times_conditions']:.8f} | {x['IID_variance_times_conditions']:.8f} |")
L+=['',f"共享映射、均衡状态下，Full成本乘积是Outcome的 **{ratio('F','balanced_variance_times_conditions'):.3%}**（约{1/ratio('F','balanced_variance_times_conditions'):.2f}倍理想方差成本优势）；均匀Sparse是Outcome的 **{ratio('S','balanced_variance_times_conditions'):.3%}**。因此在这个代理点，共享几何没有消除Full优势，也没有让均匀Sparse优于Outcome。", '',
f"P相对均匀Sparse降低条件trace约 **{p_s:.2%}**，其名义成本乘积为Outcome的 **{ratio('P','balanced_variance_times_conditions'):.3%}**。这个约{1-ratio('P','balanced_variance_times_conditions'):.2%}的乐观优势很小；没有oracle信息获取成本，也没有任意权重数值误差界，不能称为可靠方法优势。P是为共享映射选的rho，因此在identity指标下不是对应的logit最优oracle。", '',
'![成本与几何](cost_geometry.png)', '',
'## 数学结论与神经网络测量必须分开', '',
'在固定G下，`E[g_S|parents]=g_F`与`Cov(S)−Cov(F)⪰0`经线性映射仍成立；这是原有条件期望性质的应用，不是新定理。然而本模型的独立未缩放反向向量重新加权后，对一个Exact-J方向有约6.04%重建失配。该单向量失配既不证明所有代理排序错误，也**不能作为所有随机信用权重的统一6.04%误差界**。', '',
'所以本报告不声称已测到真实参数梯度协方差。尚缺每种随机loss的真实联合反向或可验证的数值映射界，也未测裁剪后协方差、AdamW位移或有限步收益。trace还依赖参数坐标与度量，并非可迁移/学习效率的不变量。', '',
'## 对论文与下一步的约束', '',
'1. 单凭“共享参数会改变排序”不足以解释当前学习差距：在这个已有端点的线性代理中，Full的成本方差优势依然明显。此处不是历史F48参数点，不能据此排除它的其他机制。',
'2. 仅调组件采样概率最多得到这里的oracle下界；即使名义成本略好，也未覆盖额外信息和实际数值路径，暂不据此扩大训练。',
'3. 当前更有辨别力的下一项模型诊断应直接比较真实联合梯度产生的有限参数响应及历史/重置AdamW响应，避免把任意权重Jacobian复用设为已通过。仍须另行冻结具体预算与停止条件，当前没有执行。',
'4. 真实Harness、Proposer迁移、多seed与完整总成本曲线仍缺失；这些CPU结果没有完成论文目标，也不能替代对应实验。', '',
'完整输入、配置、逐state协方差及计数见 [RESULTS.json](RESULTS.json)。分析过程未更改reward、参数、旧日志、旧门槛或原始数组。']
with (B/'REPORT.md').open('x',encoding='utf-8') as f:f.write('\n'.join(L)+'\n')
print('Rendered CPU proxy report and two plots; no enumeration rerun or model operations.')
