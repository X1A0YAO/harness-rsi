"""Audit saved arrays, summarize and plot; never import Torch or load a model."""
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
RUN=BASE/'execution'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

def main():
    summary=read(RUN/'summary.json');r=read(RUN/'result.json')
    assert summary['status']=='PASS_ENDPOINT_DIAGNOSTIC' and (BASE/'launcher.exit_code').read_text().strip()=='0'
    assert summary['elapsed_seconds']<600
    auth=read(BASE/'AUTHORIZATION.json')
    assert all(sha(ROOT/p)==h for p,h in auth['source_sha256'].items())
    plan=read(ROOT/'bottleneck_diagnostics/exact_return_review_v1/PLAN.json')
    assert sha(ROOT/'bottleneck_diagnostics/exact_return_review_v1/PLAN.json')==auth['plan_sha256']
    assert all(sha(ROOT/p)==h for p,h in plan['source_snapshot_sha256'].items())
    assert all(sha(ROOT/p)==h for p,h in read(ROOT/'bottleneck_diagnostics/resume_seed42_v1/analysis/AUDIT.json')['input_sha256'].items())
    assert not summary['supervisor']['cleanup']['owned_group_present_after_cleanup']
    try:os.killpg(summary['supervisor']['pgid'],0)
    except ProcessLookupError:pass
    else:raise AssertionError('Worker process group present; inspect identity')
    counts=r['accounting']
    assert counts['model_loads']==counts['model_load_attempts']==counts['adapter_loads']==counts['adapter_load_attempts']==1
    assert counts['no_grad_forward_attempts']==counts['no_grad_forwards']==counts['grad_forward_attempts']==counts['grad_forwards']==8
    assert counts['top_level_forward_calls']==16 and counts['backwards']==counts['backward_attempts']==8
    assert counts['input_tokens']==1176
    assert all(counts[k]==0 for k in ('optimizer_creations','optimizer_updates','parameter_perturbations','evaluator_calls','paid_api_calls'))
    events=[json.loads(s) for s in (RUN/'events.jsonl').read_text().splitlines()]
    for kind in ('no_grad_forward','grad_forward','backward'):
        for suffix in ('started','completed'):assert sum(e['event']==kind+'_'+suffix for e in events)==8
    invariance=read(RUN/'parameter_invariance.json')
    assert invariance['before']==invariance['after']==plan['expected_adapter_parameter_hash']
    layout=read(RUN/'gradient_layout.json')
    assert sha(RUN/'gradients.npy')==layout['sha256']
    G=np.load(RUN/'gradients.npy',allow_pickle=False,mmap_mode='r')
    assert G.shape==(8,1605632) and G.dtype==np.float32
    K=np.zeros((8,8))
    for offset in range(0,G.shape[1],65536):
        block=G[:,offset:offset+65536].astype(np.float64)
        K+=block@block.T
    assert np.max(np.abs(K-np.array(r['gram'])))/max(float(np.max(np.abs(K))),1e-30)<1e-10
    for name,p in r['projections'].items():
        w=np.array(p['weights']);resp=K@w
        assert np.allclose(resp,p['response'],rtol=1e-10,atol=1e-12)
        assert abs(float(w@resp)-p['direction_norm']**2)/max(float(w@resp),1e-30)<1e-10
        cos=resp/(np.sqrt(np.diag(K))*p['direction_norm'])
        assert np.allclose(cos,p['cosine_response'],rtol=1e-10,atol=1e-12)
        assert p['sign']==['negative' if c < -1e-3 else 'positive' if c>1e-3 else 'near_zero' for c in cos]
    telemetry=[json.loads(s) for s in (RUN/'host_telemetry.jsonl').read_text().splitlines()]
    focus=[2,4,5];names=list(r['projections'])
    decision={name:{str(i):r['projections'][name]['sign'][i] for i in focus} for name in names}
    output=BASE/'analysis';output.mkdir(exist_ok=False)
    audit={'status':'PASS_SAVED_ARRAY_AUDIT','no_model_operations_in_analysis':True,
           'original_training_records_and_approved_plan_unchanged':True,'parameter_hash_unchanged':True,
           'owned_group_absent':True,'accounting':counts,'focus_signs':decision,
           'minimum_sampled_commit_headroom_gib':min(t['headroom_gib'] for t in telemetry),
           'telemetry_samples':len(telemetry),'audit_source_sha256':sha(Path(__file__)),
           'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in RUN.iterdir() if p.is_file()}}
    with (output/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['00/c0','00/c1','01/c0','01/c1','10/c0','10/c1','11/c0','11/c1']
    fig,ax=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    im=ax[0].imshow(r['gradient_cosines'],vmin=-1,vmax=1,cmap='coolwarm')
    ax[0].set(title='Per-pair margin-gradient cosine',xticks=range(8),yticks=range(8),xticklabels=labels,yticklabels=labels)
    ax[0].tick_params(axis='x',rotation=60);fig.colorbar(im,ax=ax[0],shrink=.8)
    vals=np.array([r['projections'][n]['cosine_response'] for n in names]).T
    im=ax[1].imshow(vals,vmin=-1,vmax=1,cmap='coolwarm',aspect='auto')
    ax[1].set(title='Cosine with weighted raw direction',xticks=range(4),xticklabels=['J','-CE','NoBonus','NoQ'],yticks=range(8),yticklabels=labels)
    for i in range(8):
        for j in range(4):ax[1].text(j,i,f'{vals[i,j]:+.3f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax[1],shrink=.8)
    fig.suptitle('Exact-J48 fixed endpoint; local geometry only; zero parameter updates')
    for ext in ('png','svg'):fig.savefig(output/('gradient_geometry.'+ext),dpi=140)
    plt.close(fig)
    text=['# Exact-J48 最小端点诊断报告','',
          '**执行与独立数值审计通过；本次参数更新为 0。**','',
          f'仅 seed 42、一个 Exact-J48 保存端点。加载基座一次、adapter 一次，16 次状态/组件前向、8 次 margin.backward、1176 输入 token，无优化器、无参数扰动、无 reward evaluator 或付费 API。总执行 {summary["elapsed_seconds"]:.2f} 秒，低于 600 秒；进程 exit 0 并已退出。',
          f'初始提交余量 {read(RUN/"first_admission.json")["headroom_gib"]:.4f} GiB，{len(telemetry)} 次采样中最低 {audit["minimum_sampled_commit_headroom_gib"]:.4f} GiB。PyTorch 峰值 allocated/reserved 为 {r["peak_allocated_bytes"]/1024**3:.4f}/{r["peak_reserved_bytes"]/1024**3:.4f} GiB。采样不是瞬时内存峰值证明。','',
          f'保存概率复现最大绝对误差 {read(RUN/"reproduction.json")["max_probability_difference"]:.3g}；加载后及求导结束的 LoRA 参数哈希完全相同。CPU 权重有限差分最大误差 {read(RUN/"CPU_GATE.json")["max_margin_fd_error"]:.3g}；Gram 对称相对误差 {r["gram_relative_symmetry_error"]:.3g}，直接方向范数与 Gram 计算最大相对差 {max(p["direct_gram_relative_error"] for p in r["projections"].values()):.3g}。从保存的原始梯度独立重算再次通过。','',
          '## 所有八项的局部响应','',
          '下表是正确动作 margin 梯度与相应原始加权参数方向的余弦。正值表示一阶局部提高，负值表示一阶局部降低；±0.001 内按预设规则记近零。这不是 AdamW 的实际下一步，也不是历史训练重放。','',
          '| 状态/组件 | J | -CE | NoBonus | NoQ |','| --- | ---: | ---: | ---: | ---: |']
    for i,label in enumerate(labels):text.append('| '+label+' | '+' | '.join(f'{r["projections"][n]["cosine_response"][i]:+.6f}' for n in names)+' |')
    text+=['','## 预先指定的三项退化动作','',
           '| 项 | J 自项 | J 其他项之和 | J 净响应 | J 判定 | -CE 判定 |','| --- | ---: | ---: | ---: | --- | --- |']
    for i in focus:
        p=r['projections']['J'];c=r['projections']['negative_CE']
        text.append(f'| {labels[i]} | {p["self_term"][i]:+.6g} | {p["cross_term"][i]:+.6g} | {p["response"][i]:+.6g} | {p["sign"][i]} | {c["sign"][i]} |')
    text+=['','![端点梯度几何](analysis/gradient_geometry.png)','',
           '公式为 K_ik=grad(m_i)·grad(m_k)，d=Σw_i grad(m_i)，响应 r=Kw。所有四种权重复用同一组八个梯度；NoBonus 只移除联合奖励系数，NoQ 只移除原 J 权重的额外 q 因子。权重、原始/归一化响应、自项及交叉项均保存在 result.json。没有把这些假设权重用于训练。','',
           '## 解释边界','']
    negative=[labels[i] for i in focus if r['projections']['J']['sign'][i]=='negative']
    flip=[labels[i] for i in focus if r['projections']['J']['sign'][i]=='negative' and r['projections']['negative_CE']['sign'][i]=='positive']
    text.append('关注项中，J 原始方向为负的项：'+('、'.join(negative) if negative else '无')+'。')
    text.append('J 负而 CE 正的项：'+('、'.join(flip) if flip else '无')+'。')
    if negative:
        text.append('这些项的正自项被负的交叉项压过，支持当前端点存在共享参数梯度干扰。它与原目标所有独立正确 margin 权重为正并不矛盾：共享参数使多个样本的方向相互影响。')
    else:
        text.append('本次端点未提供“当前原始 J 梯度仍在压低预定退化项”的证据。不能因此排除早期梯度几何、有限步长或 AdamW 历史，也不能认定某一个替代机制已被证实。')
    text.append('在本次实测端点，01/c0 与 10/c0 的 J 余弦响应分别为 -0.039244、-0.081649；CE 权重变为 +0.693923、+0.648082。NoQ 也分别变为 +0.743707、+0.700291，说明在固定几何上移除额外 q 因子能显著改变这两个纠错方向。NoBonus 则分别为 +0.045203、-0.002297：移除联合奖励只令其中一项转正，另一项仍在预设负阈值之外但很接近零；没有重复测量，不夸大这个微弱负号的稳定性。')
    text.append('第三个事先指定的退化项 10/c1 在四种权重下均为正，原 J 为 +0.479794。因此当前原始梯度的负向干扰不能解释该项此前的全部下降过程。历史下降与当前正响应可以同时存在，不能据此篡改历史结果或认定 AdamW 已被单独证实为原因。')
    text.append('CE/NoQ 的变化存在取舍：它们令组件 0 的 00、11 两个原本正确动作的局部方向转负；01/c1、11/c1 在四种权重下也都为负。四个候选方向都不是“全部八项同时改善”。不能将这次离线符号翻转直接包装为 CE 续训或改 reward 必定有效。不同权重方向已用单位范数和余弦比较，因此这两个符号翻转不是单纯乘一个全局学习率系数可产生的。')
    windows=read(RUN/'windows_event2004.json')
    text.append(f'Windows event2004 事后查询状态为 {windows["status"]}，事件数 {windows["event_count"]}。原始梯度文件 {r["gradient_file_bytes"]} bytes，显式管理的 CPU 分析数组峰值 {r["peak_managed_cpu_array_bytes"]/1024**2:.3f} MiB，均在预设上限内；此数组统计不是整个 Python/模型进程的 RSS。')
    text+=['实际训练含 AdamW 历史、预条件化和有限步长；原运行没有保存优化器矩和中间参数位移，因此不能将上述方向等同于第 49 步的实际更新，更不能证明前 48 步的唯一因果机制。本结果是固定 NF4/BF16 计算路径下的 autograd 局部几何，没有用参数扰动验证有限步响应。原 SDPA backward 的非严格确定性警告保留，单端点、单 seed 无统计显著性或泛化结论。',
           '建议 **MODIFY：先审核本端点证据，再决定是否需要另提优化器/轨迹诊断**。本次不增加端点、试探步、训练或种子。','',
           '## 记录','',
           '- [执行预算与终态](execution/summary.json)、[原始 Gram 与四种投影](execution/result.json)、[概率复现](execution/reproduction.json)。',
           '- [逐操作日志](execution/events.jsonl)、[worker stdout/stderr](execution/worker.log)、[资源日志](execution/host_telemetry.jsonl)、[事件查询](execution/windows_event2004.json)。',
           '- [独立审计](analysis/AUDIT.json)、[参数不变性](execution/parameter_invariance.json)、[梯度布局和 SHA-256](execution/gradient_layout.json)。',
           '- 原始 float32 梯度保留本地 `execution/gradients.npy`，不上传约 49 MiB 数组；可据布局、SHA-256 与审计脚本重算。旧实验和原待审核方案未覆盖。','']
    with (BASE/'REPORT.md').open('x') as f:f.write('\n'.join(text))
    print(json.dumps({'audit_status':audit['status'],'focus_signs':decision,'summary':summary,'gradient_sha256':layout['sha256']},indent=2))

if __name__=='__main__':main()
