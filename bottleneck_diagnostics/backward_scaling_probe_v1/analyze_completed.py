"""Independent saved-array audit and report; no Torch/model import."""
import hashlib,json,math,os
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1];RUN=BASE/'execution'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(4*1024**2),b''):h.update(v)
    return h.hexdigest()
manifest=read(BASE/'MANIFEST.json');r=read(RUN/'result.json');summary=read(RUN/'summary.json')
assert r['status']=='PASS_PATH_MEASUREMENT' and summary['status']=='PASS_DIAGNOSTIC'
assert (BASE/'launcher.exit_code').read_text().strip()=='0' and summary['elapsed_seconds']<600
assert all(sha(ROOT/n)==h for n,h in manifest['source_sha256'].items())
assert all(sha(ROOT/n)==h for n,h in manifest['input_sha256'].items())
assert all(sha(RUN/n)==h for n,h in r['data_sha256'].items())
assert not summary['supervisor']['cleanup']['owned_group_present_after_cleanup']
try:os.killpg(summary['supervisor']['pgid'],0)
except ProcessLookupError:pass
else:raise AssertionError('Owned group present; inspect identity')
c=r['counts']
assert c['model_loads']==c['model_load_attempts']==c['checkpoint_installs']==1
assert c['forwards']==c['forward_attempts']==24 and c['backwards']==c['backward_attempts']==17
assert c['logit_derivatives']==1 and c['input_tokens']==1764
assert all(c[k]==0 for k in ('optimizer_creations','optimizer_updates','reward_calls','paid_api_calls'))
events=[json.loads(s) for s in (RUN/'events.jsonl').read_text().splitlines()]
for event,count in [('forward_started',24),('forward_completed',24),('backward_started',17),('backward_completed',17)]:
    assert sum(v['event']==event for v in events)==count
phases=[v for v in events if v['event']=='path_completed']
assert [v['path'] for v in phases]==['A','B','C']
assert all(v['parameter_hash']==r['parameter_hash'] for v in phases)
expected_hash='267bac393839099c5323eb42d118582fe7313f833bb5279a4c6618c1d968408c'
assert r['parameter_hash']==expected_hash and r['parameter_hash_unchanged']
A=np.load(RUN/'A.npy',mmap_mode='r',allow_pickle=False)
B=np.load(RUN/'B_rows.npy',mmap_mode='r',allow_pickle=False)
C=np.load(RUN/'C_rows.npy',mmap_mode='r',allow_pickle=False)
assert A.shape==(1605632,) and B.shape==C.shape==(8,1605632)
assert A.dtype==B.dtype==C.dtype==np.float32
a=A.astype(np.float64);b=np.zeros_like(a);cc=np.zeros_like(a);w=np.array(r['weights'])
for start in range(0,len(a),65536):
    end=min(len(a),start+65536)
    b[start:end]=B[:,start:end].sum(0,dtype=np.float64)
    cc[start:end]=-(w@C[:,start:end].astype(np.float64))
assert all(np.isfinite(x).all() for x in (a,b,cc))
def metrics(v,u):return {'absolute_l2':float(np.linalg.norm(v-u)),
    'relative_l2':float(np.linalg.norm(v-u)/max(np.linalg.norm(u),1e-30)),
    'cosine':float(np.dot(v,u)/max(np.linalg.norm(v)*np.linalg.norm(u),1e-30))}
measured={'B_vs_A':metrics(b,a),'C_vs_A':metrics(cc,a),'B_vs_C':metrics(b,cc)}
for name,vals in measured.items():
    for k,val in vals.items():assert abs(val-r['metrics'][name][k])<=1e-12
ratio=measured['B_vs_A']['relative_l2']/measured['C_vs_A']['relative_l2']
signal=ratio<=.5;assert signal==r['backward_scaling_signal']
group={};off=0
for p in r['parameters']:
    n=p['numel'];sl=slice(off,off+n);off+=n
    key=('A' if 'lora_A' in p['name'] else 'B')+'/'+('q_proj' if 'q_proj' in p['name'] else 'v_proj')
    g=group.setdefault(key,{'A_energy':0.,'B_error_energy':0.,'C_error_energy':0.})
    g['A_energy']+=float(a[sl]@a[sl]);g['B_error_energy']+=float((b[sl]-a[sl])@(b[sl]-a[sl]))
    g['C_error_energy']+=float((cc[sl]-a[sl])@(cc[sl]-a[sl]))
assert off==len(a)
for g in group.values():
    g['B_relative_l2']=math.sqrt(g['B_error_energy']/max(g['A_energy'],1e-30))
    g['C_relative_l2']=math.sqrt(g['C_error_energy']/max(g['A_energy'],1e-30))
rows=[e['probabilities'] for e in events if e['event']=='forward_completed']
assert len(rows)==24
curves=[json.loads(s) for s in (ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/EXACT_J/curve.jsonl').read_text().splitlines()]
expected=np.array([v['probabilities'] for v in curves[-1]['states']]).reshape(8,2)
prob_error=float(np.max(np.abs(np.array(rows).reshape(3,8,2)-expected)))
assert prob_error<=1e-5
telemetry=[json.loads(s) for s in (RUN/'host_telemetry.jsonl').read_text().splitlines()]
out=BASE/'analysis';out.mkdir(exist_ok=False)
audit={'status':'PASS_SAVED_ARRAY_PATH_AUDIT','accounting':c,'metrics':measured,'B_C_error_ratio':ratio,
    'prespecified_halving_signal_met':signal,'groups':group,'max_probability_error':prob_error,
    'minimum_sampled_commit_headroom_gib':min(x['headroom_gib'] for x in telemetry),
    'parameter_hash_unchanged':True,'owned_group_absent':True,'no_model_operations_in_audit':True,
    'old_inputs_and_frozen_sources_unchanged':True,'raw_sha256':r['data_sha256'],
    'audit_source_sha256':sha(Path(__file__))}
with (out/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
errors=[measured[k]['relative_l2'] for k in ('B_vs_A','C_vs_A')]
axes[0].bar(['B: scale before backward','C: scale after backward'],errors,color=['steelblue','orange'])
axes[0].axhline(.05,color='gray',ls=':',label='historical training gate')
axes[0].axhline(.5*errors[1],color='red',ls='--',label='prespecified B halving criterion')
axes[0].set(ylabel='Relative L2 to joint path A',title='B improves, but does not halve mismatch');axes[0].legend(fontsize=7)
names=list(group);x=np.arange(len(names))
axes[1].bar(x-.16,[group[n]['B_relative_l2'] for n in names],.32,label='B vs A')
axes[1].bar(x+.16,[group[n]['C_relative_l2'] for n in names],.32,label='C vs A')
axes[1].set(xticks=x,xticklabels=names,ylabel='Group-relative L2',title='All LoRA parameter groups');axes[1].legend()
fig.suptitle('Fixed seed42 t=16 checkpoint; 24 forwards, 17 backwards, zero updates')
for ext in ('png','svg'):fig.savefig(out/('path_comparison.'+ext),dpi=140)
plt.close(fig)
resources=read(RUN/'windows_event2004.json')
text=f'''# 第16步快照的三条反向路径诊断

**执行与独立保存数组审计通过；预设“误差减半”信号未达到。0次参数更新，未恢复长训练。**

本次有独立用户批准，严格执行冻结的三路径方案。seed42，基座加载1次，第16步LoRA快照安装1次，24次pair forward、17次模型backward、1次logit-only导数检查，1764输入token。没有optimizer创建/step、参数扰动、reward evaluator、付费API或额外路径。总执行{summary['elapsed_seconds']:.2f}秒，低于600秒。

## 主要结果

| 比较 | 绝对L2 | 相对L2 | 余弦 |
| --- | ---: | ---: | ---: |
'''
for n,m in measured.items():text+=f'| {n} | {m["absolute_l2"]:.9f} | {m["relative_l2"]:.9f} | {m["cosine"]:.9f} |\n'
text+=f'''
A为联合八前向的真实loss梯度；B将同一实际float32权重在各margin反向前施加；C先反向未加权margin，再在CPU加权。B/C共享A所得detach权重，每条路径前恢复相同保存RNG；参数哈希在A/B/C之后完全相同。

B误差是C误差的 **{ratio:.6f}倍**，约降低{(1-ratio)*100:.2f}%。预设信号要求B≤C/2；本次{errors[0]:.9f}>{.5*errors[1]:.9f}，因此明确记为 **未达到**。不能事后改成“改善三成即成功”。

![三路径差异](analysis/path_comparison.png)

## 解释

1. 缩放前后路径的结果确实不同；B更接近A，但仍有约3.97%失配。证据不支持把全部6.04%误差单独归给“反向后加权”，也不支持把B当成精确等价的任意Jacobian工具。
2. C在对齐实际float32上游权重后仍约6.038253%失配，与旧第16步的约6.04%相近；旧CPU审计的dtype问题不是这项模型反向差异的充分解释。
3. 固定小CPU图曾出现BF16下B=A、C不等于A；本Qwen端点并未复制B=A。不能把小图结果外推成Qwen根因已经证明。
4. B使用w乘margin，数学上两logit导数互为相反数；原联合float32反向的两项导数只在有限误差内反号。本实现检查该偏差≤5e-7，但未保存其精确残差标量，不能排除这种微差在低精度反向中被放大。原SDPA非严格确定性、联合/分开反向和累加路径也未被独立重复或kernel对照排除。本次不能唯一归因。
5. B虽低于旧5%门槛，也**不授权用B替换旧测量后恢复长训练**。B的行是特定权重下的贡献，不是任意新权重可复用的margin梯度，不能直接用来重做CE/NoQ或AdamW反事实。原长实验的失败决定不变。

## 资源、复现和审计

初始提交余量{read(RUN/'admission.json')['snapshot']['headroom_gib']:.6f} GiB，运行最低采样{audit['minimum_sampled_commit_headroom_gib']:.6f} GiB。event2004查询{resources['status']}，事件数{resources['event_count']}。这些采样不等同瞬时峰值保证。worker和launcher均exit0，独占进程组已退出，没有重试。

三条路径的全部概率均与旧t=16监测点比较，最大误差{prob_error:.6g}，通过1e-5门槛。权重张量SHA-256为 `{expected_hash}`，三条路径结束均匹配。独立CPU审计从保存A/B/C数组重新计算所有整体比较并与worker结果核对到1e-12。所有冻结来源和旧输入哈希未改变。

完整参数组结果、逐参数结果、实际权重、原始数组SHA-256见 [result.json](execution/result.json)；[独立审计](analysis/AUDIT.json)、[逐操作日志](execution/events.jsonl)、[环境与警告](execution/worker.log)、[终态](execution/summary.json)、[授权](AUTHORIZATION.json)均保留。A/B_rows/C_rows的.npy原始数组留本地，不上传大数组；报告、图、小型数值结果与完整文本日志同步GitHub。

## 决策

**MODIFY，保持训练停止。** 下一项设计应区分双logit上游导数注入、联合/分开反向及有限步响应；先定义要测的量，再决定是否需要新增GPU操作。不能用提高门槛或换一个更容易通过的方向来代替数值工具验证。本次不增加重复、路径、端点或训练更新。
'''
with (BASE/'REPORT.md').open('x') as f:f.write(text)
print(json.dumps({'status':audit['status'],'metrics':measured,'ratio':ratio,'halving_signal':signal,
                 'minimum_headroom_gib':audit['minimum_sampled_commit_headroom_gib'],'probability_error':prob_error},indent=2))
