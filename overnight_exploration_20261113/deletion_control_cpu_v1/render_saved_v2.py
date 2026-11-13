"""Plot stored quadratic bounds only. No new queries, data or coefficient fit."""
import hashlib,json,os,resource,socket,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;START=time.monotonic()
os.environ.update(MPLCONFIGDIR=str(B/'_mpl'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
def deny(*a,**k):raise RuntimeError('No network/ML during saved figure rendering')
socket.socket.connect=deny;socket.create_connection=deny;socket.getaddrinfo=deny
def audit(event,args):
    if event=='import' and args[0].split('.')[0] in ('torch','transformers','peft','tokenizers'):deny()
sys.addaudithook(audit)
assert not (B/'oracle_query_bounds_v2.png').exists() and not (B/'oracle_query_bounds_v2.svg').exists()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
r=json.loads((B/'RESULTS.json').read_text());q=np.linspace(0,1,201)
fig,axes=plt.subplots(2,3,figsize=(11,6.8),sharex=True)
labels={'factual':'Factual return','rloo':'Outcome-RLOO','state':'Frozen state baseline (H=64)'}
for column,family in enumerate(labels):
    a=next(x for x in r['aggregates'] if x['policy']=='initial' and x['family']==family)
    for row,kind in enumerate(('conditional_state_average','IID_state_8D')):
        ax=axes[row,column]
        for mode,color,style,name in (('global_coefficient','#1f77b4','-','One oracle coefficient'),('state_specific_coefficients','#e1812c','--','Oracle per state')):
            p=next(x for x in a['panels'] if x['horizon']==64 and x['variance_panel']==kind and x['coefficient_mode']==mode)
            curve=(p['C0']+4*q)*(p['base_variance']-q*p['oracle_gain_D'])/p['no_query_product']
            ax.plot(q,curve,color=color,ls=style,lw=1.8,label=name)
        extra=0 if row==0 else a['IID_state_trace'];unit=a['mean_V0']+2*a['mean_K']+a['mean_L']+extra
        ax.scatter([1],[(p['C0']+4)*unit/p['no_query_product']],marker='x',s=40,color='#bb3e3e',label='Original coefficient = 1',zorder=5)
        ax.axhline(1,color='#555555',lw=1,ls=':',label='No deletion query')
        ax.set_title(labels[family]+('\nConditional state average' if row==0 else '\nIID state mixture: 8 logits'),fontsize=10)
        ax.grid(alpha=.2);ax.tick_params(labelsize=9)
        if row==1:ax.set_xlabel('Independent group query probability q',fontsize=9)
handles,names=axes[0,0].get_legend_handles_labels();fig.legend(handles,names,loc='lower center',ncol=4,fontsize=8,bbox_to_anchor=(.5,.035))
fig.suptitle('Initial frozen policy: optimistic deletion-control bounds\nOracle calibration cost is excluded',fontsize=12)
fig.supylabel('Variance x expected cost / corresponding cheap baseline',x=.008,fontsize=10)
fig.text(.5,.012,'Stored raw-logit quadratics; not model learning curves or measured GPU costs.',ha='center',fontsize=8)
fig.tight_layout(rect=(.035,.09,1,.94))
for suffix in ('png','svg'):fig.savefig(B/('oracle_query_bounds_v2.'+suffix),dpi=150)
plt.close(fig)
assert not any(k in sys.modules for k in ('torch','transformers','peft','tokenizers'))
with (B/'FIGURE_AUDIT_V2.json').open('x') as f:
    json.dump({'status':'RENDERED_FROM_SAVED_QUADRATICS_ONLY','new_policy_reward_model_training':0,
      'elapsed_seconds':time.monotonic()-START,'matplotlib':matplotlib.__version__,
      'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (B/'oracle_query_bounds_v2.png',B/'oracle_query_bounds_v2.svg')}},f,indent=2)
