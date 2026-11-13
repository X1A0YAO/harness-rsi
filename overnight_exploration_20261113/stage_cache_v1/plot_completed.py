import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
B=Path(__file__).resolve().parent
r=json.loads((B/'RESULTS.json').read_text());a=json.loads((B/'AUDIT.json').read_text());assert a['status']=='PASS_SAVED_TRACE_ACCOUNTING'
get=lambda n,p,m:next(x['mean_mock_calls'] for x in r['aggregates'] if (x['scenario'],x['nonce_design'],x['cache_policy'],x['method'],x['prewarm_charged'])==('distinct',n,p,m,False))
fig,ax=plt.subplots(1,2,figsize=(11,4.5));x=np.arange(3)
for i,(m,c) in enumerate(zip(('O','F','S'),('#009E73','#0072B2','#D55E00'))):
    values=[get('shared','none',m),get('paired_per_parent','stage_semantic',m),get('shared','stage_semantic',m)]
    ax[0].bar(x+(i-1)*.24,values,width=.23,label=m,color=c)
ax[0].set_xticks(x,['No reuse','Paired nonce\nper parent','Shared nonce']);ax[0].set_ylabel('Mock generation calls; S exact mean');ax[0].legend();ax[0].grid(axis='y',alpha=.2)
rows=json.loads((B/'COST_SENSITIVITY.json').read_text())['rows']
for n,label in [('shared','Shared nonce'),('paired_per_parent','Per-parent nonce')]:
    rr=[q for q in rows if q['nonce_design']==n]
    ax[1].plot([q['review_to_draft_unit_cost'] for q in rr],[q['Full_to_Outcome_variance_ratio_threshold'] for q in rr],marker='o',label=label)
ax[1].axhline(1/3,ls='--',color='gray',label='No reuse: 1/3')
ax[1].set_xlabel('Hypothetical review/draft unit cost');ax[1].set_ylabel('Threshold v_F / v_O for lower v*C');ax[1].legend(fontsize=8);ax[1].grid(alpha=.2)
fig.suptitle('Controlled cache contract counts and conditional cost thresholds\nNo LLM, measured latency, gradient variance or learning result',fontsize=11)
fig.tight_layout()
for ext in ('png','svg'):
    p=B/('cost_contract.'+ext);assert not p.exists();fig.savefig(p,dpi=180)
plt.close(fig)
