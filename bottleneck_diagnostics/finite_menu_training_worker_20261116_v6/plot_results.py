"""Offline descriptive figures; no new evaluation or model execution."""
import json
from pathlib import Path

B=Path(__file__).resolve().parent

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads((B/'ANALYSIS.json').read_text())
    rows=data['training_rows']
    fig,axes=plt.subplots(3,1,figsize=(9,9),layout='constrained')
    x=[r['group'] for r in rows]
    axes[0].plot(x,[r['mean_sample_reward'] for r in rows],marker='o',label='Uniform-subset sampled reward')
    axes[0].set_ylim(-.05,1.05);axes[0].set_ylabel('Reward');axes[0].legend()
    axes[0].set_title('Development sampling trace (alternating curriculum; not held-out learning curve)')
    ys=[float('nan') if r['raw_gradient_norm'] is None else r['raw_gradient_norm'] for r in rows]
    axes[1].plot(x,ys,marker='o',label='Unclipped task gradient norm')
    axes[1].set_yscale('log');axes[1].set_ylabel('Gradient L2');axes[1].legend()
    axes[2].plot(x,[r['draft_entropy'] for r in rows],marker='o',label='Draft entropy')
    axes[2].plot(x,[r['review_entropy'] for r in rows],marker='s',label='Review entropy')
    axes[2].set_ylabel('Entropy (nats)');axes[2].set_xlabel('Fixed training group (context varies)');axes[2].legend()
    for ax in axes:ax.grid(alpha=.25)
    fig.savefig(B/'TRAINING_TRACE.png',dpi=150);plt.close(fig)
    policies=data['policy_diagnostics']
    if policies:
        fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
        for episode in (0,1):
            for s in (0,1):
                ax=axes[episode,s]
                for name,marker in [('initial_full','o'),('terminal_full','s'),('initial_masked','^'),('terminal_masked','x')]:
                    r=next(x for x in policies if x['episode']==episode and x['policy']==name)
                    ax.plot(range(3),r['probabilities'][s],marker=marker,label=name)
                ax.set_xticks(range(3),['BASE','QUANTITIES' if s==0 else 'RECOMPUTE','EQUATION' if s==0 else 'UNITS'])
                ax.set_ylim(-.02,1.02);ax.set_title(f'Episode {episode}: '+('Draft' if s==0 else 'Review'))
                ax.set_ylabel('Target-policy probability');ax.grid(alpha=.25)
        axes[0,0].legend(fontsize=8)
        fig.savefig(B/'ENDPOINT_POLICIES.png',dpi=150);plt.close(fig)
    print('Saved offline figures; no new model calls')

if __name__=='__main__':main()
