"""Comparison of saved fixed tokenizer inputs; not learning/performance curves."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).resolve().parent
rows=[x for x in json.loads((B/'AUDIT.json').read_text())['feedback_table'] if x['old_v1_tokens'] is not None]
fig,ax=plt.subplots(figsize=(10,4.8));positions=list(range(len(rows)));h=.34
ax.barh([i-h/2 for i in positions],[x['old_v1_tokens'] for x in rows],height=h,label='v1 JSON retokenization',color='#D55E00')
ax.barh([i+h/2 for i in positions],[x['v2_max_tokens'] for x in rows],height=h,label='v2 bounded ID segments',color='#0072B2')
ax.axvline(2048,color='black',linestyle='--',label='Input cap:2048')
ax.axvline(933,color='#009E73',linestyle=':',label='v2 conservative bound:933')
ax.set_yticks(positions,[x['fixture'] for x in rows]);ax.invert_yaxis()
ax.set_xlabel('Full actor input tokens, max over two slots');ax.set_xlim(0,4000)
ax.set_title('Fixed tokenizer fixtures: bounded feedback correction\nDifferent representations/actor headers; no model inference or speedup claim')
ax.legend(loc='lower right',fontsize=8);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.tight_layout()
for extension in ('png','svg'):
    path=B/('feedback_comparison.'+extension);assert not path.exists();fig.savefig(path,dpi=160)
plt.close(fig)
print('Saved comparison from existing v1/v2 token counts; no tokenizer rerun.')
