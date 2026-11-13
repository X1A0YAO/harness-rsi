"""Plot saved tokenizer counts only; no new fixture execution."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).resolve().parent
rows=[x for x in json.loads((B/'AUDIT.json').read_text())['feedback_summary'] if not x['unavailable']]
fig,ax=plt.subplots(figsize=(9,4.6))
values=[x['max_actor_input'] for x in rows]
ax.barh([x['fixture'] for x in rows],values,color=['#D55E00' if x['rejected'] else '#0072B2' for x in rows])
ax.axvline(2048,color='black',linestyle='--',label='Input cap:2048')
for i,value in enumerate(values):ax.text(value+45,i,str(value),va='center',fontsize=10)
ax.set_xlim(0,max(values)*1.17);ax.invert_yaxis()
ax.set_xlabel('Full actor input tokens (max over two slots)')
ax.set_title('Tokenizer-only synthetic parent feedback\nReal Qwen tokenizer; no model inference')
ax.legend(loc='lower right');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.tight_layout()
for extension in ('png','svg'):
    path=B/('feedback_lengths.'+extension);assert not path.exists();fig.savefig(path,dpi=160)
plt.close(fig)
print('Saved two plots from existing token counts; no tokenizer reload.')
