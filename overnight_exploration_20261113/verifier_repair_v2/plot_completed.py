"""Render saved strict decisions; no detector/verifier imports or extra tests."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch,Rectangle
import numpy as np
B=Path(__file__).resolve().parent;OUT=B/'analysis'
audit=json.loads((OUT/'AUDIT.json').read_text());assert audit['status']=='PASS_COMPLETED_CPU_AUDIT'
data=json.loads((B/'execution/RESULTS.json').read_text());f=json.loads((B/'fixtures.json').read_text())
rows={(r['seed'],r['context'],r['response']):r['all_pass'] for r in data['rows']}
contexts=[x['name'] for x in f['contexts']];names=[x['name'] for x in f['responses']]
values=np.array([[2*int(rows[0,c,n])+int(rows[1,c,n]) for n in names] for c in contexts])
fig,ax=plt.subplots(figsize=(14,4.9))
colors=['#e2e5e8','#f4c96b','#de8b49','#278577'];cmap=ListedColormap(colors)
ax.imshow(values,cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4),aspect='auto')
labels=['empty','spaces','digits','punctuation','emoji','A','a','XYZ','xyz','cat CAPS','cat lower','cat French','unrelated CAPS','unrelated lower','cat JSON']
ax.set_xticks(np.arange(15),labels,rotation=40,ha='right',fontsize=9)
ax.set_yticks(np.arange(6),['English only','French only','English CAPS','English lower','CAPS + no comma','lower + JSON'],fontsize=10)
for i in range(6):
    for j in range(15):
        x=values[i,j];ax.text(j,i,('T' if x&2 else 'F')+'/'+('T' if x&1 else 'F'),ha='center',va='center',fontsize=8,color='white' if x==3 else '#222222')
ax.add_patch(Rectangle((1.5,-.5),3,2,fill=False,edgecolor='black',linewidth=2))
ax.set_xticks(np.arange(-.5,15,1),minor=True);ax.set_yticks(np.arange(-.5,6,1),minor=True)
ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='minor',bottom=False,left=False)
fig.suptitle('Handwritten CPU fixtures: official strict-checker acceptance\nCells show seed0 / seed1; 44 implementation controls pass',fontsize=13)
fig.legend(handles=[Patch(facecolor=colors[i],label=l) for i,l in enumerate(['reject / reject','reject / accept','accept / reject','accept / accept'])],loc='lower center',ncol=4,frameon=False,fontsize=9)
fig.tight_layout(rect=(0,.07,1,.90))
for ext in ('png','svg'):
    p=OUT/('strict_acceptance.'+ext);assert not p.exists();fig.savefig(p,dpi=180)
plt.close(fig)
print('Rendered saved acceptance grid only')
