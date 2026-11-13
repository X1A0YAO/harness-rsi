"""Round3 pure reward/credit/logit-gradient interfaces. No Torch, model, or API use."""
import itertools,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from harness_rsi_4060_smoke import reward,targets
STATES=list(itertools.product((0,1),repeat=2))
ACTIONS=list(itertools.product((0,1),repeat=2))

def credits(state,bundles,method,selected=None):
    returns=[reward(state,tuple(a)) for a in bundles]
    cf=[[None,None] for _ in bundles];baselines=[]
    if method=="O":
        baselines=[(sum(returns)-r)/(len(returns)-1) for r in returns]
        weights=[[r-b,r-b] for r,b in zip(returns,baselines)]
        active=[[True,True] for _ in bundles]
    else:
        assert method in ("F","S")
        weights=[[0.,0.] for _ in bundles];active=[[False,False] for _ in bundles]
        if method=="S":assert len(selected)==len(bundles) and all(j in (0,1) for j in selected)
        for i,b in enumerate(bundles):
            for j in ((0,1) if method=="F" else (selected[i],)):
                a=list(b);a[j]=None;cf[i][j]=reward(state,tuple(a))
                weights[i][j]=(returns[i]-cf[i][j])*(2 if method=="S" else 1)
                active[i][j]=True
    return {"returns":returns,"counterfactual_returns":cf,"rloo_baselines":baselines,
            "weights":weights,"active_mask":active,"conditions":len(bundles)*(1 if method=="O" else 3 if method=="F" else 2)}

def policy_values(probabilities):
    rows=[]
    for s,p in zip(STATES,probabilities):
        q=[p[j][targets(s)[j]] for j in (0,1)]
        enum=sum(p[0][a]*p[1][b]*reward(s,(a,b)) for a,b in ACTIONS)
        closed=.7*(q[0]+q[1])-.7+.25*q[0]*q[1]
        assert abs(enum-closed)<1e-12
        rows.append({"state":s,"probabilities":p,"q0":q[0],"q1":q[1],"expected_reward":enum,
            "entropy_bits":[-sum(a*math.log2(a) for a in row if a>0) for row in p]})
    return {"J":sum(r["expected_reward"] for r in rows)/4,"states":rows,
        "mean_correct_probability":sum(r[k] for r in rows for k in ("q0","q1"))/8,
        "mean_entropy_bits":sum(sum(r["entropy_bits"]) for r in rows)/8,
        "wrong_confidence_mass":sum(max(0.,.5-r[k]) for r in rows for k in ("q0","q1"))/8}

def oracle(state,p):
    t=targets(state);q=[p[j][t[j]] for j in (0,1)]
    return [(2*t[j]-1)*q[j]*(1-q[j])*(.7+.25*q[1-j]) for j in (0,1)]
