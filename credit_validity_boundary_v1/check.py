"""Exact probability arithmetic; no Torch, model, optimizer or external evaluator."""
from fractions import Fraction as F
import hashlib,itertools,json,math
from pathlib import Path
BASE=Path(__file__).resolve().parent
rows=[];terms=0
def expected_float(p,q0,q1):
    global terms
    value=0.
    for a,b in itertools.product((0,1),repeat=2):
        q=q1 if a else q0
        prob=(p if a else 1-p)*(q if b else 1-q)
        value+=prob*(a+b);terms+=1
    return value
for p in (F(1,4),F(1,2),F(3,4)):
    for q0,q1 in ((F(1,2),F(1,2)),(F(1,10),F(9,10)),(F(9,10),F(1,10))):
        true=F(0);deleted=F(0);baseline_score=F(0)
        for a,b in itertools.product((0,1),repeat=2):
            q=q1 if a else q0
            prob=(p if a else 1-p)*(q if b else 1-q)
            score=F(a)-p;reward=F(a+b);removal=F(b)
            true+=prob*score*reward
            deleted+=prob*score*(reward-removal)
            baseline_score+=prob*score*removal;terms+=1
        analytic=p*(1-p)*(1+q1-q0)
        assert true==analytic and deleted==p*(1-p)
        assert true-deleted==baseline_score==p*(1-p)*(q1-q0)
        if q0==q1:assert true==deleted
        else:assert true!=deleted
        x=math.log(float(p/(1-p)));eps=1e-5
        up=1/(1+math.exp(-x-eps));down=1/(1+math.exp(-x+eps))
        fd=(expected_float(up,float(q0),float(q1))-expected_float(down,float(q0),float(q1)))/(2*eps)
        assert abs(fd-float(true))<=1e-9
        rows.append({'p':str(p),'q0':str(q0),'q1':str(q1),'true_gradient':str(true),
                     'deletion_credit_gradient':str(deleted),'bias':str(deleted-true),
                     'finite_difference_error':abs(fd-float(true))})
assert len(rows)==9 and terms==108
result={'status':'PASS_EXACT_DEPENDENCE_BOUNDARY','cases':rows,'joint_probability_terms':terms,
        'model_loads':0,'optimizer_updates':0,'real_executor_calls':0,
        'scope':'Illustrates failure of action-independent-baseline condition; not a new method or a claim every correlated policy is biased.',
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
with (BASE/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
