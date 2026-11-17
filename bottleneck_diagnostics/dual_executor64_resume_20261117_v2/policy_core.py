"""Five local actions; exact K4 on-policy RLOO, no model dependency."""
import math,random
ACTIONS=((0,0),(1,0),(2,0),(0,1),(0,2))
OPS=(('DRAFT_BASE','DRAFT_QUANTITIES','DRAFT_EQUATION'),('REVIEW_BASE','REVIEW_RECOMPUTE','REVIEW_UNITS'))
def distribution(energies):
    if len(energies)!=2 or any(len(row)!=3 or any(not math.isfinite(v) for v in row) for row in energies):raise ValueError('finite2x3 energies')
    e=[energies[0][a]+energies[1][b] for a,b in ACTIONS];m=max(e);z=m+math.log(sum(math.exp(v-m) for v in e));lp=[v-z for v in e];p=[math.exp(v) for v in lp]
    return {'energies':energies,'joint_energies':e,'log_probs':lp,'probabilities':p,'entropy':-sum(x*y for x,y in zip(p,lp)),'argmax':max(range(5),key=lambda i:(e[i],-i))}
def sample(record,rng):
    if type(rng) is not random.Random:raise TypeError('owned RNG')
    ps=record['probabilities'];out=[]
    for _ in range(4):
        u=rng.random();cum=0
        for i,p in enumerate(ps):
            cum+=p
            if u<cum:out.append(i);break
        else:
            if abs(cum-1)>1e-12:raise ValueError('bad distribution')
            out.append(4)
    return out
def advantages(rewards):
    if len(rewards)!=4 or any(type(r) not in (int,float) or r not in (0,1) for r in rewards):raise ValueError('K4 binary detached rewards')
    total=sum(rewards);return [r-(total-r)/3 for r in rewards]
def coefficients(actions,rewards,behavior=None):
    if len(actions)!=4 or any(tuple(a) not in ACTIONS for a in actions):raise ValueError('K4 local actions')
    terms={}
    for action,adv in zip(actions,advantages(rewards)):
        for slot,op in enumerate(action):terms[slot,op]=terms.get((slot,op),0)-adv/4
    return {k:v for k,v in terms.items() if abs(v)>1e-15}
def selected_loss(selected,actions,rewards,behavior=None):
    terms=coefficients(actions,rewards,behavior)
    if not terms:raise ValueError('zero advantages must skip optimizer')
    if set(selected)!=set(terms):raise ValueError('exact nonzero selected terms')
    return sum(selected[k]*v for k,v in terms.items())
def operations(index):
    a,b=ACTIONS[index];return {'draft_instruction':OPS[0][a],'review_instruction':OPS[1][b]}
