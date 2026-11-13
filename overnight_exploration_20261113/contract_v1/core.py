"""Contracts only: no inference, dataset verifier or training implementation."""
from dataclasses import dataclass,asdict
import hashlib,json

SLOTS=('draft_instruction','review_instruction')
ACCESS={'initial':{'pilot'},'train':{'train'},'counterfactual':{'train'},'surrogate':{'train'},
 'selection':{'dev','transfer_support'},'support':{'transfer_support'},'monitor':{'dev'},
 'query':{'iid_query','ood_query'}}
def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def integer(n):
    if type(n) is not int or n<0:raise ValueError('Nonnegative integer required')
    return n
def check_access(phase,split):
    if phase not in ACCESS or split not in ACCESS[phase]:raise PermissionError('Split cannot serve this phase')
def text(value):
    if not isinstance(value,str) or not value.strip() or len(value.encode('utf-8'))>4096 or '\0' in value:
        raise ValueError('Bounded nonempty text required')
    return value
@dataclass(frozen=True)
class Harness:
    draft_instruction:str
    review_instruction:str
    def __post_init__(self):
        for k in SLOTS:text(getattr(self,k))
    def edit(self,changes):
        if not isinstance(changes,dict) or not changes or set(changes)-set(SLOTS):raise ValueError('Only declared slots may change')
        return Harness(**{**asdict(self),**changes})
    def without(self,parent,slot):
        if slot not in SLOTS:raise ValueError('Unknown deletion slot')
        return self.edit({slot:getattr(parent,slot)})
    @property
    def digest(self):return fingerprint(asdict(self))
def sampling_request(parent,context,slot,rollout,seed):
    if slot not in SLOTS:raise ValueError('Unknown slot')
    if set(context)!={'phase','split','support_task_ids','feedback'}:raise ValueError('Closed context schema')
    check_access(context['phase'],context['split'])
    if context['phase'] not in ('train','selection','support','initial'):raise PermissionError('No actor access')
    shared={'parent':asdict(parent),'context':context}
    # No other newly sampled component is accepted by this interface.
    return {'shared_context_hash':fingerprint(shared),'slot':slot,'parent':asdict(parent),'context':context,
      'stream_id':fingerprint([fingerprint(shared),slot,integer(rollout),integer(seed)])}
def cache_key(harness,task_id,task_hash,split,phase,executor,verifier_revision):
    check_access(phase,split)
    required={'base_revision','quantization','tokenizer_revision','decoding','adapter_state'}
    if set(executor)!=required or executor['adapter_state']!='disabled':raise ValueError('Fixed adapter-disabled Executor required')
    return fingerprint({'harness':asdict(harness),'task_id':task_id,'task_hash':task_hash,'split':split,
      'phase':phase,'executor':executor,'verifier_revision':verifier_revision,'workflow':'fixed_two_pass_v1'})

class Ledger:
    """Charged resources include pending/failed reservations; no model is called."""
    def __init__(self,*,episodes,calls,input_tokens,output_tokens):
        self.limits={k:integer(v) for k,v in dict(episodes=episodes,calls=calls,input_tokens=input_tokens,output_tokens=output_tokens).items()}
        self.charged={k:0 for k in self.limits};self.events=[];self.episodes={};self.receipts={}
    def _room(self,addition):
        if any(self.charged[k]+v>self.limits[k] for k,v in addition.items()):raise RuntimeError('Budget exhausted before call')
    def episode(self,*,phase,split,key,cache_hit=False):
        check_access(phase,split)
        if type(cache_hit) is not bool:raise ValueError('Boolean cache marker required')
        self._room({'episodes':1});self.charged['episodes']+=1;ix=len(self.episodes)
        self.episodes[ix]={'phase':phase,'split':split,'key':key,'cache_hit':cache_hit,'stages':{},'complete':cache_hit}
        self.events.append({'event':'logical_episode_charged','id':ix,**self.episodes[ix]})
        return ix
    def reserve(self,*,role,phase,split,input_tokens,max_output_tokens,episode=None,stage=None):
        check_access(phase,split)
        if role not in ('executor','proposer'):raise ValueError('Unknown model role')
        n=integer(input_tokens);m=integer(max_output_tokens)
        if m==0:raise ValueError('Positive generation cap required')
        if role=='executor':
            if episode not in self.episodes or stage not in ('draft','review'):raise ValueError('Episode/stage missing')
            e=self.episodes[episode]
            if e['cache_hit'] or stage in e['stages'] or (phase,split)!=(e['phase'],e['split']):raise ValueError('Duplicate or mismatched episode call')
            if stage=='review' and ('draft' not in e['stages'] or self.receipts[e['stages']['draft']]['status']!='complete'):
                raise ValueError('Review requires measured completed draft')
        elif episode is not None or stage is not None or phase not in ('train','selection','support','initial'):
            raise PermissionError('Invalid proposer access')
        addition={'calls':1,'input_tokens':n,'output_tokens':m};self._room(addition)
        for k,v in addition.items():self.charged[k]+=v
        ix=len(self.receipts);r={'status':'reserved','role':role,'phase':phase,'split':split,
          'input_tokens':n,'max_output_tokens':m,'episode':episode,'stage':stage}
        self.receipts[ix]=r
        if role=='executor':self.episodes[episode]['stages'][stage]=ix
        self.events.append({'event':'reserved_before_call','id':ix,**r});return ix
    def start(self,receipt):
        r=self.receipts[receipt]
        if r['status']!='reserved':raise ValueError('Receipt already used')
        r['status']='started';self.events.append({'event':'started','id':receipt})
    def complete(self,receipt,*,input_tokens,output_tokens):
        r=self.receipts[receipt];n=integer(input_tokens);m=integer(output_tokens)
        if r['status']!='started' or n!=r['input_tokens'] or m>r['max_output_tokens']:
            raise ValueError('Missing or inconsistent measured tokens; reservation retained')
        self.charged['output_tokens']-=r['max_output_tokens']-m
        r.update(status='complete',measured_input=n,measured_output=m)
        self.events.append({'event':'completed','id':receipt,'input_tokens':n,'output_tokens':m})
        if r['role']=='executor':
            e=self.episodes[r['episode']]
            e['complete']=set(e['stages'])=={'draft','review'} and all(self.receipts[x]['status']=='complete' for x in e['stages'].values())
    def fail(self,receipt,reason):
        r=self.receipts[receipt]
        if r['status']!='started':raise ValueError('Not a live call')
        r.update(status='failed_unknown_usage',failure=str(reason))
        self.events.append({'event':'failure_reservation_retained','id':receipt,'reason':str(reason)})
    def summary(self):
        completed=[r for r in self.receipts.values() if r['status']=='complete']
        failed=[r for r in self.receipts.values() if r['status']=='failed_unknown_usage']
        return {'limits':self.limits.copy(),'charged_upper_bound_resources':self.charged.copy(),
          'call_attempts':sum(r['status'] in ('started','complete','failed_unknown_usage') for r in self.receipts.values()),
          'completed_measured_calls':len(completed),'failed_unknown_usage_calls':len(failed),
          'pending_or_unstarted_reservations':sum(r['status'] in ('reserved','started') for r in self.receipts.values()),
          'completed_measured_input_tokens':sum(r['measured_input'] for r in completed),
          'completed_measured_output_tokens':sum(r['measured_output'] for r in completed),
          'cache_hits':sum(e['cache_hit'] for e in self.episodes.values()),
          'completed_episodes':sum(e['complete'] for e in self.episodes.values()),
          'note':'Call attempts here are mock-only in CPU tests; no inference runner is implemented.'}
