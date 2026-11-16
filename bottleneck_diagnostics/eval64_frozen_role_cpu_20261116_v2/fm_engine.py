import time
from fm_common import B,ASSETS,read,save,digest,STATUS
from fm_contracts import WholeGroups
from menu_policy import OPS,cache,diagnostics,kl
H0={'draft_instruction':'DRAFT_BASE','review_instruction':'REVIEW_BASE'}
NAMES=('H0','initial_full','initial_masked','terminal_full','terminal_masked')

class Access:
    updates=0
    def __init__(self,support,query):
        self.support=set(support);self.query=set(query);self.training_sealed=False
        assert len(self.support)==16 and len(self.query)==64 and not self.support&self.query
    def allow(self,purpose,ids):
        target={'eval_parent':self.support,'eval_query':self.query}.get(purpose)
        if target is None or not ids or not set(ids)<=target:raise PermissionError('Closed evaluation access')
        if purpose=='eval_query' and not self.training_sealed:raise PermissionError('Query before policy seal')
    def step(self):raise PermissionError('No training authorized')

def execute(ctx,out,deadline):
    data=read(ASSETS/'DATA.json');episodes=read(ASSETS/'EVALUATION_EPISODES.json')
    support=[r['id'] for r in data['evaluation_support']];query=[r['id'] for r in data['evaluation_query']]
    access=Access(support,query);ctx.bind(access)
    ledger=WholeGroups();ctx.phase_ledger=ledger;ctx.load_adapters()
    sources=read(B/'ADAPTER_SOURCES.json');parent={};records=[];idx=0
    def pipeline(key,ops,purpose,gold,label):
        nonlocal idx
        access.allow(purpose,[key]);draft=None;parts=[]
        for stage in ('draft','review'):
            ledger.request();value=ctx.generate(key,ops,stage,purpose,idx,draft);parts.append(value);draft=value
        score=ctx.score(parts[1]['text'],gold[key])
        r={'pipeline':idx,'task_id':key,'purpose':purpose,'label':label,'operations':ops,'draft':parts[0],'review':parts[1],'score':score}
        save(out/f'pipeline_{idx:03d}.json',r);records.append(r);idx+=1
        return r
    sg=read(ASSETS/'EVALUATION_SUPPORT_GOLD.json')
    ledger.reserve('eval_parent',32,seconds_left=deadline-time.monotonic())
    byid={r['id']:r for r in data['evaluation_support']}
    for key in support:
        r=pipeline(key,H0,'eval_parent',sg,'H0_feedback')
        parent[key]={'task_id':key,'question':byid[key]['question'],'parent_final':r['review']['text'],'strict':bool(r['score']['strict']),'correct':bool(r['score']['correct'])}
    ledger.finish();save(out/'PARENT_FEEDBACK.json',parent)
    selections=[];policies={}
    for checkpoint in ('initial','terminal'):
        ctx.restore(checkpoint)
        assert ctx.parameter_hash()==sources[checkpoint]['parameter_sha256']
        for ep in episodes:
            ids=ep['support_ids'];rows=[parent[k] for k in ids]
            for masked in (False,True):
                prompts=ctx.prompts(rows,ids,masked)
                c=cache(ctx.energies(prompts),context_sha256=digest(prompts),parameter_sha256=ctx.parameter_hash(),completion_sha256=digest(read(ASSETS/'COMPLETIONS.json')))
                d=diagnostics(c);action=d['argmax_actions'];name=checkpoint+('_masked' if masked else '_full')
                ops={'draft_instruction':OPS[0][action[0]],'review_instruction':OPS[1][action[1]]}
                policies[ep['episode'],name]=ops
                selections.append({'episode':ep['episode'],'policy':name,'operations':ops,'behavior':c,'diagnostics':d})
    save(out/'EVALUATION_POLICY_SEAL.json',selections)
    access.training_sealed=True
    save(out/'QUERY_ACCESS_SEAL.json',{'all32_policy_selections_saved':True,'updates':0,'query_gold_read':False})
    gold=read(ASSETS/'EVALUATION_QUERY_GOLD.json')
    save(out/'QUERY_GOLD_ACCESS.json',{'after_policy_seal':True})
    for ep in episodes:
        for name in NAMES:
            ledger.reserve('eval_query',16,seconds_left=deadline-time.monotonic())
            ops=H0 if name=='H0' else policies[ep['episode'],name]
            for key in ep['query_ids']:pipeline(key,ops,'eval_query',gold,name)
            ledger.finish()
    assert ledger.used==ledger.LIMITS and idx==336
    ctx.restore('terminal');assert ctx.parameter_hash()==sources['terminal']['parameter_sha256']
    isolation=ctx.final_checks()
    result={'status':STATUS,'mode':ctx.kind,'updates':0,'pipeline_count':idx,'counter':ctx.counter.values,'isolation':isolation,
      'evaluation':{name:{'correct':sum(int(r['score']['correct']) for r in records if r['label']==name),'strict':sum(int(r['score']['strict']) for r in records if r['label']==name)} for name in NAMES},'phase_requests':ledger.used}
    save(out/'EXPERIMENT_SUMMARY.json',result);return result
