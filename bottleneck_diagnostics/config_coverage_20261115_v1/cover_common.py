"""Coverage identities, data-only preparation and one-attempt authority."""
import hashlib,json,os,sys
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];PREVIOUS=ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2'
MODEL_SCOPE=ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json'
STATUS='COMPLETE_FOUR_DEVELOPMENT_TASK_NINE_CONFIG_ZERO_UPDATE'
CAPS={'wall_seconds':2700,'Executor_requests':72,'Proposer_requests':0,'output_tokens':20736,'input_tokens':147456,'root_fed_tokens':168192,'updates':0,'artifact_bytes':268435456}
DRAFTS=('DRAFT_BASE','DRAFT_QUANTITIES','DRAFT_EQUATION');REVIEWS=('REVIEW_BASE','REVIEW_RECOMPUTE','REVIEW_UNITS')
CONFIGS=[{'id':f'D{d}R{r}','index':d*3+r,'d':d,'r':r,'operations':{'draft_instruction':DRAFTS[d],'review_instruction':REVIEWS[r]}} for d in range(3) for r in range(3)]
def freeze(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(freeze(v)).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def setup():
    sys.path.insert(0,str(ROOT));sys.path.insert(0,str(PREVIOUS))
    from utility_common import setup as old
    old();sys.path.insert(0,str(B))
def verify():
    impl=read(B/'IMPLEMENTATION.json')
    for p,h in impl['source_sha256'].items():
        if sha(ROOT/p)!=h:raise RuntimeError('Source changed '+p)
    return impl
def prepare_data():
    data=read(PREVIOUS/'DATA.json');population=[{**row,'previous_partition':part} for part in ('support','query') for row in data[part]]
    if len(population)!=24 or len({r['id'] for r in population})!=24:raise RuntimeError('Original24 identity')
    selected=sorted(population,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:4]
    gold=read(PREVIOUS/'GOLD.json')
    dump(B/'DATA.json',{'support':selected,'query':[],'purpose':'Four already-seen development tasks; not independent test','selection':'ascending SHA256(UTF8 task ID), first4 of fixed24; no scores'})
    dump(B/'GOLD.json',{r['id']:gold[r['id']] for r in selected})
    schedule=[]
    for block,row in enumerate(selected):
        order=CONFIGS[block:]+CONFIGS[:block]
        for cfg in order:schedule.append({'pipeline':len(schedule),'task_id':row['id'],'task_block':block,'configuration':cfg})
    dump(B/'SCHEDULE.json',schedule)
    dump(B/'DATA_SOURCE.json',{'original_DATA_sha256':sha(PREVIOUS/'DATA.json'),'original_GOLD_sha256':sha(PREVIOUS/'GOLD.json'),
      'protocol_sha256_before_outcomes':sha(B/'PROTOCOL.md'),'selected':[{'id':r['id'],'task_id_hash':hashlib.sha256(r['id'].encode()).hexdigest(),'previous_partition':r['previous_partition'],'record_sha256':r['record_sha256']} for r in selected],
      'answers_used_for_selection':False,'configs':CONFIGS,'old_H2':read(PREVIOUS/'real_execution/flow/selection.json')['operations']})
class Registry:
    def __init__(self):
        self.support=tuple(x['id'] for x in read(B/'DATA.json')['support'])
        if len(self.support)!=4 or len(set(self.support))!=4:raise RuntimeError('Four unique development IDs')
    def split(self,key,phase):
        if key in self.support and phase=='initial':return 'pilot'
        raise PermissionError('Only four development IDs, no query or Proposer')
class Catalog:
    def __init__(self,registry):self.registry=registry;self.gold=read(B/'GOLD.json');self.calls=0
    def score(self,key,text,phase):
        self.registry.split(key,phase);setup()
        from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric
        self.calls+=1;return _metric.score(text,_metric.parse_number(self.gold[key]))
def authority(scope_path,auth_path):
    a=read(auth_path)
    if a.get('approved') is not True or a.get('kind')!='USER_FOUR_TASK_NINE_CONFIG_COVERAGE':raise PermissionError('No matching explicit authority')
    s=read(scope_path);impl=verify()
    if a['scope_sha256']!=digest(s) or s['implementation_sha256']!=digest(impl) or s['caps']!=CAPS:raise PermissionError('Scope/code/cap binding')
    if read(B/'CPU_RESULTS.json')['status']!='PASS_CPU_INTEGRATION' or s['CPU_results_sha256']!=sha(B/'CPU_RESULTS.json'):raise RuntimeError('CPU gate')
    if s['out']!=str(B/'real_execution') or s['supervision_out']!=str(B/'real_supervision'):raise PermissionError('New output namespace')
    return s,read(MODEL_SCOPE)['model']
