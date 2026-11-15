"""Pure identities and role-separated frozen data. No model imports."""
import hashlib,json,os,sys
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];N=ROOT/'overnight_exploration_20261114'
MODEL_SCOPE=ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json'
STATUS='COMPLETE_NEW_TASK_FROZEN_UTILITY_NOT_TRAINING'
H0={'draft_instruction':'DRAFT_BASE','review_instruction':'REVIEW_BASE'}
H1={'draft_instruction':'DRAFT_QUANTITIES','review_instruction':'REVIEW_UNITS'}
CAPS={'wall_seconds':5400,'requests':200,'Executor_requests':192,'Proposer_requests':8,'output_tokens':55808,'input_tokens':409600,'root_fed_tokens':465408,'updates':0,'artifact_bytes':536870912}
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
    sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'bottleneck_diagnostics/output_semantics_execution_v1'))
    from interface_common import setup as legacy
    legacy();sys.path.insert(0,str(N));sys.path.insert(0,str(B))
def verify():
    value=read(B/'IMPLEMENTATION.json')
    for p,h in value['source_sha256'].items():
        if sha(ROOT/p)!=h:raise RuntimeError('Source changed '+p)
    return value
class Registry:
    def __init__(self):
        data=read(B/'DATA.json');self.support=tuple(x['id'] for x in data['support']);self.query=tuple(x['id'] for x in data['query']);self.query_enabled=False
        if len(self.support)!=8 or len(self.query)!=16 or len(set(self.support+self.query))!=24:raise RuntimeError('Split counts/disjointness')
    def split(self,key,phase):
        if phase=='initial' and key in self.support:return 'pilot'
        if phase=='query' and key in self.query and self.query_enabled:return 'iid_query'
        raise PermissionError('Role/ID/phase/selection gate')
    def enable_query(self,selection):
        if selection['support_ids']!=list(self.support) or not selection['sealed_before_query']:raise PermissionError('Invalid selection')
        self.query_enabled=True
class Catalog:
    def __init__(self,registry):self.registry=registry;self.gold=read(B/'GOLD.json');self.calls=0
    def score(self,key,response,phase):
        self.registry.split(key,phase);setup()
        from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric
        self.calls+=1;return _metric.score(response,_metric.parse_number(self.gold[key]))
def authority(scope_path,auth_path):
    auth=read(auth_path)
    if auth.get('approved') is not True or auth.get('kind')!='USER_NEW_TASK_PILOT_20261115':raise PermissionError('No explicit pilot authority')
    scope=read(scope_path);impl=verify()
    if auth['scope_sha256']!=digest(scope) or scope['implementation_sha256']!=digest(impl) or scope['caps']!=CAPS:raise PermissionError('Binding mismatch')
    if read(B/'CPU_RESULTS.json')['status']!='PASS_CPU_INTEGRATION' or scope['CPU_results_sha256']!=sha(B/'CPU_RESULTS.json'):raise RuntimeError('CPU gate')
    if scope['out']!=str(B/'real_execution') or scope['supervision_out']!=str(B/'real_supervision'):raise PermissionError('Output namespace')
    return scope,read(MODEL_SCOPE)['model']
