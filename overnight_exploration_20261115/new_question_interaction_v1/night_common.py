"""Bounded overnight zero-update scope; no optimizer/model imports."""
import hashlib,json,os,sys
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
MODEL_SCOPE=ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json'
STATUS='COMPLETE_NEW_EIGHT_TASK_FOUR_CONFIG_ZERO_UPDATE'
CAPS={'wall_seconds':1800,'Executor_requests':64,'Proposer_requests':0,'output_tokens':18432,'input_tokens':131072,
      'root_fed_tokens':149504,'updates':0,'artifact_bytes':536870912}
CONFIGS=[{'id':f'D{d}R{r}','index':d*2+r,'d':d,'r':r,'operations':{
 'draft_instruction':('DRAFT_BASE','DRAFT_QUANTITIES')[d],'review_instruction':('REVIEW_BASE','REVIEW_RECOMPUTE')[r]}} for d in range(2) for r in range(2)]
def freeze(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(freeze(v)).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def dump(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def setup():
 for p in (ROOT,ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2',ROOT/'bottleneck_diagnostics/telemetry_closeout_v2'):
  sys.path.insert(0,str(p))
 from utility_common import setup as old
 old();sys.path.insert(0,str(ROOT/'bottleneck_diagnostics/telemetry_closeout_v2'));sys.path.insert(0,str(B))
def verify():
 value=read(B/'IMPLEMENTATION.json')
 for path,expected in value['source_sha256'].items():
  if sha(ROOT/path)!=expected:raise RuntimeError('Source changed '+path)
 return value
class Registry:
 def __init__(self):
  self.support=tuple(r['id'] for r in read(B/'DATA.json')['support'])
  if len(self.support)!=8 or len(set(self.support))!=8:raise RuntimeError('Eight unique new diagnostic tasks')
 def split(self,key,phase):
  if key in self.support and phase=='initial':return 'pilot'
  raise PermissionError('No Proposer, query or other task access')
class Catalog:
 def __init__(self,registry):self.registry=registry;self.gold=read(B/'GOLD.json');self.calls=0
 def score(self,key,text,phase):
  self.registry.split(key,phase);setup()
  from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric
  self.calls+=1;return _metric.score(text,_metric.parse_number(self.gold[key]))
def authority(scope_path,auth_path):
 auth=read(auth_path)
 if auth.get('approved') is not True or auth.get('kind')!='USER_SIDE_CHAT_BOUNDED_ZERO_UPDATE_20261115':
  raise PermissionError('No matching bounded overnight zero-update authority')
 scope=read(scope_path);impl=verify()
 if auth['scope_sha256']!=digest(scope) or scope['implementation_sha256']!=digest(impl) or scope['caps']!=CAPS:
  raise PermissionError('Scope/code/cap binding')
 if read(B/'CPU_RESULTS.json')['status']!='PASS_NIGHT_ENGINE_WORKER_CPU' or scope['CPU_results_sha256']!=sha(B/'CPU_RESULTS.json'):
  raise RuntimeError('CPU gate')
 if scope['out']!=str(B/'real_execution') or scope['supervision_out']!=str(B/'real_supervision'):
  raise PermissionError('Exclusive output namespace')
 return scope,read(MODEL_SCOPE)['model']
