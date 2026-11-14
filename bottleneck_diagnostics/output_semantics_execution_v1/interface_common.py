"""New single-attempt namespace; approved interface design remains immutable."""
import hashlib,json,os,sys
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
DESIGN=ROOT/'bottleneck_diagnostics/output_semantics_contract_v1'
OLD=ROOT/'bottleneck_diagnostics/format_proposer_probe_v1'
DESIGN_SHA='f8440a890ada1c3c228f4cb8bba8ae4a88f9cd4ad4353c34d99861f663be1c81'
STATUS='COMPLETE_INTERFACE_ZERO_UPDATE_NOT_UTILITY_OR_RL'
def freeze(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(freeze(v)).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def setup():
    for p in (ROOT,DESIGN,OLD):sys.path.insert(0,str(p))
    from probe_common import setup_paths
    setup_paths();sys.path.insert(0,str(B))
def verify():
    design=read(DESIGN/'PENDING_SCOPE.json');impl=read(B/'IMPLEMENTATION.json')
    if digest(design)!=DESIGN_SHA or impl['design_sha256']!=DESIGN_SHA:raise RuntimeError('Approved design changed')
    for p,h in impl['source_sha256'].items():
        if sha(ROOT/p)!=h:raise RuntimeError('Source changed: '+p)
    return design,impl
def authority(scope_path,auth_path):
    auth=read(auth_path)
    if auth.get('approved') is not True or auth.get('kind')!='USER_EXPLICIT_NEW_GPU_SCOPE':raise PermissionError('No explicit new approval')
    scope=read(scope_path);design,impl=verify()
    if auth.get('scope_sha256')!=digest(scope) or not auth.get('user_verbatim'):raise PermissionError('Approval binding')
    if scope['caps']!=design['caps'] or scope['implementation_sha256']!=digest(impl):raise PermissionError('Wrong budget/implementation')
    if scope['out']!=str(B/'real_execution') or scope['supervision_out']!=str(B/'real_supervision'):raise PermissionError('Output namespace')
    if read(B/'CPU_RESULTS.json')['status']!='PASS_CPU_INTEGRATION' or sha(B/'CPU_RESULTS.json')!=scope['CPU_results_sha256']:raise RuntimeError('CPU gate')
    return scope,design
def prepared(codec,tokenizer_backend):
    setup()
    from bottleneck_diagnostics.output_semantics_contract_v1.pilot_inputs import prepare
    planned,diffs=prepare(tokenizer_backend);frozen=read(DESIGN/'PENDING_REQUESTS.json')
    if planned!=frozen or diffs!=read(DESIGN/'PENDING_PROMPT_DIFFS.json'):raise RuntimeError('Prepared input/variant mismatch')
    if digest(planned)!=read(DESIGN/'PENDING_SCOPE.json')['requests_sha256']:raise RuntimeError('Input hash mismatch')
    for i,q in enumerate(planned):
        expected=('F0' if i%2==0 else 'VALUE') if i<8 else ('FREE_TEXT' if i%2==0 else 'OP_ID')
        if q['receipt']!=i or q['metadata']['arm']!=expected or q['max_new_tokens']!=64 or not 1<=len(q['input_ids'])<=2048:raise RuntimeError('Closed request schedule')
        if q['policy']['suppress_ids']!=sorted(codec.special_ids-{codec.eos_id}):raise RuntimeError('Mask changed')
    full=[{'receipt':q['receipt'],'metadata':q['metadata'],'prompt_ids_sha256':digest(q['input_ids']),
      'full_prompt_text':codec.decode(q['input_ids'])} for q in planned]
    return planned,diffs,full
