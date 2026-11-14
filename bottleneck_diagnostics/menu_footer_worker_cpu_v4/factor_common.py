"""Single authorised factorial execution, distinct from every prior attempt."""
import hashlib,json,os,sys
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
DESIGN=ROOT/'bottleneck_diagnostics/display_boundary_audit_v1'
REUSE=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1'
DESIGN_SHA='45877e0244e0d161422bf0137b23e48114c68bc7fc200a4ce4c041914d141147'
STATUS='COMPLETE_MENU_FOOTER_FACTORIAL_ZERO_UPDATE_NOT_UTILITY'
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
    sys.path.insert(0,str(ROOT));sys.path.insert(0,str(REUSE))
    from interface_common import setup as old_setup
    old_setup();sys.path.insert(0,str(DESIGN));sys.path.insert(0,str(B))
def verify():
    design=read(DESIGN/'PENDING_SCOPE.json');impl=read(B/'IMPLEMENTATION.json')
    if digest(design)!=DESIGN_SHA or impl['design_sha256']!=DESIGN_SHA:raise RuntimeError('Approved design changed')
    for p,h in impl['source_sha256'].items():
        if sha(ROOT/p)!=h:raise RuntimeError('Source changed: '+p)
    return design,impl
def authority(scope_path,auth_path):
    auth=read(auth_path)
    if auth.get('approved') is not True or auth.get('kind')!='USER_EXPLICIT_NEW_GPU_SCOPE':raise PermissionError('No explicit matching REAL authority')
    scope=read(scope_path);design,impl=verify()
    if auth.get('scope_sha256')!=digest(scope) or not auth.get('user_verbatim'):raise PermissionError('Approval binding')
    if scope['caps']!=design['caps'] or scope['implementation_sha256']!=digest(impl):raise PermissionError('Budget/code mismatch')
    if scope['out']!=str(B/'real_execution') or scope['supervision_out']!=str(B/'real_supervision'):raise PermissionError('Output namespace')
    if read(B/'CPU_RESULTS.json')['status']!='PASS_CPU_INTEGRATION' or sha(B/'CPU_RESULTS.json')!=scope['CPU_results_sha256']:raise RuntimeError('CPU gate')
    return scope,design
def prepared(codec,tokenizer_backend,audit_out):
    setup()
    from bottleneck_diagnostics.display_boundary_audit_v1.build_factorial import prepare
    planned,proofs=prepare(tokenizer_backend)
    from consistency import compare_and_save
    compare_and_save(planned,proofs,read(DESIGN/'PENDING_REQUESTS.json'),read(DESIGN/'PENDING_PROMPT_DIFFS.json'),audit_out)
    if digest(planned)!=read(DESIGN/'PENDING_SCOPE.json')['requests_sha256']:raise RuntimeError('Request identity')
    for i,q in enumerate(planned):
        if q['receipt']!=i or q['role']!='proposer' or q['metadata']['arm']!='OP_ID' or q['max_new_tokens']!=64:raise RuntimeError('Closed request schedule')
        if not 1<=len(q['input_ids'])<=2048:raise RuntimeError('Prompt cap')
        if q['policy']['suppress_ids']!=sorted(codec.special_ids-{codec.eos_id}) or q['policy']['eos_id']!=codec.eos_id:raise RuntimeError('Mask changed')
        if q['policy']['sample'] is not True or q['policy']['temperature']!=1 or q['policy']['top_p']!=1 or q['policy']['top_k']!=0:raise RuntimeError('Decoder policy changed')
    full=[{'receipt':q['receipt'],'metadata':q['metadata'],'prompt_ids_sha256':digest(q['input_ids']),
      'full_prompt_text':codec.decode(q['input_ids'])} for q in planned]
    return planned,proofs,full
