"""Probe-local identities; unique module name avoids legacy common.py collisions."""
import hashlib,json,os,sys
from pathlib import Path
B=Path(__file__).resolve().parent;N=B.parent;ROOT=B.parents[1]
OLD=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1'
MODEL_SCOPE=ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json'
RULE='Return only the computed numerical value as an ASCII integer, decimal, or fraction. Do not output explanation, labels, units, hash signs, or placeholders.'
OLD_SYSTEM='Solve the given math problem. Do not use external tools.'
STATUS='COMPLETE_NUMERIC_SYSTEM_PROBE_ZERO_UPDATE'
def freeze(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(freeze(v)).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def setup():
    sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OLD))
    from interface_common import setup as original
    original();sys.path.insert(0,str(N));sys.path.insert(0,str(B))
def verify():
    value=read(B/'IMPLEMENTATION.json')
    for p,h in value['source_sha256'].items():
        if sha(ROOT/p)!=h:raise RuntimeError('Source changed: '+p)
    return value
def prepare(tok):
    original=read(N/'probe1_numeric_system_v1/real_execution/prepared_requests.json');out=[];proof=[]
    before='<|im_start|>system\n'+OLD_SYSTEM+' '+RULE+'<|im_end|>\n'
    examples=('<|im_start|>user\nWhat is 2 + 3? Return only the numerical value.<|im_end|>\n'
      '<|im_start|>assistant\n5<|im_end|>\n'
      '<|im_start|>user\nWhat is 6 times 7? Return only the numerical value.<|im_end|>\n'
      '<|im_start|>assistant\n42<|im_end|>\n')
    after=before+examples
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    a,b=enc(before),enc(after)
    for block in range(4):
        q=next(q for q in original if q['metadata']['block']==block and q['metadata']['condition']=='S1');receipt=q['receipt']
        if q['input_ids'][:len(a)]!=a or q['max_new_tokens']!=64 or q['metadata']['arm']!='VALUE':raise RuntimeError('Historical numeric input')
        suffix=q['input_ids'][len(a):]
        text=tok.decode(q['input_ids'],skip_special_tokens=False)
        if text.count(RULE)!=2:raise RuntimeError('Reinforced system rule mismatch')
        order=(0,1) if block%2==0 else (1,0)
        for system in order:
            row=json.loads(json.dumps(q));row['receipt']=len(out);row['input_ids']=(b if system else a)+suffix
            metadata={k:v for k,v in q['metadata'].items() if k!='system_factor'}
            row['metadata']={**metadata,'arm':'VALUE','condition':'S'+str(system),'fewshot_factor':system,'block':block,'historical_receipt':receipt}
            if not 1<=len(row['input_ids'])<=2048 or row['role']!='executor' or row['policy']['sample']:raise RuntimeError('Probe request policy')
            out.append(row)
        proof.append({'block':block,'historical_receipt':receipt,'S0_prefix':before,'S1_prefix':after,'unchanged_suffix_sha256':digest(suffix),'condition_order':list(order)})
    return out,proof
def authority(scope_path,auth_path):
    auth=read(auth_path)
    if auth.get('approved') is not True or auth.get('kind')!='NIGHT_PROBE_WITH_RESERVATION':raise PermissionError('No night reservation authorization')
    scope=read(scope_path);impl=verify()
    if digest(scope)!=auth['scope_sha256'] or scope['implementation_sha256']!=digest(impl):raise PermissionError('Scope/code binding')
    if read(B/'CPU_RESULTS.json')['status']!='PASS_CPU_INTEGRATION' or scope['CPU_results_sha256']!=sha(B/'CPU_RESULTS.json'):raise RuntimeError('CPU gate')
    state=read(N/'STATE.json');active=state['active_run']
    if not active or active['run_id']!=scope['run_id'] or active['caps']!=scope['night_caps'] or state['model_resource_fault']:raise PermissionError('No matching live budget reservation')
    if scope['out']!=str(B/'real_execution') or scope['supervision_out']!=str(B/'real_supervision'):raise PermissionError('Output namespace')
    return scope,read(MODEL_SCOPE)['model']
