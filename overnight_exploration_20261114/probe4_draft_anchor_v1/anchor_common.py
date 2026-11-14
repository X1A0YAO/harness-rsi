"""Bounded draft-content ablation, one optional prespecified validation stratum."""
import hashlib,json,os,sys
from pathlib import Path
B=Path(__file__).resolve().parent;N=B.parent;ROOT=B.parents[1]
OLD=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1'
PREVIOUS=N/'probe3_review_operation_v1';MODEL_SCOPE=ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json'
SPLITS=ROOT/'overnight_exploration_20261113/gsm8k_candidate_v1/CANDIDATE_SPLITS.json'
STATUS='COMPLETE_DRAFT_ANCHOR_ZERO_UPDATE'
RULE='Return only the computed numerical value as an ASCII integer, decimal, or fraction. Do not output explanation, labels, units, hash signs, or placeholders.'
SYSTEM='Solve the given math problem. Do not use external tools.'
EXAMPLES=('<|im_start|>user\nWhat is 2 + 3? Return only the numerical value.<|im_end|>\n'
 '<|im_start|>assistant\n5<|im_end|>\n<|im_start|>user\nWhat is 6 times 7? Return only the numerical value.<|im_end|>\n<|im_start|>assistant\n42<|im_end|>\n')
MARKER='__DRAFT_ANCHOR_148a2c__'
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
    impl=read(B/'IMPLEMENTATION.json')
    for p,h in impl['source_sha256'].items():
        if sha(ROOT/p)!=h:raise RuntimeError('Source changed: '+p)
    return impl
class Registry:
    def __init__(self):
        if sha(SPLITS)!='06c038d25416cfeb596f2f69013a601d9731a6862ee6cbbda4b70ac535079a19':raise RuntimeError('Candidate split identity')
        pilot=read(SPLITS)['splits']['pilot'];ids=[g['ids'][0] for g in pilot]
        self.historical=tuple(ids[:4]);self.new_support=tuple(ids[8:12]);self.support=self.historical+self.new_support;self.query=tuple(ids[12:16])
        if len(set(self.support+self.query))!=12:raise RuntimeError('Task overlap')
        self.sha256=digest({'historical':self.historical,'support':self.new_support,'query':self.query,'policy':'night-draft-anchor-v1'})
    def split(self,key,phase):
        if phase=='initial' and key in self.support:return 'pilot'
        if phase=='query' and key in self.query:return 'iid_query'
        raise PermissionError('Actual ID outside anchored phase')
def prepare(codec,catalog,registry):
    setup()
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import CATALOGUE
    prior=read(PREVIOUS/'real_execution/prepared_requests.json')
    events=[json.loads(s) for s in (ROOT/'overnight_exploration_20261113/frozen_pilot_ready_v1/gpu_execution/flow/events.jsonl').read_text().splitlines()]
    drafts={e['receipt']:e['result']['kept_ids'] for e in events if e['event']=='generation_result'}
    planned=[];proof=[]
    for block in range(4):
        q=next(q for q in prior if q['metadata']['block']==block and q['metadata']['condition']=='S1');ids=q['input_ids'];draft=drafts[q['metadata']['draft_receipt']]
        matches=[i for i in range(len(ids)-len(draft)+1) if ids[i:i+len(draft)]==draft]
        if len(matches)!=1 or not draft:raise RuntimeError('Unique historical raw-draft token segment')
        i=matches[0];empty=ids[:i]+ids[i+len(draft):]
        for factor in ((0,1) if block%2==0 else (1,0)):
            row=json.loads(json.dumps(q));row['receipt']=len(planned);row['input_ids']=ids[:] if factor==0 else empty
            row['metadata']={**q['metadata'],'kind':'historical_review','condition':'PRESENT' if factor==0 else 'EMPTY',
              'draft_empty_factor':factor,'historical_receipt':q['receipt']}
            planned.append(row)
        proof.append({'block':block,'task_id':q['task_ids'][0],'historical_receipt':q['receipt'],'removed_draft_sha256':digest(draft),
          'unchanged_prefix_sha256':digest(ids[:i]),'unchanged_suffix_sha256':digest(ids[i+len(draft):]),'removed_tokens':len(draft)})
    from protocol import Renderer
    renderer=Renderer(codec);templates=[];policy=planned[0]['policy']
    for index,key in enumerate(registry.new_support+registry.query):
        phase='initial' if key in registry.new_support else 'query';task=catalog.public_task(key,phase)
        draft_ids=list(renderer.executor(task,renderer.parent,'draft'))
        if any(s in task['question'] for s in (MARKER,)+tuple(codec.special_text)):raise RuntimeError('Question/control collision')
        body='QUESTION:\n'+task['question']+'\n\nDRAFT:\n'+MARKER+'\n\nREVIEW GUIDANCE:\n'+CATALOGUE['REVIEW_RECOMPUTE'][1]+'\n\n'+RULE
        system=SYSTEM+' '+RULE;chat=codec.chat(system,body)
        boundary='<|im_start|>system\n'+system+'<|im_end|>\n'
        if not chat.startswith(boundary) or chat.count(MARKER)!=1:raise RuntimeError('Review chat/template contract')
        chat=boundary+EXAMPLES+chat[len(boundary):];left,right=chat.split(MARKER)
        prefix=list(codec.encode(left));suffix=list(codec.encode(right))
        if not 1<=len(draft_ids)<=2048 or len(prefix)+512+len(suffix)>2048:raise RuntimeError('Dynamic input envelope; no filtering')
        templates.append({'index':index,'task_id':key,'phase':phase,'draft_input_ids':draft_ids,'review_prefix_ids':prefix,'review_suffix_ids':suffix,
          'max_review_input_tokens':len(prefix)+512+len(suffix),'policy':policy})
    return planned,proof,templates
def authority(scope_path,auth_path):
    auth=read(auth_path)
    if auth.get('approved') is not True or auth.get('kind')!='NIGHT_PROBE_WITH_RESERVATION':raise PermissionError('No reserved night authority')
    scope=read(scope_path);impl=verify();cpu=read(B/'CPU_RESULTS.json')
    if auth['scope_sha256']!=digest(scope) or scope['implementation_sha256']!=digest(impl):raise PermissionError('Scope/code binding')
    if cpu['status']!='PASS_CPU_INTEGRATION' or scope['CPU_results_sha256']!=sha(B/'CPU_RESULTS.json'):raise RuntimeError('CPU gate')
    state=read(N/'STATE.json');active=state['active_run']
    if not active or active['run_id']!=scope['run_id'] or active['caps']!=scope['night_caps'] or state['model_resource_fault']:raise PermissionError('Budget allocation')
    if scope['out']!=str(B/'real_execution') or scope['supervision_out']!=str(B/'real_supervision'):raise PermissionError('Output namespace')
    return scope,read(MODEL_SCOPE)['model']
