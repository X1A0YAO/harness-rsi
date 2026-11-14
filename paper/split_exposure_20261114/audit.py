"""Saved request exposure plus exhaustive ID-role checks; no questions, labels or models."""
import ast,builtins,collections,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];B=Path(__file__).resolve().parent;START=time.monotonic()
original_import=builtins.__import__
def guarded(name,*args,**kw):
    if name.split('.')[0] in ('torch','transformers','tokenizers','peft','bitsandbytes','safetensors','accelerate'):raise RuntimeError('No model/tokenizer imports')
    return original_import(name,*args,**kw)
builtins.__import__=guarded
def security(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        name=os.fsdecode(args[0]).replace('\\','/')
        if name.endswith(('.safetensors','.bin','.pt','.pth')) or '/sources/' in name:raise RuntimeError('No weights or corpus question/gold files')
    if event in ('subprocess.Popen','socket.connect','socket.getaddrinfo'):raise RuntimeError('No subprocess/network')
sys.addaudithook(security)
from access_contract import AccessContract,PURPOSES,CANDIDATES
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,v):
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    for p in B.glob('*.py'):ast.parse(p.read_text())
    c=AccessContract();split_data=read(CANDIDATES)
    paths=[CANDIDATES,B/'access_contract.py',Path(__file__)]
    runs=[('initial','overnight_exploration_20261113/frozen_pilot_ready_v1/gpu_execution/flow/requests.jsonl',
      'overnight_exploration_20261113/frozen_pilot_ready_v1/gpu_execution/worker_summary.json'),
      ('format','bottleneck_diagnostics/format_proposer_probe_v1/real_execution_20261114/prepared_requests.json',
      'bottleneck_diagnostics/format_proposer_probe_v1/real_execution_20261114/worker_summary.json'),
      ('semantics','bottleneck_diagnostics/output_semantics_execution_v1/real_execution/prepared_requests.json',
      'bottleneck_diagnostics/output_semantics_execution_v1/real_execution/worker_summary.json')]
    for _,a,b in runs:paths.extend((ROOT/a,ROOT/b))
    for _,a,_ in runs[1:]:paths.append((ROOT/a).parent/'flow/summary.json')
    pins={str(p.relative_to(ROOT)):sha(p) for p in paths}
    dump(B/'SOURCE_MANIFEST.json',{'source_sha256':pins,'budget':{'wall_seconds':60,'model_loads':0,'GPU_calls':0,'tokenizer_loads':0,'new_task_scores':0,'paid_API_calls':0},
      'scope':'ID/group metadata and saved request membership; no question/gold inspection or model execution'})
    inventory=[];by_task=collections.defaultdict(list);role_counts=collections.Counter()
    for label,a,b in runs:
        p=ROOT/a;requests=[json.loads(s) for s in p.read_text().splitlines()] if p.suffix=='.jsonl' else read(p)
        w=read(ROOT/b);expected=w['counts']['generation_requests'] if label=='initial' else w['high_level_requests']
        if len(requests)!=expected:raise RuntimeError('Request/worker count mismatch')
        if label!='initial':
            flow=read(p.parent/'flow/summary.json')
            if len(flow['responses'])!=len(requests):raise RuntimeError('Prepared/actual response count mismatch')
        for q in requests:
            ids=q['task_ids'];role=q['role'];phase=q['phase'];receipt=q['receipt'];role_counts[role]+=1
            actual={i:c.membership.get(i) for i in ids}
            if any(v is None for v in actual.values()):raise RuntimeError('Unregistered exposure')
            purpose='pilot_feedback' if role=='proposer' or phase!='query' else 'pilot_query'
            for i in ids:
                c.authorize(role,purpose,i)
                by_task[i].append({'run':label,'receipt':receipt,'role':role,'phase':phase,'purpose':purpose})
            inventory.append({'run':label,'receipt':receipt,'role':role,'phase':phase,'task_ids':ids,'actual_manifest_membership':actual,
              'semantic_purpose':purpose,'interpretation':'Declared request IDs only; not proof about arbitrary encoded prompt content'})
    # Scores replay the four existing proposer requests; no new task exposure.
    first_worker=read(ROOT/runs[0][2]);replays=first_worker['replays'];initial_requests=inventory[:44]
    replay_ids=[]
    for r in replays:
        q=next(q for q in initial_requests if q['receipt']==r['receipt'])
        if q['role']!='proposer':raise RuntimeError('Unexpected replay role')
        replay_ids.append({'generation_receipt':r['receipt'],'task_ids':q['task_ids'],'no_new_task_ID':True})
    decisions=[];allowed=denied=0
    for role in ('proposer','executor'):
        for purpose in PURPOSES:
            for task_id in sorted(c.membership):
                actual_split=c.membership[task_id]
                # Independent expected predicate from group membership and fixed pilot positions.
                expected_ids={
                  'pilot_feedback':c.splits['pilot'][:4],'pilot_query':c.splits['pilot'][4:8],
                  'train_feedback':c.splits['train'],'dev_selection':c.splits['dev'],
                  'transfer_support':c.splits['transfer_support'],'iid_sealed':c.splits['iid_query'],
                  'transfer_sealed':c.splits['transfer_query']}[purpose]
                expected=task_id in expected_ids and (role=='executor' or purpose in ('pilot_feedback','train_feedback','transfer_support'))
                try:c.authorize(role,purpose,task_id);accepted=True
                except PermissionError:accepted=False
                if accepted!=expected:raise RuntimeError('ID-role matrix mismatch')
                allowed+=accepted;denied+=not accepted
                decisions.append({'role':role,'purpose':purpose,'task_id':task_id,'actual_manifest_split':actual_split,'accepted':accepted})
    if (allowed,denied)!=(252,2212):raise RuntimeError('Unexpected matrix dimensions')
    failures=[]
    for role,purpose,key in [('proposer','iid_sealed',c.splits['iid_query'][0]),('proposer','train_feedback',c.splits['iid_query'][0]),
      ('proposer','pilot_feedback',c.splits['pilot'][4]),('executor','train_feedback','gsm8k/train/99999'),
      ('trainer','train_feedback',c.splits['train'][0]),('executor','typo',c.splits['train'][0])]:
        try:c.authorize(role,purpose,key)
        except PermissionError:failures.append({'role':role,'purpose':purpose,'task_id':key,'rejected':True})
        else:raise RuntimeError('Adversarial request passed')
    seen=set(by_task);expected_seen=set(c.splits['pilot'][:8])
    if seen!=expected_seen or role_counts!={'executor':56,'proposer':20}:raise RuntimeError('Historical exposure differs from expectation')
    if set(i for q in inventory if q['role']=='proposer' for i in q['task_ids'])!=set(c.splits['pilot'][:4]):raise RuntimeError('Unexpected proposer task IDs')
    per_split={name:{'candidate_groups':len(split_data['splits'][name]),'candidate_IDs':len(ids),
      'IDs_in_recorded_generations':sorted(set(ids)&seen),'IDs_not_in_recorded_generations':len(set(ids)-seen)} for name,ids in c.splits.items()}
    checks={p:sha(ROOT/p)==h for p,h in pins.items()}
    if not all(checks.values()):raise RuntimeError('Source changed')
    dump(B/'INVENTORY.json',{'generation_requests':inventory,'score_replays':replay_ids,'task_ID_exposures':dict(by_task)})
    dump(B/'ACCESS_MATRIX.json',{'decisions':decisions,'adversarial_checks':failures,'allowed':allowed,'denied':denied,'not_a_security_sandbox':True})
    result={'status':'PASS_METADATA_EXPOSURE_AND_OFFLINE_CONTRACT','source_checks':checks,'split_counts':per_split,
      'generation_request_role_counts':dict(role_counts),'distinct_recorded_task_IDs':len(seen),'proposer_distinct_task_IDs':4,
      'official_test_IDs_in_recorded_generations':sum(i.startswith('gsm8k/test/') for i in seen),
      'score_replays':len(replays),'access_decisions':len(decisions),'allowed':allowed,'denied':denied,'adversarial_rejections':len(failures),
      'new_model_loads':0,'new_GPU_calls':0,'new_tokenizer_loads':0,'new_task_scores':0,'new_training_updates':0,'paid_API_calls':0,
      'elapsed_seconds':time.monotonic()-START,'run_authorization':False,
      'limits':['Declared task IDs do not prove arbitrary prompt-content isolation','No pretraining decontamination or human blindness claim',
        'Official test membership is not task-family OOD','Reference API not integrated into REAL worker; no new runner or scale authorization',
        'Pilot queries are development evidence from the official training split, not final tests']}
    if time.monotonic()-START>60:raise RuntimeError('CPU budget')
    dump(B/'RESULTS.json',result)
    print({k:v for k,v in result.items() if k not in ('source_checks','split_counts','limits')},flush=True)
if __name__=='__main__':main()
