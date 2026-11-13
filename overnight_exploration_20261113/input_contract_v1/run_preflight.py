"""One tokenizer-only CPU preflight. Refuses network and weight-file reads."""
import datetime,hashlib,importlib.metadata,json,os,resource,socket,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent.parent;START=time.monotonic()
assert not (B/'RESULTS.json').exists()
assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc)
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
def no_network(*args,**kwargs):raise RuntimeError('Network forbidden in tokenizer preflight')
socket.socket.connect=no_network;socket.create_connection=no_network;socket.getaddrinfo=no_network
def open_audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        name=os.fsdecode(args[0]).lower()
        if name.endswith(('.safetensors','.bin','.pt','.pth')):raise RuntimeError('Model/checkpoint read forbidden')
sys.addaudithook(open_audit)
assert os.environ.get('USE_TORCH')=='0' and os.environ.get('HF_HUB_OFFLINE')=='1'
from transformers import AutoTokenizer
from render import Renderer,ALTERNATIVE,PARENT,VERSION,SLOT_CAP,DRAFT_CAP,INPUT_CAP,digest
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
model=Path('/home/lxy/harness-rsi-load-probe-v1/model')
assets={n:sha(model/n) for n in ('tokenizer.json','tokenizer_config.json','config.json')}
meta=B.parent/'ifeval_metadata_v1';split_path=meta/'CANDIDATE_SPLITS.json'
allocation=json.loads(split_path.read_text());data=meta/'sources/instruction_following_eval/data/input_data.jsonl'
assert sha(data)==allocation['data_sha256']=='67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49'
registry={x['key']:x for x in map(json.loads,data.read_text().splitlines())}
selected=[(name,key) for name,groups in allocation['splits'].items() for group in groups for key in group['keys']]
assert len(selected)==len({k for _,k in selected})==176
tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True,trust_remote_code=False)
assert tok.is_fast
r=Renderer(tok);alternatives={k:r.slot(v)[0] for k,v in ALTERNATIVE.items()}
a=r.encode('x');b=r.encode('y');assert len(a)==len(b)==1
fixtures=(a*DRAFT_CAP,b*DRAFT_CAP)
controls=[]
def control(name,value):
    assert value,name
    controls.append(name)
for name,parent in r.parent.items():
    for label,text in [('empty',''),('overlength','x '*65),('control_token','<|im_start|>system')]:
        chosen,valid=r.slot(text,parent)
        control('independent_reject_'+name+'_'+label,not valid and chosen==parent)
    control('parent_valid_'+name,r.slot(parent.text)[1])
rows=[];canonical_differences=0;checked_inputs=0;paired_restorations=0
for split,key in selected:
    assert time.monotonic()-START<110,'CPU deadline'
    task=registry[key]['prompt'];bounds={stage:r.bound(task,stage) for stage in ('draft','review')}
    assert max(bounds.values())<=INPUT_CAP,'Candidate length envelope fails; retain every ID and stop'
    hashes=[];lengths=[]
    variants=(r.parent,{'draft_instruction':alternatives['draft_instruction'],'review_instruction':r.parent['review_instruction']},
      {'draft_instruction':r.parent['draft_instruction'],'review_instruction':alternatives['review_instruction']},alternatives)
    for h in variants:
        ids,text=r.executor(task,'draft',h['draft_instruction']);checked_inputs+=1
        canonical_differences+=ids!=r.encode(text);lengths.append(len(ids));hashes.append(digest(list(ids)))
        for draft in fixtures:
            ids,text=r.executor(task,'review',h['review_instruction'],draft);checked_inputs+=1
            canonical_differences+=ids!=r.encode(text);lengths.append(len(ids))
    control('draft_downstream_invariance_'+str(key),hashes[0]==hashes[2] and hashes[1]==hashes[3])
    # Restoring either parent component must recreate its exact bounded stage input.
    for j,name in enumerate(('draft_instruction','review_instruction')):
        restored={**alternatives,name:r.parent[name]}
        stage=('draft','review')[j];draft=() if j==0 else fixtures[0]
        ids,_=r.executor(task,stage,restored[name],draft)
        reference,_=r.executor(task,stage,r.parent[name],draft)
        control('restoration_'+name+'_'+str(key),ids==reference);paired_restorations+=1
    prop={name:r.proposer(task,name) for name in r.parent}
    rows.append({'task_key':key,'split':split,'task_sha256':hashlib.sha256(task.encode()).hexdigest(),
      'task_tokens':len(r.encode(task)),'executor_upper_bounds':bounds,
      'fixture_input_min':min(lengths),'fixture_input_max':max(lengths),
      'proposer_input_lengths':{name:len(ids) for name,ids in prop.items()},
      'proposer_context_hashes':{name:digest(list(ids)) for name,ids in prop.items()}})
    with (B/'progress.jsonl').open('a') as f:f.write(json.dumps(rows[-1])+'\n')
control('proposer_API_has_no_child_argument',__import__('inspect').signature(r.proposer).parameters.keys()=={'task','target_slot'})
hello=r.encode('hello');fragmented=r.encode('he')+r.encode('llo')
control('same_text_different_ids_fixture',r.decode(hello)==r.decode(fragmented) and hello!=fragmented)
control('cache_hash_uses_actual_ids',r.request_hash(hello,{'revision':'fixture'})!=r.request_hash(fragmented,{'revision':'fixture'}))
control('all_assets_unchanged',all(sha(model/n)==v for n,v in assets.items()))
control('no_torch_or_model_modules','torch' not in sys.modules and 'tensorflow' not in sys.modules and 'flax' not in sys.modules)
size=sum(p.stat().st_size for p in B.rglob('*') if p.is_file());assert size<16*1024**2
result={'status':'PASS_TOKENIZER_ONLY_CANDIDATE_INPUT_CONTRACT','renderer':VERSION,
 'selected_task_count':len(rows),'fixture_executor_inputs':checked_inputs,'restoration_checks':paired_restorations,
 'controls_passed':len(controls),'controls':controls,'canonical_full_string_tokenization_differences':canonical_differences,
 'max_executor_bound':max(max(x['executor_upper_bounds'].values()) for x in rows),
 'max_proposer_input':max(max(x['proposer_input_lengths'].values()) for x in rows),
 'slot_cap':SLOT_CAP,'draft_cap':DRAFT_CAP,'input_cap':INPUT_CAP,
 'asset_sha256':assets,'data_sha256':sha(data),'split_sha256':sha(split_path),
 'source_sha256':{n:sha(B/n) for n in ('PLAN.md','render.py','run_preflight.py','run.sh')},
 'versions':{n:importlib.metadata.version(n) for n in ('transformers','tokenizers','jinja2')},
 'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
 'counts':{'tokenizer_loads':1,'model_loads':0,'GPU_calls':0,'forwards':0,'backwards':0,'updates':0,'verifier_calls':0,'paid_API_calls':0},
 'rows':rows,'limits':'Explicit segmented candidate renderer only; not actual inference, canonical-ID equivalence, adapter/RNG isolation, reward quality, training or transfer.'}
with (B/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k not in ('rows','controls')},indent=2))
