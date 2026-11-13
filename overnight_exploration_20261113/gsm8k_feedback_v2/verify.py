"""One local tokenizer load plus a scripted mock flow. No model/backend weights."""
import datetime,hashlib,importlib.metadata,json,os,resource,socket,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;START=time.monotonic()
assert not (B/'RESULTS.json').exists()
assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc)
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
def deny(*args,**kwargs):raise RuntimeError('Offline v2 verification forbids networking')
socket.socket.connect=deny;socket.getaddrinfo=deny;socket.create_connection=deny
def open_audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):
        raise RuntimeError('Weight/checkpoint read forbidden')
sys.addaudithook(open_audit)
assert os.environ.get('USE_TORCH')=='0' and os.environ.get('HF_HUB_OFFLINE')=='1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=B.parent/'gsm8k_pilot_cpu_v1';token_old=B.parent/'gsm8k_tokenizer_v1'
anchors={}
for folder,names in [(old,('protocol.py','runner.py')),(token_old,('codec.py',))]:
    proof=json.loads((folder/'RESULTS.json').read_text())
    for name in names:
        assert sha(folder/name)==proof['source_sha256'][name]
        anchors[str((folder/name).relative_to(B.parent))]=sha(folder/name)
sys.path.insert(0,str(old));from protocol import Registry,Renderer as BaseRenderer,SLOTS,digest,read_journal
from runner import Engine
sys.path.insert(0,str(token_old));from codec import HFCodec
from feedback import FeedbackRenderer,VERSION
from transformers import AutoTokenizer
model=Path('/home/lxy/harness-rsi-load-probe-v1/model')
assets={n:sha(model/n) for n in ('tokenizer.json','tokenizer_config.json','config.json')}
prior=json.loads((token_old/'RESULTS.json').read_text());assert assets==prior['asset_sha256']
tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True,trust_remote_code=False);assert tok.is_fast
codec=HFCodec(tok,json.loads((model/'tokenizer_config.json').read_text()),json.loads((model/'config.json').read_text()),assets)
assert codec.identity==prior['codec_identity']
registry=Registry();renderer=FeedbackRenderer(codec,registry);controls=[]
def check(name,value):
    assert value,name
    controls.append(name)
bound,bound_rows=renderer.actor_bound();check('all32_fixed_layout_bounds_fit',len(bound_rows)==32 and bound<=2048)
check('Executor_method_unchanged',FeedbackRenderer.executor is BaseRenderer.executor)
source=B.parent/'gsm8k_candidate_v1';manifest=json.loads((source/'SOURCE_MANIFEST.json').read_text());questions={}
for file in manifest['files']:
    if file['upstream_path'].endswith(('train.jsonl','test.jsonl')):
        path=source/'sources'/file['upstream_path'];assert sha(path)==file['sha256']
        for i,row in enumerate(map(json.loads,path.read_text().splitlines())):questions[f'gsm8k/{path.stem}/{i:05d}']=row['question']
class PublicCatalog:
    def public_task(self,key,phase):registry.split(key,phase);return {'id':key,'question':questions[key]}
catalog=PublicCatalog();fixtures=[]
for row in map(json.loads,(token_old/'feedback_progress.jsonl').read_text().splitlines()):
    if row['slot']=='draft_instruction' and not (row['choice'] or {}).get('unavailable'):
        fixtures.append((row['fixture'],tuple(row['parent_final_ids']),row['actual_actor_input_tokens']))
check('reuse_exact_six_saved_v1_fixtures',len(fixtures)==6)
# GPT2 ByteLevel byte-alphabet mapping, verified against this actual tokenizer decoder.
kept=list(range(33,127))+list(range(161,173))+list(range(174,256));alphabet={x:chr(x) for x in kept};extra=256
for value in range(256):
    if value not in alphabet:alphabet[value]=chr(extra);extra+=1
vocab=tok.get_vocab();emoji_ids=tuple(vocab[alphabet[x]] for x in '🙂'.encode())
check('raw_four_byte_IDs_decode_same_emoji',len(emoji_ids)==4 and codec.decode(emoji_ids)=='🙂')
x=tuple(codec.encode('x'));check('single_ASCII_control_ID',len(x)==1)
fixtures.extend([('raw_UTF8_cut',x*45+emoji_ids,None),('raw_UTF8_complete',x*44+emoji_ids,None)])
rows=[]
with (B/'feedback_progress.jsonl').open('x') as log:
    for label,full,old_length in fixtures:
        assert time.monotonic()-START<165
        observations=[{'task_id':key,'final_ids':list(full),'metric':{'numeric_correct':False}} for key in registry.support]
        shared=renderer.shared(registry,catalog,observations);context=json.loads(shared)
        for name in SLOTS:
            ids=renderer.proposer(shared,name)
            check(label+'_'+name+'_fits_bound',len(ids)<=bound)
            check(label+'_'+name+'_valid_decoding','\ufffd' not in codec.decode(ids))
            row={'fixture':label,'slot':name,'source_final_ids':list(full),'actor_input_tokens':len(ids),
             'prior_v1_actor_tokens':old_length,'shared_sha256':hashlib.sha256(shared).hexdigest(),
             'input_ids_sha256':digest(list(ids)),'answer_prefix_stats':[x['answer_prefix_stats'] for x in context['feedback']]}
            rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
        if label=='raw_UTF8_cut':check('cut_drops_three_tail_IDs_per_support',all(x['answer_prefix_stats']['UTF8_tail_trim_tokens']==3 and len(x['answer_ids'])==45 for x in context['feedback']))
        if label=='raw_UTF8_complete':check('complete_boundary_keeps_all48_IDs',all(x['answer_prefix_stats']['UTF8_tail_trim_tokens']==0 and len(x['answer_ids'])==48 for x in context['feedback']))
for label,values in [('invalid_complete_UTF8',x*45+emoji_ids[:3]),('parent_contains_EOS',(codec.eos_id,))]:
    try:renderer.safe_prefix(values,48)
    except ValueError:check(label+'_rejected',True)
    else:raise AssertionError(label)

# Single complete flow. Real tokenizer, but questions/answers/targets are SCRIPTED fixtures.
sys.path.insert(0,str(source));from score import score,parse_number
class FixtureCatalog:
    kind='HANDWRITTEN_NOT_GSM8K_EVALUATION'
    def __init__(self):self.scoring_calls=0
    def public_task(self,key,phase):registry.split(key,phase);return {'id':key,'question':'MOCK reusable-harness question '+key.rsplit('/',1)[-1]}
    def score(self,key,response,phase):
        registry.split(key,phase);self.scoring_calls+=1
        return score(response,parse_number('42' if phase=='initial' else '43'))
class Backend:
    kind='SCRIPTED_MOCK_NO_MODEL'
    def __init__(self):self.calls=0;self.requests=[]
    def generate(self,payload):
        request=json.loads(payload);self.calls+=1;assert self.calls<=60;self.requests.append(request)
        if request['role']=='proposer':text='Candidate'+str(request['metadata']['candidate'])+' '+request['metadata']['slot']+' instruction.'
        elif request['phase']=='initial' and request['metadata']['harness']=='parent':text='\t'*768
        elif request['phase']=='query':text='#### '+('42' if request['metadata']['harness']=='candidate0' else '43')
        else:text='#### '+('42' if request['metadata']['harness']=='candidate0' else '41')
        generated=tuple(codec.encode(text))+(codec.eos_id,)
        return {'generated_ids':generated,'input_tokens':len(request['input_ids']),'finish_reason':'eos',
          'logprobs':[-.125]*len(generated) if request['role']=='proposer' else []}
fixture_catalog=FixtureCatalog();backend=Backend()
engine=Engine(B/'execution',registry,fixture_catalog,codec,renderer,backend)
summary=engine.run();journal=read_journal(B/'execution/ledger.jsonl',registry)
check('integrated_budget28episodes60mock_calls',backend.calls==60 and summary['resources']['completed_episodes']==28)
check('synthetic_scoring_exactly28',fixture_catalog.scoring_calls==28)
check('candidate_chosen_without_query_reselection',summary['selected']['name']=='candidate0' and all(not v['metric']['numeric_correct'] for v in summary['query']['selected']))
actor=[q for q in backend.requests if q['role']=='proposer']
check('four_immutable_requests_same_context',len(actor)==4 and len({q['metadata']['shared_context_hash'] for q in actor})==1)
check('actor_inputs_within_additive_bound',all(len(q['input_ids'])<=bound for q in actor))
check('streams_unique_no_extra_samples',len({q['stream_id'] for q in actor})==4)
check('EOS_score_retained',all(len(x['original']['raw_logprobs'])==len(x['original']['generated_ids']) and x['original']['generated_ids'][-1]==codec.eos_id for x in summary['sampling']))
check('read_only_journal_matches_resources',journal['state']['charged']==engine.ledger.core.charged and not journal['pending_or_failed_receipts'])
check('no_model_framework_imports',not {'torch','tensorflow','flax'}.intersection(sys.modules))
check('assets_and_frozen_dependencies_unchanged',all(sha(model/n)==value for n,value in assets.items()) and
 all(sha(B.parent/key)==value for key,value in anchors.items()))
prepared=json.loads((B/'PREPARED.json').read_text())
check('new_frozen_sources_unchanged',all(sha(B/row['file'])==row['sha256'] for row in prepared['files']))
check('artifact_limit',sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<16*1024**2)
result={'status':'PASS_CPU_FEEDBACK_V2_BOUND_AND_MOCK_FLOW_ONLY','controls_passed':len(controls),'controls':controls,
 'actor_bound':bound,'bound_rows':bound_rows,'fixed_layouts':32,'feedback_fixtures':8,'feedback_checks':len(rows),
 'old_overflow_fixture_tokens':3503,'new_max_fixed_feedback_tokens':max(row['actor_input_tokens'] for row in rows),
 'raw_UTF8_byte_IDs':list(emoji_ids),'old_source_anchors':anchors,'asset_sha256':assets,'codec_identity':codec.identity,
 'counts':{'tokenizer_loads':1,'mock_generation_calls':backend.calls,'synthetic_score_calls':fixture_catalog.scoring_calls,
 'model_loads':0,'real_Executor_calls':0,'GPU_calls':0,'forwards':0,'backwards':0,'updates':0,'paid_API_calls':0},
 'resources':summary['resources'],'journal_last_hash':journal['last_hash'],'journal_records':journal['records'],
 'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
 'prepared_sha256':sha(B/'PREPARED.json'),'source_sha256':{x['file']:x['sha256'] for x in prepared['files']},
 'versions':{name:importlib.metadata.version(name) for name in ('transformers','tokenizers','jinja2')},
 'limits':'No actual model, probabilities, RNG/KV isolation, throughput, learning, benchmark score or transfer evidence.'}
with (B/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k not in ('controls','bound_rows')},indent=2))
