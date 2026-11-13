"""One tokenizer load, all candidate inputs, and seven fixed feedback diagnostics."""
import datetime,hashlib,importlib.metadata,json,os,resource,socket,sys,time,unicodedata
from pathlib import Path
B=Path(__file__).resolve().parent;START=time.monotonic()
assert not (B/'RESULTS.json').exists()
assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc)
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
def deny(*args,**kwargs):raise RuntimeError('Tokenizer preflight network denied')
socket.socket.connect=deny;socket.getaddrinfo=deny;socket.create_connection=deny
def open_audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):
        raise RuntimeError('Weight/checkpoint read forbidden')
sys.addaudithook(open_audit)
assert os.environ.get('USE_TORCH')=='0' and os.environ.get('HF_HUB_OFFLINE')=='1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=B.parent/'gsm8k_pilot_cpu_v1';oldproof=json.loads((old/'RESULTS.json').read_text())
assert sha(old/'protocol.py')==oldproof['source_sha256']['protocol.py']
sys.path.insert(0,str(old))
from protocol import Registry,Renderer,Harness,SLOTS,OUTPUT,digest
from codec import HFCodec
from transformers import AutoTokenizer
model=Path('/home/lxy/harness-rsi-load-probe-v1/model')
assets={n:sha(model/n) for n in ('tokenizer.json','tokenizer_config.json','config.json')}
config=json.loads((model/'tokenizer_config.json').read_text());modelconfig=json.loads((model/'config.json').read_text())
tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True,trust_remote_code=False)
assert tok.is_fast
codec=HFCodec(tok,config,modelconfig,assets);renderer=Renderer(codec);registry=Registry()
source=B.parent/'gsm8k_candidate_v1';split_path=source/'CANDIDATE_SPLITS.json'
assert sha(split_path)=='06c038d25416cfeb596f2f69013a601d9731a6862ee6cbbda4b70ac535079a19'
allocation=json.loads(split_path.read_text());manifest=json.loads((source/'SOURCE_MANIFEST.json').read_text())
questions={}
for file in manifest['files']:
    if file['upstream_path'].endswith(('train.jsonl','test.jsonl')):
        path=source/'sources'/file['upstream_path'];assert sha(path)==file['sha256']
        for i,row in enumerate(map(json.loads,path.read_text().splitlines())):questions[f'gsm8k/{path.stem}/{i:05d}']=row['question']
selected=[(split,key) for split,groups in allocation['splits'].items() for group in groups for key in group['ids']]
assert len(selected)==len({k for _,k in selected})==176
variants=(renderer.parent,Harness(renderer.manual.draft_instruction,renderer.parent.review_instruction),
 Harness(renderer.parent.draft_instruction,renderer.manual.review_instruction),renderer.manual)
x=codec.encode('x');y=codec.encode('y');assert len(x)==len(y)==1
drafts=(x*512,y*512);rows=[];inputs=0;restorations=0;canonical_difference=0
with (B/'task_progress.jsonl').open('x') as log:
    for split,key in selected:
        assert time.monotonic()-START<140
        task={'id':key,'question':questions[key]};bounds={}
        for stage in ('draft','review'):
            bounds[stage]=sum(map(len,renderer.pieces(task,stage)))+64+(512 if stage=='review' else 0)
        assert max(bounds.values())<=2048,'Executor slot/draft envelope does not fit; stop without dropping'
        draft_hashes=[]
        for h in variants:
            ids=renderer.executor(task,h,'draft');text=codec.decode(ids);inputs+=1
            assert unicodedata.normalize('NFC',questions[key]) in text and OUTPUT in text
            canonical_difference+=tuple(ids)!=codec.encode(text);draft_hashes.append(digest(list(ids)))
            for draft in drafts:
                ids=renderer.executor(task,h,'review',draft);text=codec.decode(ids);inputs+=1
                assert unicodedata.normalize('NFC',questions[key]) in text and OUTPUT in text
                canonical_difference+=tuple(ids)!=codec.encode(text)
        assert draft_hashes[0]==draft_hashes[2] and draft_hashes[1]==draft_hashes[3]
        for j,name in enumerate(SLOTS):
            restored=Harness(renderer.parent.draft_instruction,renderer.manual.review_instruction) if j==0 else Harness(renderer.manual.draft_instruction,renderer.parent.review_instruction)
            stage=('draft','review')[j];draft=() if j==0 else drafts[0]
            assert renderer.executor(task,restored,stage,draft)==renderer.executor(task,renderer.parent,stage,draft)
            restorations+=1
        row={'id':key,'split':split,'question_sha256':hashlib.sha256(questions[key].encode()).hexdigest(),
          'question_NFC_changes_text':questions[key]!=unicodedata.normalize('NFC',questions[key]),'executor_upper_bounds':bounds}
        rows.append(row);log.write(json.dumps(row)+'\n');log.flush()

class PublicCatalog:
    def public_task(self,key,phase):
        registry.split(key,phase);return {'id':key,'question':questions[key]}
catalog=PublicCatalog()
fixtures=[('short_numeric',codec.encode('A short calculation.\n#### 42'),None),('ASCII_512',drafts[0],None)]
for label,char in [('newlines','\n'),('tabs','\t'),('quotes','"'),('backslashes','\\')]:
    choices=[(n,codec.encode(char*n)) for n in (1,4,16,64,128)]
    eligible=[(n,ids) for n,ids in choices if len(ids)==1 and not set(ids).intersection(codec.special_ids)]
    assert eligible,'No valid single-token run in frozen diagnostic choices'
    n,ids=max(eligible,key=lambda value:value[0]);fixtures.append((label,ids*48,{'character':char,'run_length':n,'single_token_id':ids[0]}))
unicode_choice=None
for char in ('🙂','汉','€'):
    ids=codec.encode(char)
    if len(ids)>1:
        unicode_choice=(x+ids*48,{'character':char,'token_ids':list(ids)});break
fixtures.append(('multibyte_prefix',unicode_choice[0] if unicode_choice else (),unicode_choice[1] if unicode_choice else {'unavailable':True}))
assert len(fixtures)==7
feedback=[]
with (B/'feedback_progress.jsonl').open('x') as log:
    for label,ids,choice in fixtures:
        assert len(ids)<=512 and not set(ids).intersection(codec.special_ids)
        observations=[{'task_id':key,'final_ids':list(ids),'metric':{'numeric_correct':False}} for key in registry.support]
        shared=renderer.shared(registry,catalog,observations);context=json.loads(shared)
        replacement=any('\ufffd' in x['question_prefix'] or '\ufffd' in x['parent_final_prefix'] for x in context['feedback'])
        for name in SLOTS:
            try:
                actor_ids=renderer.proposer(shared,name);rejected=False
            except RuntimeError as exc:
                if str(exc)!='Actor input cap; no feedback resizing':raise
                actor_ids=codec.last_encoded_ids;rejected=True
            assert rejected==(len(actor_ids)>2048)
            row={'fixture':label,'slot':name,'choice':choice,'parent_final_ids':list(ids),
             'full_parent_decodes_without_replacement':'\ufffd' not in codec.decode(ids),
             'parent_prefix_sample':context['feedback'][0]['parent_final_prefix'],
             'feedback_contains_replacement_char':replacement,'actual_actor_input_tokens':len(actor_ids),
             'rejected_before_generation':rejected,'shared_sha256':hashlib.sha256(shared).hexdigest(),
             'input_ids_sha256':digest(list(actor_ids))}
            feedback.append(row);log.write(json.dumps(row)+'\n');log.flush()

assert all(sha(model/n)==value for n,value in assets.items())
assert 'torch' not in sys.modules and 'tensorflow' not in sys.modules and 'flax' not in sys.modules
assert sha(old/'protocol.py')==oldproof['source_sha256']['protocol.py']
overflow=sorted({x['fixture'] for x in feedback if x['rejected_before_generation']})
replacement=sorted({x['fixture'] for x in feedback if x['feedback_contains_replacement_char']})
result={'status':'EXECUTOR_INPUT_PASS_FEEDBACK_MODIFY' if overflow or replacement else 'PASS_FIXED_TOKENIZER_FIXTURES_ONLY',
 'candidate_tasks':176,'fixture_executor_inputs':inputs,'restoration_checks':restorations,
 'canonical_ID_difference_fixtures':canonical_difference,'max_executor_bound':max(max(x['executor_upper_bounds'].values()) for x in rows),
 'NFC_changed_questions':sum(x['question_NFC_changes_text'] for x in rows),
 'feedback_fixtures':7,'actor_input_checks':len(feedback),'feedback_overflow_fixtures':overflow,
 'feedback_replacement_fixtures':replacement,'max_actor_fixture_input':max(x['actual_actor_input_tokens'] for x in feedback),
 'codec_identity':codec.identity,'eos_id':codec.eos_id,'tokenizer_vocabulary_IDs':len(codec.valid_ids),
 'embedding_vocabulary_size':codec.embedding_size,'padding_IDs_absent_from_tokenizer':len(codec.padding_ids),
 'added_control_IDs':len(codec.added_ids),'future_suppressed_IDs':sorted(codec.special_ids-{codec.eos_id}),
 'asset_sha256':assets,'old_protocol_sha256':sha(old/'protocol.py'),'split_sha256':sha(split_path),
 'source_sha256':{n:sha(B/n) for n in ('PLAN.md','codec.py','preflight.py','run.sh')},
 'versions':{n:importlib.metadata.version(n) for n in ('transformers','tokenizers','jinja2')},
 'counts':{'tokenizer_loads':1,'model_loads':0,'forwards':0,'backwards':0,'GPU_calls':0,'updates':0,'scoring_calls':0,'paid_API_calls':0},
 'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
 'limits':'Fixed tokenizer diagnostics, not observed model output frequency, behavior, real probabilities, training or transfer.'}
assert sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<16*1024**2
with (B/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k!='future_suppressed_IDs'},indent=2))
