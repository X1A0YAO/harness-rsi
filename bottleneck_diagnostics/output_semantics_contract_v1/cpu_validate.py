"""One CPU-only contract validation. No torch/transformers/weights/GPU/network."""
import builtins,hashlib,importlib.metadata,json,os,sys,time,traceback
from fractions import Fraction
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];START=time.monotonic();CONTROLS=[]
ORIGINAL_IMPORT=builtins.__import__
def guarded(name,*args,**kwargs):
    if name.split('.')[0] in ('torch','transformers','peft','bitsandbytes','accelerate','safetensors'):
        raise RuntimeError('Model stack imports forbidden')
    return ORIGINAL_IMPORT(name,*args,**kwargs)
builtins.__import__=guarded
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):raise RuntimeError('Weight read forbidden')
    if event in ('subprocess.Popen','socket.connect','socket.getaddrinfo'):raise RuntimeError('No child, GPU CLI or network allowed')
sys.addaudithook(audit)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
def check(name,ok):
    if not ok:raise AssertionError(name)
    CONTROLS.append(name)
def main():
    check('CPU_only_environment',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    manifest=read(B/'SOURCE_MANIFEST.json');fixtures=read(B/'FIXTURES.json')
    for p,h in manifest['source_sha256'].items():check('source_'+p,sha(ROOT/p)==h)
    from contracts import answer_value,operation_id,triage_instruction,copied_eight_words,CATALOGUE,_metric
    values=[]
    for i,text in enumerate(fixtures['number_positive']):
        r=answer_value(text,role='EXECUTOR_VALUE');check('number_positive_'+str(i),r['accepted'] and _metric.final_answer(r['rendered'])==Fraction(r['value']))
        values.append({'raw':text,'result':r})
    for i,text in enumerate(fixtures['number_negative']):
        r=answer_value(text,role='EXECUTOR_VALUE');check('number_negative_'+str(i),not r['accepted'] and r['rendered'] is None)
        values.append({'raw':text,'result':r})
    check('wrong_role_cannot_serialize_answer',not answer_value('7680',role='PROPOSER_INSTRUCTION')['accepted'])
    for n in range(-25,26):
        for d in range(1,10):
            r=answer_value(f'{n}/{d}',role='EXECUTOR_VALUE')
            check(f'roundtrip_{n}_{d}',r['accepted'] and _metric.final_answer(r['rendered'])==Fraction(n,d))
    # No body extraction, placeholder replacement, gold argument, or answer synthesis.
    check('legacy_correct_answer_not_silently_reinterpreted',not answer_value('#### 7680',role='EXECUTOR_VALUE')['accepted'])
    check('explanation_not_salvaged',not answer_value('The arithmetic gives 140.\n#### <number>.',role='EXECUTOR_VALUE')['accepted'])
    for key,(slot,text) in CATALOGUE.items():
        r=operation_id(key,slot=slot);check('catalogue_'+key,r['accepted'] and r['rendered_instruction']==text)
        other='review_instruction' if slot=='draft_instruction' else 'draft_instruction'
        check('wrong_slot_'+key,not operation_id(key,slot=other)['accepted'])
    for i,text in enumerate(['7680','DRAFT_MAGIC','"DRAFT_EQUATION"','DRAFT_BASE\nDRAFT_EQUATION','draft_base','DRAFT_BASE; execute','ＤＲＡＦＴ_BASE','{"id":"DRAFT_BASE"}','DRAFT_BASE\x00','']):
        check('opcode_negative_'+str(i),not operation_id(text,slot='draft_instruction')['accepted'])
    check('unknown_slot',not operation_id('DRAFT_BASE',slot='unknown')['accepted'])
    triage=[]
    for case in fixtures['triage']:
        r=triage_instruction(case['text'],public_prompt='The instruction must apply to other questions; do not copy an example answer.')
        check('triage_not_quality_oracle_'+str(len(triage)),r['quality_certified'] is False)
        triage.append({**case,'triage':r,'candidate_accepts':r['route']=='CANDIDATE'})
    confusion={group:{'usable_candidates':sum(x['intended_usable'] and x['candidate_accepts'] for x in triage if x['set']==group),
      'usable_held_or_rejected':sum(x['intended_usable'] and not x['candidate_accepts'] for x in triage if x['set']==group),
      'unusable_candidates':sum(not x['intended_usable'] and x['candidate_accepts'] for x in triage if x['set']==group),
      'unusable_held_or_rejected':sum(not x['intended_usable'] and not x['candidate_accepts'] for x in triage if x['set']==group)} for group in ('basic','stress')}
    dump(B/'SEMANTIC_FIXTURE_RESULTS.json',{'labels_are_author_written_not_independent_human_truth':True,
      'confusion':confusion,'cases':triage,'semantic_errors_are_results_not_a_reason_to_tune_after_execution':True})
    check('tokenizer_asset_identity',sha(manifest['tokenizer_path'])==manifest['tokenizer_sha256'])
    check('tokenizer_version',importlib.metadata.version('tokenizers')==manifest['tokenizers_version'])
    os.environ['TOKENIZERS_PARALLELISM']='false';os.environ['RAYON_NUM_THREADS']='1'
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(manifest['tokenizer_path'])  # The only tokenizer initialization.
    old=ROOT/'bottleneck_diagnostics/format_proposer_probe_v1'
    requests=read(old/'real_execution_20261114/prepared_requests.json');flow=read(old/'real_execution_20261114/flow/summary.json')
    prompts=[];historical=[]
    for q,r in zip(requests,flow['responses']):
        check('saved_output_decode_'+str(q['receipt']),tokenizer.decode(r['result']['kept_ids'],skip_special_tokens=False)==r['result']['text'])
        prompt=tokenizer.decode(q['input_ids'],skip_special_tokens=False)
        prompts.append({'receipt':q['receipt'],'metadata':q['metadata'],'prompt_ids_sha256':digest(q['input_ids']),'full_prompt_text':prompt})
        if q['role']=='proposer':
            result=triage_instruction(r['result']['text'],public_prompt=prompt)
            historical.append({'receipt':q['receipt'],'metadata':q['metadata'],'text':r['result']['text'],
              'formal_valid_in_original_run':r['formal_slot_valid'],'triage':result,
              'full_prompt_copy_8_words':copied_eight_words(r['result']['text'],prompt)})
    dump(B/'HISTORICAL_FULL_PROMPTS.json',prompts)
    dump(B/'HISTORICAL_SEMANTIC_REPLAY.json',{'no_old_score_modified':True,'fresh_model_calls':0,'items':historical})
    # Replay as out-of-domain raw strings only, never claim this is a new value-mode model evaluation.
    replay=[{'receipt':r['receipt'],'new_interface_result':answer_value(r['result']['text'],role='EXECUTOR_VALUE'),
      'original_metric_unchanged':r['metric']} for r in flow['responses'][:8]]
    dump(B/'HISTORICAL_ANSWER_REJECTION_REPLAY.json',{'not_a_model_counterfactual':True,'items':replay})
    catalogue_tokens={k:{'wire_tokens':len(tokenizer.encode(k,add_special_tokens=False).ids),
      'instruction_tokens':len(tokenizer.encode(text,add_special_tokens=False).ids),'slot':slot} for k,(slot,text) in CATALOGUE.items()}
    check('all_catalogue_instructions_fit_old_64_token_slots',all(x['instruction_tokens']<=64 and x['wire_tokens']<=64 for x in catalogue_tokens.values()))
    from pilot_inputs import prepare,VALUE_RULE
    planned,diffs=prepare(tokenizer)
    check('pending_16_requests_eight_per_axis',len(planned)==16 and sum(q['metadata']['axis']=='A' for q in planned)==8)
    check('same_output_cap_both_arms',all(q['max_new_tokens']==64 for q in planned))
    check('output_attempt_budget_1024',sum(q['max_new_tokens'] for q in planned)==1024)
    check('input_prompt_budget',sum(len(q['input_ids']) for q in planned)<=32768 and max(len(q['input_ids']) for q in planned)<=2048)
    for i in range(8,16,2):check('paired_actor_stream_'+str(i),planned[i]['stream_id']==planned[i+1]['stream_id'])
    dump(B/'PENDING_REQUESTS.json',planned);dump(B/'PENDING_PROMPT_DIFFS.json',diffs)
    expected=read(old/'EXECUTION_ARCHIVE.json')
    check('old_execution_archive',sha(old/expected['archive'])==expected['sha256'])
    for p,h in expected['members'].items():check('old_raw_unchanged_'+p,sha(old/p)==h)
    for p,h in manifest['source_sha256'].items():check('source_after_'+p,sha(ROOT/p)==h)
    heavy=[k for k in ('torch','transformers','peft','bitsandbytes','accelerate','safetensors') if k in sys.modules]
    check('no_model_stack_imports',not heavy)
    total=sum(p.stat().st_size for p in B.rglob('*') if p.is_file())
    check('CPU_artifact_cap',total+1024**2<16777216)
    result={'status':'PASS_CPU_INTERFACE_CHECKS_SEMANTIC_HEURISTIC_LIMITATIONS_MEASURED','controls':len(CONTROLS),
      'control_names':CONTROLS,'elapsed_seconds':time.monotonic()-START,'model_loads':0,'tokenizer_loads':1,
      'tokenizer_backend':'tokenizers 0.22.2 Rust JSON tokenizer; no HF/model stack','GPU_calls':0,'model_requests':0,
      'backwards':0,'updates':0,'paid_API_calls':0,'network_calls':0,'real_host_queries':0,
      'number_positive_cases':len(fixtures['number_positive']),'number_negative_cases':len(fixtures['number_negative']),
      'rational_roundtrips':51*9,'semantic_confusion':confusion,'semantic_utility_certified':False,
      'catalogue_token_counts':catalogue_tokens,'historical_prompts_fully_decoded':16,'historical_output_decode_matches':16,
      'historical_proposer_routes':{arm:{route:sum(x['metadata']['arm']==arm and x['triage']['route']==route for x in historical)
        for route in ('REJECT','REVIEW','CANDIDATE')} for arm in ('P0','P1')},
      'full_prompt_copy_8_words':{arm:sum(x['metadata']['arm']==arm and x['full_prompt_copy_8_words'] for x in historical) for arm in ('P0','P1')},
      'pending_prompt_max_tokens':max(len(q['input_ids']) for q in planned),
      'pending_total_input_tokens':sum(len(q['input_ids']) for q in planned),'pending_requests_sha256':digest(planned),
      'artifact_bytes_before_results':total,'original_scores_and_weights_unchanged':True,
      'new_model_diagnostic_approved':False}
    dump(B/'CPU_RESULTS.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        dump(B/'CPU_FAILURE.json',{'status':'STOP_CPU_VALIDATION','error':repr(exc),'traceback':traceback.format_exc(),
          'controls_passed':CONTROLS,'elapsed_seconds':time.monotonic()-START});raise
