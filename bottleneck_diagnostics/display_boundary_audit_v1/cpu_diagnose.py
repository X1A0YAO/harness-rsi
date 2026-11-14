"""Saved-prefix and prompt audit, plus CPU preparation of an unapproved factorial."""
import ast,builtins,hashlib,importlib.metadata,json,os,sys,time,traceback,collections
from fractions import Fraction
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];START=time.monotonic();CONTROLS=[]
ORIGINAL_IMPORT=builtins.__import__
def guarded(name,*args,**kw):
    if name.split('.')[0] in ('torch','transformers','peft','bitsandbytes','safetensors','accelerate'):raise RuntimeError('No model stack allowed')
    return ORIGINAL_IMPORT(name,*args,**kw)
builtins.__import__=guarded
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):raise RuntimeError('No weight reads')
    if event in ('subprocess.Popen','socket.connect','socket.getaddrinfo'):raise RuntimeError('No subprocess/GPU CLI/network')
sys.addaudithook(audit)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
def check(name,ok):
    if not ok:raise AssertionError(name)
    CONTROLS.append(name)
def main():
    check('CPU_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    manifest=read(B/'SOURCE_MANIFEST.json')
    for p,h in manifest['source_sha256'].items():check('source_'+p,sha(ROOT/p)==h)
    from prefix_contracts import value_impossibility_witness,opcode_prefix_extendable,CATALOGUE
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import answer_value,operation_id
    for n in range(-25,26):
        for d in range(1,10):
            text=str(Fraction(n,d));check(f'valid_value_no_false_witness_{n}_{d}',all(value_impossibility_witness(text[:i]) is None for i in range(len(text)+1)))
    for prefix,suffix in (('+','42'),('1/','2'),('0.','5'),('1,','000')):
        check('recoverable_numeric_'+prefix,value_impossibility_witness(prefix) is None and answer_value(prefix+suffix,role='EXECUTOR_VALUE')['accepted'])
    for bad in ('42x','42\nThe answer is','1#','1_','1$','４２'):
        check('irreversible_value_'+bad,value_impossibility_witness(bad) is not None and all(not answer_value(bad+tail,role='EXECUTOR_VALUE')['accepted'] for tail in ('','42','\n','/2')))
    for key,(slot,_) in CATALOGUE.items():
        check('all_id_prefixes_extendable_'+key,all(opcode_prefix_extendable(key[:i],slot) for i in range(len(key)+1)))
        check('colon_irreversible_'+key,not opcode_prefix_extendable(key+':',slot))
        check('edge_whitespace_extendable_'+key,opcode_prefix_extendable(' \t'+key+'\n',slot))
    check('wrong_role_prefix_irreversible',not opcode_prefix_extendable('DRAFT','review_instruction'))
    check('opcode_raw_length_bound',not opcode_prefix_extendable(' '*128,'draft_instruction'))
    check('tokenizer_SHA',sha(manifest['tokenizer_path'])==manifest['tokenizer_sha256'])
    check('tokenizers_version',importlib.metadata.version('tokenizers')==manifest['tokenizers_version'])
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(manifest['tokenizer_path'])
    old=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1/real_execution'
    requests=read(old/'prepared_requests.json');prompts=read(old/'full_prompts.json');flow=read(old/'flow/summary.json')
    analyses=[];prompt_lints=[];prefix_traces=[]
    for q,r in zip(requests,flow['responses']):
        raw=r['result']['text'];kept=r['result']['kept_ids'];arm=q['metadata']['arm']
        check('saved_decode_'+str(q['receipt']),tok.decode(kept,skip_special_tokens=False)==raw)
        check('full_prompt_decode_'+str(q['receipt']),tok.decode(q['input_ids'],skip_special_tokens=False)==prompts[q['receipt']]['full_prompt_text'])
        if arm not in ('VALUE','OP_ID'):continue
        states=[];slot=q['metadata'].get('slot')
        for k in range(1,len(kept)+1):
            prefix=tok.decode(kept[:k],skip_special_tokens=False)
            check(f'stable_prefix_{q["receipt"]}_{k}',raw.startswith(prefix))
            packet=answer_value(prefix,role='EXECUTOR_VALUE') if arm=='VALUE' else operation_id(prefix,slot=slot)
            witness=value_impossibility_witness(prefix) if arm=='VALUE' else (None if opcode_prefix_extendable(prefix,slot) else {'reason':'NO_ROLE_COMPATIBLE_ID_COMPLETION'})
            states.append({'kept_token_index_1based':k,'decoded_prefix':prefix,'strictly_accepted_prefix':packet['accepted'],
              'diagnostic_prefix_value_or_ID':packet.get('value') if arm=='VALUE' else packet.get('operation'),
              'no_suffix_can_repair_witness':witness})
        impossible=next((s for s in states if s['no_suffix_can_repair_witness'] is not None),None)
        accepted=[s for s in states if s['strictly_accepted_prefix']]
        prior=[s for s in accepted if impossible is not None and s['kept_token_index_1based']<impossible['kept_token_index_1based']]
        prefix_traces.append({'receipt':q['receipt'],'states':states})
        item={'receipt':q['receipt'],'arm':arm,'metadata':q['metadata'],'raw':raw,'generated_tokens_including_EOS':len(r['result']['generated_ids']),
          'finish_reason':r['result']['finish_reason'],'actual_strict_acceptance':r['answer_interface']['accepted'] if arm=='VALUE' else r['operation_interface']['accepted'],
          'first_irreversible_prefix':impossible,'last_accepted_prefix_before_irreversible':prior[-1] if prior else None,
          'overrun_after_accepted_prefix':bool(prior),'same_saved_prefix_extension_cannot_repair':impossible is not None,
          'prefix_is_not_rescored_or_runtime_accepted':True,'alternative_EOS_logprob_at_valid_prefix':'NOT_SAVED'}
        if arm=='OP_ID':
            prompt=prompts[q['receipt']]['full_prompt_text']
            rows=[k+': '+text for k,(owner,text) in CATALOGUE.items() if owner==slot]
            item['raw_matches_complete_menu_entry']=raw in rows;item['matching_entry_present_in_prompt']=raw in rows and raw in prompt
            prompt_lints.append({'receipt':q['receipt'],'ID_only_header_present':'Choose exactly one allowed operation ID' in prompt,
              'legacy_replacement_instruction_footer_count':prompt.count('Return only the replacement instruction.'),
              'tail':prompt[-300:],'output_target_mismatch_observed_not_proven_cause':True})
        analyses.append(item)
    dump(B/'PREFIX_TRACES.json',prefix_traces);dump(B/'HISTORICAL_DIAGNOSIS.json',{'items':analyses,'prompt_lints':prompt_lints,
      'actual_old_scores_unchanged':True,'no_counterfactual_model_outputs_inferred':True})
    decoder=ROOT/'overnight_exploration_20261113/generation_backend_cpu_v1/decoder.py';tree=ast.parse(decoder.read_text())
    provider=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TorchProvider')
    step=next(n for n in provider.body if isinstance(n,ast.FunctionDef) and n.name=='step')
    calls=[n for n in ast.walk(step) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='model']
    check('one_direct_model_call_in_provider',len(calls)==1)
    keywords=[k.arg for k in calls[0].keywords]
    check('cap_not_passed_to_model',not any(k in keywords for k in ('max_new_tokens','max_length','min_length','stopping_criteria')))
    check('loop_budget_in_source',"range(request['max_new_tokens'])" in decoder.read_text())
    from build_factorial import prepare
    planned,proofs=prepare(tok)
    check('16_factorial_requests',len(planned)==16)
    counts=collections.Counter(q['metadata']['condition'] for q in planned)
    check('four_per_cell',set(counts.values())=={4} and len(counts)==4)
    for stream in range(4):
        block=[q for q in planned if q['metadata']['stream_block']==stream]
        check('paired_stream_'+str(stream),len({q['stream_id'] for q in block})==1 and len({q['metadata']['condition'] for q in block})==4)
    for pos in range(4):check('counterbalanced_position_'+str(pos),len({planned[4*s+pos]['metadata']['condition'] for s in range(4)})==4)
    check('same64cap_all_cells',all(q['max_new_tokens']==64 and q['role']=='proposer' for q in planned))
    check('token_caps',sum(len(q['input_ids']) for q in planned)<=32768 and max(len(q['input_ids']) for q in planned)<=2048)
    for q in planned:
        txt=tok.decode(q['input_ids'],skip_special_tokens=False);f=q['metadata']['footer_factor'];d=q['metadata']['display_factor']
        check('new_prompt_footer_'+str(q['receipt']),txt.count('Return only the replacement instruction.')==(0 if f else 1) and txt.count('Return only the operation ID.')==(1 if f else 0))
        check('new_prompt_display_'+str(q['receipt']),('OPERATION MEANINGS IN THE SAME ORDER:' in txt)==bool(d))
    dump(B/'PENDING_REQUESTS.json',planned);dump(B/'PENDING_PROMPT_DIFFS.json',proofs)
    previous=read(old.parent/'EXECUTION_ARCHIVE.json')
    check('old_archive_unchanged',sha(old.parent/previous['archive'])==previous['sha256'])
    for p,h in previous['members'].items():check('old_raw_'+p,sha(old.parent/p)==h)
    for p,h in manifest['source_sha256'].items():check('source_after_'+p,sha(ROOT/p)==h)
    check('no_model_imports',not any(n in sys.modules for n in ('torch','transformers','peft','bitsandbytes','accelerate','safetensors')))
    value=[x for x in analyses if x['arm']=='VALUE'];op=[x for x in analyses if x['arm']=='OP_ID']
    result={'status':'PASS_CPU_PREFIX_AND_INPUT_CHECKS_NOT_CAUSAL_MODEL_TEST','controls':len(CONTROLS),'control_names':CONTROLS,
      'elapsed_seconds':time.monotonic()-START,'model_loads':0,'tokenizer_loads':1,'GPU_calls':0,'model_requests':0,'updates':0,
      'backwards':0,'paid_API_calls':0,'real_host_queries':0,'old_metric_scores_changed':False,
      'VALUE':{'count':len(value),'length_ended':sum(x['finish_reason']=='length' for x in value),
        'irreversibly_invalid_before_64':sum(x['first_irreversible_prefix'] is not None and x['first_irreversible_prefix']['kept_token_index_1based']<64 for x in value),
        'valid_prefix_then_overrun':sum(x['overrun_after_accepted_prefix'] for x in value)},
      'OP_ID':{'count':len(op),'length_ended':sum(x['finish_reason']=='length' for x in op),
        'menu_full_row_emissions':sum(x['raw_matches_complete_menu_entry'] for x in op),'valid_prefix_then_overrun':sum(x['overrun_after_accepted_prefix'] for x in op),
        'ID_header_with_legacy_footer':sum(x['ID_only_header_present'] and x['legacy_replacement_instruction_footer_count']==1 for x in prompt_lints)},
      'decoder_model_keywords':keywords,'EOS_probability_at_earlier_valid_prefix_available':False,
      'pending_prompt_max_tokens':max(len(q['input_ids']) for q in planned),'pending_input_tokens':sum(len(q['input_ids']) for q in planned),
      'pending_requests_sha256':digest(planned),'new_model_experiment_approved':False}
    dump(B/'CPU_RESULTS.json',result);print(json.dumps({k:v for k,v in result.items() if k!='control_names'}),flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        dump(B/'CPU_FAILURE.json',{'status':'STOP_CPU_CHECK','error':repr(exc),'traceback':traceback.format_exc(),'controls_passed':CONTROLS});raise
