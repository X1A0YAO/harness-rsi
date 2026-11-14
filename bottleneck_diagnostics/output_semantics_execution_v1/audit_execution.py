"""Saved-data accounting, predefined gates and lossless archival; no model calls."""
import collections,hashlib,json,math,zipfile
from pathlib import Path
from interface_common import B,ROOT,DESIGN,OLD,read,rows,sha,digest,dump,authority,setup
def main():
    scope,design=authority(B/'EXECUTION_SCOPE.json',B/'REAL_AUTHORIZATION.json');setup()
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import answer_value,operation_id,triage_instruction,CATALOGUE
    out=Path(scope['out']);sup=Path(scope['supervision_out']);worker=read(out/'worker_summary.json')
    end=read(B/'REAL_EXIT.json');controller=read(sup/'controller_summary.json');supervisor=read(sup/'supervisor.json')
    assert end['status']=='COMPLETE' and end['returncode']==0 and end['global_elapsed_seconds']<=900
    assert controller['status']=='COMPLETE' and controller['fresh_final_telemetry'] and controller['final_host_query_attempts']==1 and controller['query_timeout_seconds']==10
    assert supervisor['cleanup']['confirmed_no_live_owned'] is True
    assert worker['model_loads']==worker['tokenizer_loads']==1 and worker['backwards']==worker['updates']==worker['paid_API_calls']==worker['candidate_executions']==0
    prepared=read(out/'prepared_requests.json');full=read(out/'full_prompts.json');flow=read(out/'flow/summary.json');responses=flow['responses']
    assert prepared==read(DESIGN/'PENDING_REQUESTS.json')==read(out/'flow/all_requests_before_inference.json')
    assert full==read(out/'flow/full_prompts_before_inference.json') and len(responses)==len(prepared)==16
    assert read(out/'prompt_contracts.json')==read(DESIGN/'PENDING_PROMPT_DIFFS.json')
    assert flow['prepared_B_sha256_before_and_after']==digest(prepared[8:])
    assert flow['catalogue_sha256']==digest(CATALOGUE) and flow['candidate_executions']==0 and flow['CPU_task_scores']==8
    ledger=rows(out/'flow/ledger.jsonl');previous='0'*64
    for i,row in enumerate(ledger):
        unsigned={k:v for k,v in row.items() if k!='hash'}
        assert row['sequence']==i and row['previous']==previous and digest(unsigned)==row['hash'];previous=row['hash']
        assert row['operation']==('reserve_before_backend' if i%2==0 else 'complete') and row['value']['receipt']==i//2
        if i%2==0:assert row['value']['request_sha256']==digest(prepared[i//2]) and row['value']['max_output_tokens']==64
        else:assert row['value']['result_sha256']==digest(responses[i//2]['result'])
    assert len(ledger)==32 and previous==flow['ledger']['last_hash'] and flow['ledger']['reserved_output_tokens']==1024
    trace=rows(out/'backend_trace.jsonl');roots=[x for x in trace if x['event']=='root_forward_attempt'];tokens=[x for x in trace if x['event']=='token']
    begins={x['receipt']:x for x in trace if x['event']=='begin'};ends={x['receipt']:x for x in trace if x['event']=='end'}
    assert len(begins)==len(ends)==16 and len(roots)==len(tokens)==worker['root_forward_attempts']==worker['output_tokens']<=1024
    assert [x['attempt'] for x in roots]==list(range(1,len(roots)+1))
    assert sum(x['input_tokens'] for x in roots)==worker['root_fed_tokens']<=33776
    assert sum(len(q['input_ids']) for q in prepared)==worker['input_tokens']<=32768
    assert worker['root_fed_tokens']==worker['input_tokens']+worker['output_tokens']-16
    assert worker['high_level_requests']==16 and worker['CPU_task_scores']==8
    for q,r in zip(prepared,responses):
        rid=q['receipt'];assert r==read(out/f'flow/response_{rid:02d}.json') and r['receipt']==rid
        ts=[t for t in tokens if t['receipt']==rid];begin=begins[rid];finish=ends[rid]
        assert r['result']['generated_ids']==[t['token_id'] for t in ts] and len(ts)==finish['generated_tokens']<=64
        assert begin['prompt_sha256']==digest(q['input_ids'])==full[rid]['prompt_ids_sha256']
        assert begin['CPU_rng_before']==finish['CPU_rng_after'] and begin['CUDA_rng_before']==finish['CUDA_rng_after']
        assert all(math.isfinite(t['logprob']) and t['logprob']<=0 for t in ts)
        if q['role']=='proposer':assert r['result']['raw_logprobs']==[t['logprob'] for t in ts]
        arm=q['metadata']['arm']
        if arm=='VALUE':assert answer_value(r['result']['text'],role='EXECUTOR_VALUE')==r['answer_interface'] and r['scoring_text']==r['answer_interface']['rendered']
        elif arm=='OP_ID':assert operation_id(r['result']['text'],slot=q['metadata']['slot'])==r['operation_interface'] and r['candidate_executed'] is False
        elif arm=='FREE_TEXT':assert triage_instruction(r['result']['text'],public_prompt=full[rid]['full_prompt_text'])==r['triage'] and r['candidate_executed'] is False
        else:assert r['scoring_text']==r['result']['text']
    for i in range(8,16,2):assert prepared[i]['stream_id']==prepared[i+1]['stream_id'] and begins[i]['local_rng_before']==begins[i+1]['local_rng_before']
    old_responses=read(OLD/'real_execution_20261114/flow/summary.json')['responses']
    pairs=[]
    for i in range(4):
        a,b=responses[2*i:2*i+2];packet=b['answer_interface']
        pairs.append({'task_id':a['metadata']['task_id'],'F0_metric':a['metric'],'VALUE_metric':b['metric'],
          'VALUE_accepted':packet['accepted'],'VALUE_parse_reason':packet['reason'],'VALUE_rendered':packet['rendered'],
          'F0_text':a['result']['text'],'VALUE_text':b['result']['text'],
          'F0_tokens':len(a['result']['generated_ids']),'VALUE_tokens':len(b['result']['generated_ids']),
          'VALUE_finish':b['result']['finish_reason'],
          'F0_matches_historical_generated_ids':a['result']['generated_ids']==old_responses[2*i]['result']['generated_ids']})
    opcode=[]
    for r in responses[8:]:
        if r['metadata']['arm']!='OP_ID':continue
        packet=r['operation_interface'];prefix=r['result']['text'].partition(':')[0]
        near_miss=not packet['accepted'] and ':' in r['result']['text'] and prefix in CATALOGUE
        opcode.append({'receipt':r['receipt'],'candidate':r['metadata']['candidate'],'slot':r['metadata']['slot'],
          'raw':r['result']['text'],'interface':packet,'leading_catalogue_ID_with_description_not_accepted':near_miss,
          'entire_raw_is_in_public_prompt':r['result']['text'] in full[r['receipt']]['full_prompt_text'],
          'sequence_logprob':r['result']['sequence_logprob'],'sequence_probability':math.exp(r['result']['sequence_logprob'])})
    free=[{'receipt':r['receipt'],'candidate':r['metadata']['candidate'],'slot':r['metadata']['slot'],
      'raw':r['result']['text'],'triage':r['triage'],'formal_valid':r['formal_slot_valid'],
      'matches_previous_P1_generated_ids':r['result']['generated_ids']==old_responses[r['receipt']+1]['result']['generated_ids']}
      for r in responses[8:] if r['metadata']['arm']=='FREE_TEXT']
    accepted=sum(p['VALUE_accepted'] for p in pairs);f0_correct=sum(p['F0_metric']['numeric_correct'] for p in pairs)
    value_correct=sum(p['VALUE_metric']['numeric_correct'] for p in pairs)
    keep=next(p['VALUE_metric']['numeric_correct'] for p in pairs if p['task_id']==design['criteria']['A_keep_correct_task'])
    nonbase={slot:sum(x['slot']==slot and x['interface']['accepted'] and not x['interface']['operation'].endswith('_BASE') for x in opcode)
      for slot in ('draft_instruction','review_instruction')}
    a_pass=accepted>=3 and value_correct>=f0_correct and bool(keep)
    b_pass=sum(x['interface']['accepted'] for x in opcode)==4 and all(nonbase.values())
    telemetry=rows(sup/'telemetry.jsonl');generation_seconds=sum(r['finished_unix']-r['started_unix'] for r in responses)
    result={'status':'PASS_READONLY_ACCOUNTING_AUDIT','execution_status':'COMPLETE','research_recommendation':'GO_NEXT_UTILITY_DESIGN_ONLY' if a_pass and b_pass else 'MODIFY_NO_MAIN_EXPERIMENT',
      'scope_sha256':digest(scope),'implementation_sha256':scope['implementation_sha256'],'counts':worker,
      'global_elapsed_seconds':end['global_elapsed_seconds'],'generation_seconds_sum':generation_seconds,
      'tokens_per_generation_wall_second':len(tokens)/generation_seconds,'tokens_per_global_wall_second':len(tokens)/end['global_elapsed_seconds'],
      'throughput_includes_prefill_logging_not_isolated_GPU':True,
      'minimum_sampled_headroom_gib':min(t['headroom_gib'] for t in telemetry),'headroom_samples':len(telemetry),
      'final_headroom_gib':controller['final_headroom_gib'],'final_query_timeout_seconds':10,
      'GPU_peak_scope':'Reset after load; exclude loading transient and other apps','generation_endings':dict(collections.Counter(r['result']['finish_reason'] for r in responses)),
      'A':{'raw_value_accepted':accepted,'questions':4,'F0_correct':f0_correct,'VALUE_correct':value_correct,
        'keep_task_correct':bool(keep),'conditional_serialized_format_valid_rate':None if accepted==0 else sum(p['VALUE_accepted'] and p['VALUE_metric']['format_valid'] for p in pairs)/accepted,
        'criterion_pass':a_pass,'pairs':pairs},
      'B':{'valid_operation_IDs':sum(x['interface']['accepted'] for x in opcode),'draws':4,'non_BASE_by_slot':nonbase,
        'criterion_pass':b_pass,'opcode':opcode,'free_text':free},
      'additional_model_tokenizer_GPU_backward_updates_paid_API_calls':0,'additional_task_scoring_calls':0,'cleanup_confirmed':True}
    for parent in (OLD,):
        preserved=read(parent/'EXECUTION_ARCHIVE.json');assert sha(parent/preserved['archive'])==preserved['sha256']
        for p,h in preserved['members'].items():assert sha(parent/p)==h,p
    assert sha(ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/summary.json')=='b2a0aee1510e1426c086756adb42d389d89060c8953ca91b388f16fd858167e9'
    result['old_raw_files_preserved']=len(preserved['members']);result['old_long_run_unchanged']=True;result['old_adapter_tensor_content_rehashed']=False
    dump(B/'EXECUTION_AUDIT.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('A','B','counts')},ensure_ascii=False),flush=True)
    files=sorted(p for d in (B/'cpu_execution',out,sup) for p in d.rglob('*') if p.is_file())
    names=['IMPLEMENTATION.json','CPU_RESULTS.json','cpu.log','AUTHORIZATION_PENDING.json','EXECUTION_SCOPE.json','REAL_AUTHORIZATION.json',
      'freeze_execution.log','RUN_START.json','manual_host_preflight.json','manual_GPU_preflight.json','process_preflight.json',
      'REAL_ATTEMPT.json','REAL_EXIT.json','real_launcher.log','EXECUTION_AUDIT.json']
    files += [B/n for n in names]
    archive=B/'COMPLETE_EXECUTION_LOGS.zip';members={str(p.relative_to(B)):sha(p) for p in files}
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==set(members)
        assert all(hashlib.sha256(z.read(p)).hexdigest()==h for p,h in members.items())
    total=sum(p.stat().st_size for p in B.rglob('*') if p.is_file());assert total+1024**2<67108864
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive),'members':members,
      'lossless_members_verified':True,'directory_bytes_before_receipt':total,'report_receipt_reserve':1024**2})
if __name__=='__main__':main()
