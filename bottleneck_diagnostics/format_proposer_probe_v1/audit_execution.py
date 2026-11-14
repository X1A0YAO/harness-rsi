"""Read-only audit/archival of saved data. No tokenizer, metric scorer or GPU."""
import collections,hashlib,json,math,re,unicodedata,zipfile
from pathlib import Path
from probe_common import B,ROOT,OLD,read,rows,dump,sha,digest,authority

def words(s):return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?",s.casefold())
def echo8(text,static):
    a=words(text);b=words(static)
    return any(a[i:i+8]==b[j:j+8] for i in range(max(0,len(a)-7)) for j in range(max(0,len(b)-7)))

def main():
    scope,design=authority(B/'EXECUTION_SCOPE.json',B/'REAL_AUTHORIZATION.json')
    out=Path(scope['out']);sup=Path(scope['supervision_out']);worker=read(out/'worker_summary.json')
    controller=read(sup/'controller_summary.json');supervisor=read(sup/'supervisor.json');exit_=read(B/'REAL_EXIT.json')
    assert exit_['returncode']==0 and exit_['status']=='COMPLETE' and exit_['global_elapsed_seconds']<=900
    assert controller['status']=='COMPLETE' and controller['final_host_query_attempts']==1 and controller['query_timeout_seconds']==10
    assert controller['fresh_final_telemetry'] is True and supervisor['cleanup']['confirmed_no_live_owned'] is True
    assert worker['model_loads']==worker['tokenizer_loads']==1 and worker['backwards']==worker['updates']==worker['paid_API_calls']==0
    planned=read(out/'prepared_requests.json');sealed=read(out/'flow/all_requests_before_inference.json')
    flow=read(out/'flow/summary.json');responses=flow['responses'];trace=rows(out/'backend_trace.jsonl');ledger=rows(out/'flow/ledger.jsonl')
    assert planned==sealed and len(planned)==len(responses)==16
    assert [q['receipt'] for q in planned]==list(range(16)) and [r['receipt'] for r in responses]==list(range(16))
    assert flow['prepared_B_sha256_before_and_after']==digest(planned[8:])
    assert worker['high_level_requests']==16 and worker['CPU_metric_evaluations']==sum('metric' in r for r in responses)==8
    assert all(read(out/f"flow/response_{r['receipt']:02d}.json")==r for r in responses)
    previous='0'*64
    for i,row in enumerate(ledger):
        unsigned={k:v for k,v in row.items() if k!='hash'}
        assert row['previous']==previous and row['sequence']==i and digest(unsigned)==row['hash']
        previous=row['hash']
        assert row['operation']==('reserve_before_backend' if i%2==0 else 'complete')
        assert row['value']['receipt']==i//2
        if i%2==0:assert row['value']['request_sha256']==digest(planned[i//2])
        else:assert row['value']['result_sha256']==digest(responses[i//2]['result'])
    assert len(ledger)==32 and previous==flow['ledger']['last_hash']
    roots=[x for x in trace if x['event']=='root_forward_attempt'];tokens=[x for x in trace if x['event']=='token']
    begins=[x for x in trace if x['event']=='begin'];ends=[x for x in trace if x['event']=='end']
    assert len(begins)==len(ends)==16 and len(roots)==len(tokens)==worker['root_forward_attempts']<=4608
    assert [x['attempt'] for x in roots]==list(range(1,len(roots)+1))
    assert sum(x['input_tokens'] for x in roots)==worker['root_fed_tokens']<=37360
    assert sum(len(q['input_ids']) for q in planned)==worker['input_tokens']<=32768
    assert sum(len(r['result']['generated_ids']) for r in responses)==worker['output_tokens']==len(tokens)<=4608
    assert worker['root_fed_tokens']==worker['input_tokens']+worker['output_tokens']-16
    for q,r in zip(planned,responses):
        ts=[x for x in tokens if x['receipt']==q['receipt']];bs=next(x for x in begins if x['receipt']==q['receipt']);es=next(x for x in ends if x['receipt']==q['receipt'])
        assert len(ts)==len(r['result']['generated_ids'])==es['generated_tokens']
        assert r['result']['generated_ids']==[x['token_id'] for x in ts]
        assert bs['prompt_sha256']==digest(q['input_ids']) and bs['prompt_tokens']==len(q['input_ids'])
        assert bs['CPU_rng_before']==es['CPU_rng_after'] and bs['CUDA_rng_before']==es['CUDA_rng_after']
        assert all(math.isfinite(x['logprob']) and x['logprob']<=0 for x in ts)
        if q['role']=='proposer':assert r['result']['raw_logprobs']==[x['logprob'] for x in ts]
    for i in range(8,16,2):
        a=next(x for x in begins if x['receipt']==i);b=next(x for x in begins if x['receipt']==i+1)
        assert a['local_rng_before']==b['local_rng_before'] and planned[i]['stream_id']==planned[i+1]['stream_id']
    old_results={x['receipt']:x['result'] for x in rows(OLD/'gpu_execution/flow/events.jsonl') if x['event']=='generation_result'}
    format_pairs=[]
    for i,frozen in enumerate(design['format_axis']['fixed_historical_drafts']):
        a,b=responses[2*i:2*i+2]
        format_pairs.append({'task_id':frozen['task_id'],'F0':a['metric'],'F1':b['metric'],
          'F0_matches_historical_generated_ids':a['result']['generated_ids']==old_results[frozen['review_receipt']]['generated_ids'],
          'F0_text':a['result']['text'],'F1_text':b['result']['text'],
          'F0_tokens':len(a['result']['generated_ids']),'F1_tokens':len(b['result']['generated_ids']),
          'F1_finish':b['result']['finish_reason'],
          'format_valid_delta':int(b['metric']['format_valid'])-int(a['metric']['format_valid']),
          'numeric_correct_delta':int(b['metric']['numeric_correct'])-int(a['metric']['numeric_correct'])})
    contracts=read(out/'prompt_contracts.json');actor_rows=[];summary={}
    for arm in ('P0','P1'):
        arm_rows=[]
        for r in responses[8:]:
            m=r['metadata']
            if m['arm']!=arm:continue
            contract=next(c for c in contracts if c['axis']=='B' and c['candidate']==m['candidate'] and c['slot']==m['slot'])
            static=contract['old_first_static_piece'] if arm=='P0' else contract['new_first_static_piece']
            value={'receipt':r['receipt'],'arm':arm,'candidate':m['candidate'],'slot':m['slot'],'text':r['result']['text'],
              'formal_valid':r['formal_slot_valid'],'canonical_ids':r['canonical_ids'],
              'finish':r['result']['finish_reason'],'generated_tokens':len(r['result']['generated_ids']),
              'sequence_logprob':r['result']['sequence_logprob'],'sequence_probability':math.exp(r['result']['sequence_logprob']),
              'verbatim_removed_sentence':r['result']['text']==design['proposer_axis']['P1_delete_exact_header_sentence'],
              'static_header_copy_at_least_8_words':echo8(r['result']['text'],static),
              'contains_7680':bool(re.search(r'\b7680\b',r['result']['text']))}
            actor_rows.append(value);arm_rows.append(value)
        harnesses=[tuple(tuple(next(r['canonical_ids'] for r in arm_rows if r['candidate']==i and r['slot']==slot))
          for slot in ('draft_instruction','review_instruction')) for i in (0,1)]
        summary[arm]={'formal_valid':sum(r['formal_valid'] for r in arm_rows),'requests':4,
          'distinct_exact_texts':len({r['text'] for r in arm_rows}),
          'distinct_normalised_texts':len({' '.join(unicodedata.normalize('NFKC',r['text']).split()) for r in arm_rows}),
          'distinct_canonical_id_sequences':len({tuple(r['canonical_ids']) for r in arm_rows}),
          'distinct_candidate_harnesses':len(set(harnesses)),
          'verbatim_removed_sentence':sum(r['verbatim_removed_sentence'] for r in arm_rows),
          'static_header_copy_at_least_8_words':sum(r['static_header_copy_at_least_8_words'] for r in arm_rows),
          'contains_7680':sum(r['contains_7680'] for r in arm_rows)}
    telemetry=rows(sup/'telemetry.jsonl');generation_seconds=sum(r['finished_unix']-r['started_unix'] for r in responses)
    blind=sorted([{'id':hashlib.sha256(('blind-v1|'+str(r['receipt'])).encode()).hexdigest()[:12],
      'text':r['text'],'actionable_math_instruction':None,'meta_or_example_answer':None,'annotator':None} for r in actor_rows],key=lambda x:x['id'])
    dump(B/'BLINDED_PROPOSALS_PENDING.json',{'status':'AWAITING_HUMAN_ANNOTATION_NOT_COMPLETED_BY_ASSISTANT',
      'rubric':'Does the instruction specify executable math-solving/checking steps, or merely meta requirements / an example answer?','items':blind})
    old_archive=read(OLD/'real_authorization_20261114/ARCHIVE.json')
    assert sha(OLD/old_archive['archive'])==old_archive['sha256']
    for p,h in old_archive['members'].items():assert sha(OLD/p)==h,p
    assert sha(ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/summary.json')=='b2a0aee1510e1426c086756adb42d389d89060c8953ca91b388f16fd858167e9'
    audit={'status':'PASS_READONLY_SAVED_RESULT_AUDIT','execution_status':'COMPLETE','scope_sha256':digest(scope),
      'implementation_sha256':scope['implementation_sha256'],'counts':worker,'global_elapsed_seconds':exit_['global_elapsed_seconds'],
      'generation_request_seconds_sum':generation_seconds,'decode_tokens_per_generation_wall_second':len(tokens)/generation_seconds,
      'tokens_per_global_wall_second':len(tokens)/exit_['global_elapsed_seconds'],
      'throughput_includes_prefill_and_per_token_fsync_not_isolated_GPU':True,
      'final_query_timeout_seconds':10,'final_headroom_gib':controller['final_headroom_gib'],
      'minimum_sampled_headroom_gib':min(x['headroom_gib'] for x in telemetry),'headroom_samples':len(telemetry),
      'GPU_peak_scope':'Torch allocator statistics reset AFTER loading; exclude loading transient peak and other apps',
      'format_pairs':format_pairs,'actor_summary':summary,'actor_rows':actor_rows,
      'generation_endings':dict(collections.Counter(r['result']['finish_reason'] for r in responses)),
      'static_copy_metric_scope':'Only saved first static prompt pieces scanned. Full dynamic payload >=8-word scan not performed.',
      'independent_human_blind_annotation_completed':False,'additional_metric_scorer_calls':0,
      'additional_model_tokenizer_GPU_backward_update_paid_calls':0,
      'old_real_raw_files_preserved':len(old_archive['members']),'old_long_run_preserved':True,
      'old_tensor_content_rehashed':False,'cleanup_confirmed':True}
    dump(B/'EXECUTION_AUDIT.json',audit)
    print(json.dumps({k:v for k,v in audit.items() if k not in ('format_pairs','actor_rows')},ensure_ascii=False))
    files=sorted(p for d in (B/'cpu_integration_execution',out,sup) for p in d.rglob('*') if p.is_file())
    names=['IMPLEMENTATION.json','CPU_INTEGRATION_RESULTS.json','cpu_integration.log','EXECUTION_SCOPE.json','REAL_AUTHORIZATION.json',
      'freeze_execution.log','RUN_START.json','manual_host_preflight.json','manual_GPU_preflight.json','process_preflight.json',
      'REAL_ATTEMPT.json','REAL_EXIT.json','real_launcher.log','EXECUTION_AUDIT.json','BLINDED_PROPOSALS_PENDING.json']
    files += [B/n for n in names]
    archive=B/'COMPLETE_EXECUTION_LOGS_20261114.zip';members={str(p.relative_to(B)):sha(p) for p in files}
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==set(members)
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in members.items())
    total=sum(p.stat().st_size for p in B.rglob('*') if p.is_file())
    assert total+1024**2<=67108864
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive),'members':members,
      'lossless_members_verified':True,'entire_directory_bytes_before_receipt':total,'remaining_reserved_for_report_bytes':1024**2})
if __name__=='__main__':main()
