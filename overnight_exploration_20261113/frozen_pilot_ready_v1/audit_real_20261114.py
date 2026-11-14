"""Saved REAL trace audit; stdlib only, no model/tokenizer or new inference."""
import collections,hashlib,json,math,sys,zipfile
from pathlib import Path
from common import B,ROOT,check,sha,dump,digest

def rows(path):return [json.loads(x) for x in path.read_text().splitlines()]
def main():
    record=B/'real_authorization_20261114';out=B/'gpu_execution';superout=B/'gpu_supervision'
    scope,auth=check(B/'REAL_SCOPE.json',record/'AUTHORIZATION.json','REAL')
    exit_=json.loads((record/'EXIT.json').read_text());assert exit_['returncode']==1
    launcher=json.loads((record/'launcher.log').read_text())
    assert launcher['status']=='STOP_NO_RETRY' and 'TimeoutExpired' in launcher['error'] and '0.01' in launcher['error']
    supervisor=json.loads((superout/'supervisor.json').read_text())
    assert not (superout/'controller_summary.json').exists()  # Final telemetry exception preceded this write.
    worker=json.loads((out/'worker_summary.json').read_text())
    flow=json.loads((out/'flow/summary.json').read_text())
    assert supervisor['status']=='WORKER_EXITED_OK' and supervisor['cleanup']['confirmed_no_live_owned']
    assert worker['status']=='COMPLETE_FROZEN_CAPABILITY_AND_NUMERIC_DIAGNOSTIC_NOT_RL'
    assert sha(ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/summary.json')=='b2a0aee1510e1426c086756adb42d389d89060c8953ca91b388f16fd858167e9'
    assert worker['source_scope_sha256']==digest(scope)
    assert worker['actual_model_loads']==worker['tokenizer_loads']==worker['component_callback_attempts']==1
    assert worker['optimizer_updates']==worker['backwards']==worker['paid_API_calls']==0
    assert exit_['global_elapsed_seconds']<=1810
    sys.path.insert(0,str(B.parent/'gsm8k_pilot_cpu_v1'))
    from protocol import Registry,read_journal
    registry=Registry();journal=read_journal(out/'flow/ledger.jsonl',registry)
    trace=rows(out/'backend_trace.jsonl');requests=rows(out/'flow/requests.jsonl');events=rows(out/'flow/events.jsonl')
    roots=[x for x in trace if x['event']=='root_forward_attempt']
    tokens=[x for x in trace if x['event']=='token'];begins=[x for x in trace if x['event']=='begin']
    ends=[x for x in trace if x['event']=='end'];replays=[x['value'] for x in trace if x['event']=='replay_complete']
    results={x['receipt']:x['result'] for x in events if x['event']=='generation_result'}
    assert len(requests)==len(results)==len(begins)==len(ends)<=60
    assert [x['attempt'] for x in roots]==list(range(1,len(roots)+1))
    assert len(replays)==sum(x['replay'] for x in roots)==4
    assert len(roots)==len(tokens)+4<=28932
    assert len(tokens)<=28928
    assert not any(x['event']=='failure' for x in trace)
    for q in requests:
        receipt=q['receipt'];saved=journal['state']['receipts'][str(receipt)]
        ts=[x for x in tokens if x['receipt']==receipt];bs=[x for x in begins if x['receipt']==receipt];es=[x for x in ends if x['receipt']==receipt]
        assert saved['status']=='complete' and len(bs)==len(es)==1
        assert saved['measured_input']==len(q['input_ids'])==bs[0]['prompt_tokens']
        assert saved['measured_output']==len(ts)==es[0]['generated_tokens']
        assert [x['step'] for x in ts]==list(range(len(ts)))
        assert results[receipt]['generated_ids']==[x['token_id'] for x in ts]
        assert all(math.isfinite(x['logprob']) and x['logprob']<=0 for x in ts)
        assert bs[0]['CPU_rng_before']==es[0]['CPU_rng_after'] and bs[0]['CUDA_rng_before']==es[0]['CUDA_rng_after']
        if q['role']=='proposer':
            r=next(x for x in replays if x['receipt']==receipt)
            assert r['generated_ids']==results[receipt]['generated_ids']
            assert r['sampled_logprobs']==results[receipt]['raw_logprobs']==[x['logprob'] for x in ts]
            assert r['input_tokens']==len(q['input_ids'])+len(ts)-1 and r['new_tokens']==0
            ds=[a-b for a,b in zip(r['replayed_logprobs'],r['sampled_logprobs'])]
            assert r['max_abs_token_logprob_delta']==max(map(abs,ds))
            assert r['sequence_logprob_delta']==sum(ds)
    generation_inputs=sum(len(x['input_ids']) for x in requests)
    replay_inputs=sum(x['input_tokens'] for x in replays)
    assert generation_inputs<=122880 and replay_inputs<=8192 and generation_inputs+replay_inputs<=131072
    assert len(requests)+len(replays)<=64
    assert worker['counts']=={'generation_requests':len(requests),'score_replay_requests':4,'total_high_level_requests':len(requests)+4,
      'generation_input_tokens':generation_inputs,'score_replay_input_tokens':replay_inputs,'output_tokens':len(tokens),
      'root_forward_attempts':len(roots),'decode_forward_attempts':len(tokens)}
    evaluations=[x['value'] for x in events if x['event']=='evaluation'];slots=[x['value'] for x in events if x['event']=='slot_mapping']
    assert len(evaluations)==28 and len(slots)==4 and sum(x['valid'] for x in slots)>=2
    selection_index=next(i for i,x in enumerate(events) if x['event']=='selection_sealed')
    assert all(i>selection_index for i,x in enumerate(events) if x['event']=='evaluation' and x['value']['phase']=='query')
    shared_index=next(i for i,x in enumerate(trace) if x['event']=='shared_context')
    assert shared_index<next(i for i,x in enumerate(trace) if x['event']=='begin' and x['role']=='proposer')
    assert all(tuple(x['task_ids'])==registry.support and x['phase']=='initial' for x in requests if x['role']=='proposer')
    table=[]
    for phase,labels in [('initial',('parent','manual','candidate0','candidate1')),('query',('parent','manual'))]:
        for label in labels:
            es=[x for x in evaluations if x['phase']==phase and x['harness']==label]
            # In this run selected=parent; query records retain its harness name.
            if phase=='query' and label==flow['selected']['name']:es=es[:4]
            assert len(es)==4
            table.append({'phase':phase,'harness':label,'episodes':len(es),
              'format_valid':sum(x['metric']['format_valid'] for x in es),'numeric_correct':sum(x['metric']['numeric_correct'] for x in es),
              'cache_hits':sum(x['cache_hit'] for x in es)})
    assert flow['selected']['name']=='parent'
    assert flow['query']['selected']==flow['query']['parent'] or all(a['metric']==b['metric'] and a['final_ids']==b['final_ids'] for a,b in zip(flow['query']['selected'],flow['query']['parent']))
    query_pairs=[{'task_id':a['task_id'],'parent':a['metric'],'manual':b['metric'],'selected':c['metric'],
      'manual_minus_parent':int(b['metric']['numeric_correct'])-int(a['metric']['numeric_correct'])}
      for a,b,c in zip(flow['query']['parent'],flow['query']['manual'],flow['query']['selected'])]
    telemetry=rows(superout/'telemetry.jsonl')
    endings=collections.Counter(x['finish_reason'] for x in ends)
    placeholder_receipts=[r for r,v in results.items() if '<number>' in v['text']]
    slot_summary=[{'candidate':s['candidate'],'slot':s['slot'],'valid':s['valid'],'text':s['original']['text'],
      'tokens':len(s['original']['generated_ids']),'sequence_logprob':s['original']['sequence_logprob'],
      'raw_sequence_probability':math.exp(s['original']['sequence_logprob'])} for s in slots]
    artifacts=sum(p.stat().st_size for d in (out,superout,record) for p in d.rglob('*') if p.is_file())
    assert artifacts+1024**2<scope['caps']['artifact_bytes']
    report={'status':'PASS_SAVED_REAL_TRACE_AUDIT_NOT_EXECUTION_PASS_OR_TRAINING_ADMISSION',
      'execution_status':'STOP_NO_RETRY_FINAL_TELEMETRY_TIMEOUT','launcher_failure':launcher,
      'controller_summary_missing_due_to_exception':True,'scope_sha256':digest(scope),
      'global_elapsed_seconds':exit_['global_elapsed_seconds'],
      'supervisor_elapsed_seconds':supervisor['elapsed_seconds'],'counts':worker['counts'],'logical_episodes':28,
      'cache_hits':sum(x['cache_hit'] for x in evaluations),'task_table':table,'query_pairs':query_pairs,
      'selected':flow['selected'],'slots':slot_summary,'distinct_slot_texts':len(set(x['text'] for x in slot_summary)),
      'replay_results':replays,'generation_endings':dict(endings),'literal_placeholder_generation_receipts':placeholder_receipts,
      'headroom_min_sampled_gib':min(x['headroom_gib'] for x in telemetry),
      'headroom_samples':len(telemetry),'peak_worker_RSS_KiB':worker['peak_RSS_KiB'],
      'generated_tokens_per_global_wall_second':len(tokens)/exit_['global_elapsed_seconds'],
      'generated_tokens_per_supervisor_wall_second':len(tokens)/supervisor['elapsed_seconds'],
      'throughput_scope':'end-to-end includes import/load, CPU logging fsync and telemetry; not isolated GPU tokens/s',
      'sampled_token_logprob_equal_zero':sum(x['logprob']==0 for x in tokens),
      'token_logprobs_count':len(tokens),'no_new_inference_or_tokenizer_load_or_scoring_calls':True,
      'new_model_loads_in_audit':0,'backwards':0,'updates':0,'paid_API_calls':0,
      'source_sha256':scope['source_sha256'],'artifact_bytes_before_audit_archive':artifacts,
      'cleanup_confirmed':supervisor['cleanup']['confirmed_no_live_owned']}
    dump(record/'AUDIT.json',report)
    files=sorted(p for d in (out,superout,record) for p in d.rglob('*') if p.is_file())
    files += [B/'REAL_SCOPE.json',B/'IMPLEMENTATION_REVIEW.md',B/'execute_authorized_20261114.py',Path(__file__),B/'attempts/frozen-pilot-assembly-v1-real.json']
    members={str(p.relative_to(B)):sha(p) for p in files}
    archive=B/'REAL_COMPLETE_LOGS_20261114.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==set(members)
        assert all(hashlib.sha256(z.read(p)).hexdigest()==h for p,h in members.items())
    dump(record/'ARCHIVE.json',{'archive':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive),'members':members,
      'lossless_members_verified':True,'no_model_weights':True})
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','replay_results')},ensure_ascii=False))

if __name__=='__main__':main()
