"""Read-only recount of frozen task probes. No model, tokenizer, scoring or network."""
import builtins,collections,hashlib,json,os,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];START=time.monotonic()
base_import=builtins.__import__
def guarded(name,*args,**kw):
    if name.split('.')[0] in ('torch','transformers','tokenizers','peft','bitsandbytes','safetensors','accelerate'):raise RuntimeError('Saved-file audit forbids model/tokenizer imports')
    return base_import(name,*args,**kw)
builtins.__import__=guarded
def event(name,args):
    if name=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).endswith(('.safetensors','.bin','.pt','.pth')):raise RuntimeError('No weights')
    if name in ('subprocess.Popen','socket.connect','socket.getaddrinfo'):raise RuntimeError('No process/network')
sys.addaudithook(event)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def dump(p,v):
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
def summarize(rs):
    data={}
    for arm in sorted({r['metadata']['arm'] for r in rs}):
        group=[r for r in rs if r['metadata']['arm']==arm]
        metric=[r['metric'] for r in group if 'metric' in r]
        data[arm]={'requests':len(group),'output_tokens_including_EOS':sum(len(r['result']['generated_ids']) for r in group),
          'length_terminations':sum(r['result']['finish_reason']=='length' for r in group),
          'EOS_terminations':sum(r['result']['finish_reason']=='eos' for r in group),
          'unique_raw_texts':len({r['result']['text'] for r in group}),
          'metric_records':len(metric),'stored_format_valid':sum(m['format_valid'] for m in metric) if metric else None,
          'stored_numeric_correct':sum(m['numeric_correct'] for m in metric) if metric else None,
          'operation_ID_accepted':sum(r.get('operation_interface',{}).get('accepted',False) for r in group) if arm=='OP_ID' else None,
          'numeric_payload_accepted':sum(r.get('answer_interface',{}).get('accepted',False) for r in group) if arm=='VALUE' else None,
          'candidates_executed':sum(r.get('candidate_executed',False) for r in group)}
    return data
def main():
    early=ROOT/'overnight_exploration_20261113/frozen_pilot_ready_v1'
    fmt=ROOT/'bottleneck_diagnostics/format_proposer_probe_v1'
    sem=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1'
    cpu=ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v5'
    sources=[early/'gpu_execution/worker_summary.json',early/'gpu_execution/flow/summary.json',early/'gpu_execution/flow/requests.jsonl',
      early/'gpu_supervision/supervisor.json',early/'real_authorization_20261114/EXIT.json',early/'gpu_execution/component_metadata.json',
      fmt/'real_execution_20261114/worker_summary.json',fmt/'real_execution_20261114/flow/summary.json',
      fmt/'real_supervision_20261114/controller_summary.json',fmt/'REAL_EXIT.json',fmt/'real_execution_20261114/model_metadata.json',
      sem/'real_execution/worker_summary.json',sem/'real_execution/flow/summary.json',sem/'real_supervision/controller_summary.json',
      sem/'REAL_EXIT.json',sem/'real_execution/model_metadata.json',cpu/'CPU_RESULTS.json',cpu/'SYNTAX_RESULTS.json',cpu/'PRESERVATION_AUDIT.json',
      ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json']
    for directory in (fmt/'real_execution_20261114/flow',sem/'real_execution/flow'):
        sources.extend(directory/f'response_{i:02d}.json' for i in range(16))
    pins={str(p.relative_to(ROOT)):sha(p) for p in sources}
    dump(B/'SOURCE_MANIFEST_v2.json',{'source_sha256':pins,'audit_code_sha256':sha(Path(__file__)),
      'budget':{'wall_seconds':60,'model_loads':0,'GPU_calls':0,'tokenizer_loads':0,'new_task_scores':0,'updates':0,'paid_API_calls':0},
      'purpose':'Recount stored task/format/interface evidence; no new experimental treatment'})
    w0=read(sources[0]);f0=read(sources[1]);initial={}
    for phase in ('support','query'):
        initial[phase]={}
        for harness,group in f0[phase].items():
            initial[phase][harness]={'episodes':len(group),'format_valid':sum(r['metric']['format_valid'] for r in group),
              'numeric_correct':sum(r['metric']['numeric_correct'] for r in group),'cache_hits':sum(r['cache_hit'] for r in group),
              'task_ids':[r['task_id'] for r in group]}
    proposals=f0['sampling'];texts=[r['original']['text'] for r in proposals]
    requests=rows(early/'gpu_execution/flow/requests.jsonl')
    assert len(requests)==w0['counts']['generation_requests']==44
    assert len(proposals)==4 and len(set(texts))==1 and f0['selected']['name']=='parent'
    assert read(early/'gpu_supervision/supervisor.json')['worker_returncode']==0
    assert read(early/'real_authorization_20261114/EXIT.json')['returncode']==1
    totals={'generations':44,'score_replays':w0['counts']['score_replay_requests'],'model_loads':w0['actual_model_loads'],
      'high_level_requests':w0['counts']['total_high_level_requests'],'backwards':w0['backwards'],'updates':w0['optimizer_updates']}
    diagnostics={}
    for name,root,folder,superfolder in [('format',fmt,'real_execution_20261114','real_supervision_20261114'),('semantics',sem,'real_execution','real_supervision')]:
        records=[read(root/folder/'flow'/f'response_{i:02d}.json') for i in range(16)]
        worker=read(root/folder/'worker_summary.json');flow=read(root/folder/'flow/summary.json');controller=read(root/superfolder/'controller_summary.json')
        assert records==flow['responses'] and [r['receipt'] for r in records]==list(range(16))
        assert sum(len(r['result']['generated_ids']) for r in records)==worker['output_tokens']==worker['root_forward_attempts']
        assert worker['input_tokens']+worker['output_tokens']-16==worker['root_fed_tokens']
        assert worker['high_level_requests']==16 and worker['backwards']==worker['updates']==worker['paid_API_calls']==0
        assert controller['status']=='COMPLETE' and controller['fresh_final_telemetry'] is True
        assert read(root/folder/'model_metadata.json')['revision']=='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
        diagnostics[name]={'arms':summarize(records),'worker_status':worker['status'],'controller_status':controller['status'],
          'global_elapsed_seconds':read(root/'REAL_EXIT.json')['global_elapsed_seconds'],'high_level_requests':16,'model_loads':worker['model_loads'],
          'factual_candidate_task_evaluations':0,'backwards':0,'updates':0}
        totals['generations']+=16;totals['high_level_requests']+=16;totals['model_loads']+=worker['model_loads']
    assert totals=={'generations':76,'score_replays':4,'model_loads':3,'high_level_requests':80,'backwards':0,'updates':0}
    metrics=diagnostics['semantics']['arms'];assert metrics['OP_ID']['operation_ID_accepted']==1 and metrics['VALUE']['numeric_payload_accepted']==0
    assert diagnostics['format']['arms']['F0']['stored_numeric_correct']==1 and diagnostics['format']['arms']['F1']['stored_numeric_correct']==0
    c=read(cpu/'CPU_RESULTS.json');s=read(cpu/'SYNTAX_RESULTS.json')
    assert c['status']=='PASS_CPU_INTEGRATION' and c['controls']==92 and c['model_loads']==c['GPU_calls']==c['updates']==0
    assert s['files_checked']==55 and s['new_directory_files']==9 and not s['errors']
    factorial=read(ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json')
    assert factorial['caps']['model_requests']==16
    for n in ('REAL_AUTHORIZATION.json','EXECUTION_SCOPE.json','REAL_ATTEMPT.json','RUN_START.json','real_execution'):
        assert not (cpu/n).exists(),'Unexpected REAL recovery artifact: '+n
    checks={p:sha(ROOT/p)==h for p,h in pins.items()};assert all(checks.values())
    result={'status':'PASS_SAVED_EVIDENCE_RECOUNT_NOT_NEW_EXPERIMENT','initial_probe':{'worker_status':w0['status'],'controller_status':'STOP_NO_RETRY',
      'episodes':initial,'proposal_requests':4,'unique_proposal_texts':len(set(texts)),'selected_harness':f0['selected']['name'],
      'score_replays':4,'new_candidates_query_evaluated':False},'diagnostics':diagnostics,'historical_probe_totals':totals,
      'factorial_preparation':{'syntax_files':55,'new_files':9,'CPU_controls':92,'real_requests':0,'state':'AWAITING_USER_REVIEW'},
      'source_checks':checks,'audit_elapsed_seconds':time.monotonic()-START,
      'new_calls':{'model_loads':0,'tokenizer_loads':0,'GPU_calls':0,'training_updates':0,'task_scores':0,'paid_API_calls':0},
      'limits':['Stored metric recount, not independent regrading','Repeated tasks/RNG streams are not independent replications',
        'Same frozen-model pilot does not measure training, credit efficiency, or task-family transfer',
        'Initial worker results retained despite terminal closeout failure','Do not pool interface arms into a common correctness estimate']}
    assert time.monotonic()-START<60
    dump(B/'RESULTS_v2.json',result)
    print({'status':result['status'],'source_files':len(pins),'historical_counts':totals,'new_calls':result['new_calls']},flush=True)
if __name__=='__main__':main()
