"""One CPU fixture integration; deny REAL twice, never authorize or run it."""
import datetime,json,os,subprocess,sys,time
from pathlib import Path
from common import B,ROOT,sha,dump
START=time.monotonic();CONTROLS=[]
def check(name,value):
    if not value:raise AssertionError(name)
    CONTROLS.append(name)
def child(name,argv,expected):
    result=subprocess.run(argv,cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'},
      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=max(.1,235-(time.monotonic()-START)))
    with (B/(name+'.log')).open('x') as f:f.write(result.stdout)
    check(name+'_exit',result.returncode==expected)
    return result.stdout
def denied(name,argv):
    raw=child(name,argv,3);row=json.loads(raw)
    check(name+'_before_import',row['status']=='DENIED_BEFORE_HEAVY_IMPORT' and row['torch_imported'] is False and row['transformers_imported'] is False)
def main():
    check('before_cutoff',datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc))
    check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    check('no_prior_attempt',not (B/'RESULTS.json').exists() and not (B/'attempts').exists())
    prepared=json.loads((B/'PREPARED.json').read_text())
    for path,value in prepared['source_sha256'].items():check('source_'+path,sha(ROOT/path)==value)
    for name,value in prepared['manifest_sha256'].items():check('manifest_'+name,sha(B/name)==value)
    check('REAL_not_approved',json.loads((B/'AUTHORIZATION_PENDING.json').read_text())['approved'] is False)
    py=sys.executable
    denied('default_worker_denied',[py,str(B/'worker.py')])
    denied('CPU_authority_cannot_launch_REAL',[py,str(B/'launch.py'),'--authorization',str(B/'CPU_AUTH.json')])
    check('denials_no_outputs',not (B/'gpu_execution').exists() and not (B/'gpu_supervision').exists() and not (B/'attempts').exists())
    child('positive_CPU',[py,str(B/'launch.py'),'--mode','CPU_FIXTURE'],0)
    result=json.loads((B/'cpu_execution/worker_summary.json').read_text());c=result['counts']
    supervision=json.loads((B/'cpu_supervision/supervisor.json').read_text())
    check('CPU_only_status',result['status']=='COMPLETE_CPU_FIXTURE_NOT_CAPABILITY_DATA')
    check('no_model_or_training',result['actual_model_loads']==result['backwards']==result['optimizer_updates']==result['paid_API_calls']==0)
    check('single_component_and_tokenizer',result['component_callback_attempts']==result['tokenizer_loads']==1)
    check('CUDA_never_initialized',result['CUDA_initialized'] is False)
    check('request_budget',c['generation_requests']==52 and c['score_replay_requests']==4 and c['total_high_level_requests']==56)
    check('root_accounting',c['root_forward_attempts']==c['decode_forward_attempts']+4<=1024)
    check('RSS_cap',result['peak_RSS_KiB']<=1536*1024)
    check('teacher_scores_fixture_exact',len(result['replays'])==4 and all(x['max_abs_token_logprob_delta']==0 for x in result['replays']))
    check('cleanup_confirmed',supervision['status']=='WORKER_EXITED_OK' and supervision['cleanup']['confirmed_no_live_owned'])
    traces=[json.loads(line) for line in (B/'cpu_execution/backend_trace.jsonl').read_text().splitlines()]
    events=[json.loads(line) for line in (B/'cpu_execution/flow/events.jsonl').read_text().splitlines()]
    requests=[json.loads(line) for line in (B/'cpu_execution/flow/requests.jsonl').read_text().splitlines()]
    replay=[x for x in traces if x['event']=='replay_complete']
    check('actor_4_replays_inc_EOS',len(replay)==4 and all(x['value']['generated_ids'][-1]==151645 for x in replay))
    check('all_requests_stored',len(requests)==52)
    shared=next(i for i,x in enumerate(traces) if x['event']=='shared_context')
    actor=next(i for i,x in enumerate(traces) if x['event']=='begin' and x['role']=='proposer')
    check('feedback_before_actor',shared<actor)
    selected=next(i for i,x in enumerate(events) if x['event']=='selection_sealed')
    first_query=next(i for i,x in enumerate(events) if x['event']=='evaluation' and x['value']['phase']=='query')
    check('selection_before_query',selected<first_query)
    initial_owner=sha(B/'cpu_supervision/ownership.json');load_marker=sha(B/'cpu_execution/component_attempt.json')
    denied('controller_reentry_denied',[py,str(B/'launch.py'),'--mode','CPU_FIXTURE'])
    check('reentry_no_new_worker',sha(B/'cpu_supervision/ownership.json')==initial_owner and sha(B/'cpu_execution/component_attempt.json')==load_marker)
    for path,value in prepared['source_sha256'].items():check('unchanged_'+path,sha(ROOT/path)==value)
    bytes_now=sum(p.stat().st_size for p in B.rglob('*') if p.is_file())
    check('artifact_cap',bytes_now<32*1024**2)
    dump(B/'RESULTS.json',{'status':'PASS_ONE_CPU_ASSEMBLY_NOT_QWEN_CAPABILITY_OR_TRAINING',
      'controls':len(CONTROLS),'control_names':CONTROLS,'worker':result,'supervisor_status':supervision['status'],
      'elapsed_seconds':time.monotonic()-START,'artifact_bytes_before_result':bytes_now,
      'actual_language_model_loads':0,'tokenizer_loads':1,'training_updates':0,'backwards':0,
      'real_host_queries':0,'paid_API_calls':0,'execution_attempts':1,'retries':0,
      'source_sha256':prepared['source_sha256'],'REAL_approved':False})
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        dump(B/'FAILURE.json',{'status':'STOP_NO_RETRY_CPU_ASSEMBLY','error':repr(exc),'controls_passed':CONTROLS,
          'elapsed_seconds':time.monotonic()-START});raise
