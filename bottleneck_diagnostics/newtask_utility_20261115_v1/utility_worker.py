"""One frozen model load, support-only proposer search, sealed query evaluation."""
import argparse,os,time,traceback
from pathlib import Path
from utility_common import B,STATUS,authority,setup,read,dump,digest,Registry,Catalog
def run(scope_path,auth_path,deadline):
    scope,spec=authority(scope_path,auth_path);out=Path(scope['out']);out.mkdir(exist_ok=False)
    dump(out/'component_attempt.json',{'attempt':1,'scope_sha256':digest(scope),'pid':os.getpid()})
    try:
        setup();os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
        from utility_runtime import offline,fresh_host,verify_native,load_codec,load_real_model,backend_for
        offline();fresh_host(out,'preimport_memory.json',deadline);verify_native(spec,out,deadline);torch,codec=load_codec(spec)
        from utility_prompts import templates
        data=read(B/'DATA.json');rebuilt=templates(codec,data);dump(out/'rebuilt_templates.json',rebuilt)
        if rebuilt!=read(B/'PREPARED_TEMPLATES.json'):raise RuntimeError('Frozen template mismatch before model load')
        model=load_real_model(torch,spec,out,deadline)
        from night_trace import Trace
        writer=Trace(out/'backend_trace.jsonl')
        def trace(v):writer({'observed_unix':time.time(),**v})
        registry=Registry();backend,counted=backend_for(model,codec,registry,trace,deadline)
        def resource():return {'GPU_allocated_bytes':torch.cuda.memory_allocated(0),'GPU_reserved_bytes':torch.cuda.memory_reserved(0),
          'GPU_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'GPU_peak_reserved_bytes':torch.cuda.max_memory_reserved(0)}
        from utility_engine import execute
        flow=execute(data,rebuilt,registry,backend,codec,Catalog(registry),out/'flow',deadline,resource)
        if backend.calls!=len(flow['requests']) or counted.attempts!=backend.forward_calls or counted.attempts>55808 or counted.fed>465408:raise RuntimeError('Root conservation')
        dump(out/'worker_summary.json',{'status':STATUS,'source_scope_sha256':digest(scope),'model_loads':1,'tokenizer_loads':1,
          'high_level_requests':backend.calls,'Proposer_requests':flow['Proposer_requests'],'Executor_requests':flow['Executor_requests'],
          'CPU_task_scores':flow['CPU_task_scores'],'pipeline_count':flow['pipeline_count'],'input_tokens':flow['ledger']['input_tokens'],
          'output_tokens':flow['ledger']['known_completed_output_tokens'],'root_forward_attempts':counted.attempts,'root_fed_tokens':counted.fed,
          'valid_candidates':sum(c['valid'] for c in flow['candidates']),'backwards':0,'updates':0,'paid_API_calls':0,'resources':resource(),
          'peak_RSS_KiB':__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss})
        return 0
    except BaseException as exc:
        dump(out/'worker_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc()});raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',default=str(B/'EXECUTION_SCOPE.json'));p.add_argument('--authorization',default=str(B/'AUTHORIZATION_PENDING.json'));p.add_argument('--deadline',type=float);a=p.parse_args()
    if a.deadline is None:raise SystemExit('Supervised deadline required')
    raise SystemExit(run(a.scope,a.authorization,a.deadline))
