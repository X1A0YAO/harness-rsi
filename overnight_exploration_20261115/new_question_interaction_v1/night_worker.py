"""One frozen model load; full8x4 measured grid; no gradients/updates."""
import argparse,os,time,traceback
from pathlib import Path
from night_common import B,STATUS,authority,setup,read,dump,digest,Registry,Catalog
def run(scope_path,auth_path,deadline,*,_cpu_fixture=False):
    if _cpu_fixture:
        from night_common import MODEL_SCOPE
        scope=read(scope_path);spec=read(MODEL_SCOPE)['model']
        if scope.get('mode')!='CPU_FIXTURE' or not Path(scope['out']).resolve().is_relative_to((B/'cpu_execution').resolve()):
            raise PermissionError('CPU fixture path/mode')
    else:scope,spec=authority(scope_path,auth_path)
    out=Path(scope['out']);out.mkdir(exist_ok=False)
    dump(out/'component_attempt.json',{'attempt':1,'scope_sha256':digest(scope),'pid':os.getpid()})
    try:
        setup();os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
        from night_runtime import offline,fresh_host,verify_native,load_codec,load_real_model,backend_for
        offline();fresh_host(out,'preimport_memory.json',deadline);verify_native(spec,out,deadline);torch,codec=load_codec(spec)
        from utility_prompts import templates
        rebuilt=templates(codec,read(B/'DATA.json'));dump(out/'rebuilt_templates.json',rebuilt)
        if rebuilt!=read(B/'PREPARED_TEMPLATES.json'):raise RuntimeError('Frozen template mismatch before model load')
        if time.monotonic()>=deadline:raise RuntimeError('Preload deadline')
        model=load_real_model(torch,spec,out,deadline)
        from night_trace import Trace
        writer=Trace(out/'backend_trace.jsonl')
        def trace(v):writer({'observed_unix':time.time(),**v})
        registry=Registry();backend,counted=backend_for(model,codec,registry,trace,deadline)
        def resource():return {'GPU_allocated_bytes':torch.cuda.memory_allocated(0),'GPU_reserved_bytes':torch.cuda.memory_reserved(0),
          'GPU_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'GPU_peak_reserved_bytes':torch.cuda.max_memory_reserved(0)}
        from night_engine import execute
        flow=execute(read(B/'SCHEDULE.json'),rebuilt,registry,backend,codec,Catalog(registry),out/'flow',deadline,resource)
        if backend.calls!=64 or counted.attempts!=backend.forward_calls or counted.attempts>18432 or counted.fed>149504:raise RuntimeError('Root conservation')
        dump(out/'worker_summary.json',{'status':STATUS,'source_scope_sha256':digest(scope),'mode':'CPU_FIXTURE' if _cpu_fixture else 'REAL',
          'model_loads':0 if _cpu_fixture else 1,'tokenizer_loads':0 if _cpu_fixture else 1,'CPU_mock_loader_callbacks':1 if _cpu_fixture else 0,'high_level_requests':64,
          'Executor_requests':64,'Proposer_requests':0,'CPU_task_scores':32,'pipeline_count':32,'input_tokens':flow['ledger']['input_tokens'],
          'output_tokens':flow['ledger']['known_completed_output_tokens'],'root_forward_attempts':counted.attempts,'root_fed_tokens':counted.fed,
          'backwards':0,'updates':0,'paid_API_calls':0,'cache_hits':0,'resources':resource(),
          'peak_RSS_KiB':__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss})
        return 0
    except BaseException as exc:
        dump(out/'worker_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc()});raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',default=str(B/'EXECUTION_SCOPE.json'));p.add_argument('--authorization',default=str(B/'AUTHORIZATION_PENDING.json'));p.add_argument('--deadline',type=float);a=p.parse_args()
    if a.deadline is None:raise SystemExit('Supervised deadline required')
    raise SystemExit(run(a.scope,a.authorization,a.deadline))
