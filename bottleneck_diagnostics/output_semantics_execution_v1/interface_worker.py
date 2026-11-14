"""Approved REAL worker; code/CPU gates precede every heavy import."""
import argparse,json,os,sys,time,traceback
from pathlib import Path
from interface_common import B,STATUS,authority,prepared,setup,digest,dump

def execute_flow(planned,full,backend,codec,catalog,out,deadline,resource_sample=lambda:{'kind':'CPU_FIXTURE'}):
    from interface_engine import run_engine
    result=run_engine(planned,full,backend,codec,catalog,out,deadline,resource_sample)
    if len(result['responses'])!=16 or result['CPU_task_scores']!=8 or result['ledger']['reserved_output_tokens']!=1024:
        raise RuntimeError('Final flow count/budget conservation')
    return result

def run(scope_path,auth_path,deadline):
    scope,design=authority(scope_path,auth_path);out=Path(scope['out']);out.mkdir(exist_ok=False)
    dump(out/'component_attempt.json',{'attempt_consumed':True,'scope_sha256':digest(scope),'pid':os.getpid()})
    try:
        setup();os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
        from interface_runtime import offline,fresh_host,verify_native,load_codec,load_real_model,backend_for
        offline();fresh_host(out,'preimport_memory.json',deadline);verify_native(design['model'],out,deadline)
        torch,codec=load_codec(design['model'])
        planned,diffs,full=prepared(codec,codec.tok.backend_tokenizer)
        dump(out/'prepared_requests.json',planned);dump(out/'prompt_contracts.json',diffs);dump(out/'full_prompts.json',full)
        if time.monotonic()>=deadline:raise RuntimeError('Deadline before model')
        model=load_real_model(torch,design['model'],out,deadline)
        from probe_prompts import SupportOnly
        from protocol import Catalog
        from decoder import Trace
        registry=SupportOnly();catalog=Catalog(registry);writer=Trace(out/'backend_trace.jsonl')
        def trace(v):writer({'observed_unix':time.time(),**v})
        backend,counted=backend_for(model,codec,registry,trace,deadline)
        def resource():
            try:return {'GPU_allocated_bytes':torch.cuda.memory_allocated(0),'GPU_reserved_bytes':torch.cuda.memory_reserved(0),
              'GPU_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'GPU_peak_reserved_bytes':torch.cuda.max_memory_reserved(0)}
            except Exception as exc:return {'GPU_metric_missing':repr(exc)}
        result=execute_flow(planned,full,backend,codec,catalog,out/'flow',deadline,resource)
        if backend.calls!=16 or counted.attempts!=backend.forward_calls or counted.attempts>1024 or counted.fed>33776:raise RuntimeError('Root request conservation')
        dump(out/'worker_summary.json',{'status':STATUS,'source_scope_sha256':digest(scope),'model_loads':1,'tokenizer_loads':1,
          'high_level_requests':16,'root_forward_attempts':counted.attempts,'root_fed_tokens':counted.fed,
          'input_tokens':result['ledger']['input_tokens'],'output_tokens':result['ledger']['known_completed_output_tokens'],
          'reserved_output_tokens':1024,'CPU_task_scores':8,'candidate_executions':0,'backwards':0,'updates':0,'paid_API_calls':0,
          'peak_RSS_KiB':__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss,'resources':resource()})
        return 0
    except BaseException as exc:
        dump(out/'worker_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc()});raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--scope',default=str(B/'EXECUTION_SCOPE.json'))
    p.add_argument('--authorization',default=str(B/'AUTHORIZATION_PENDING.json'));p.add_argument('--deadline',type=float);a=p.parse_args()
    try:
        if a.deadline is None:raise PermissionError('Supervised deadline required')
        return run(a.scope,a.authorization,a.deadline)
    except PermissionError as exc:
        print(json.dumps({'status':'DENIED_BEFORE_HEAVY_IMPORT','reason':str(exc),'torch_imported':'torch' in sys.modules}),flush=True);return 3
    except BaseException:traceback.print_exc();return 1
if __name__=='__main__':raise SystemExit(main())
