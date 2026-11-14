"""One deferred model load, eight review calls, no backward/update/Proposer."""
import argparse,json,os,time,traceback
from pathlib import Path
from numeric_common import B,authority,setup,dump,read,digest,prepare,STATUS
def run(scope_path,auth_path,deadline):
    scope,model_spec=authority(scope_path,auth_path);out=Path(scope['out']);out.mkdir(exist_ok=False)
    dump(out/'component_attempt.json',{'scope_sha256':digest(scope),'pid':os.getpid(),'attempt':1})
    try:
        setup();os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
        from numeric_runtime import offline,fresh_host,verify_native,load_codec,load_real_model,backend_for
        offline();fresh_host(out,'preimport_memory.json',deadline);verify_native(model_spec,out,deadline)
        torch,codec=load_codec(model_spec)
        planned,proof=prepare(codec.tok.backend_tokenizer)
        if planned!=read(B/'PREPARED_REQUESTS.json') or proof!=read(B/'PROMPT_DIFFS.json'):raise RuntimeError('Frozen inputs/proofs changed')
        dump(out/'prepared_requests.json',planned);dump(out/'prompt_diffs.json',proof)
        dump(out/'full_prompts.json',[{'receipt':q['receipt'],'metadata':q['metadata'],'text':codec.decode(q['input_ids'])} for q in planned])
        if time.monotonic()>=deadline:raise RuntimeError('Deadline before model')
        model=load_real_model(torch,model_spec,out,deadline)
        from probe_prompts import SupportOnly
        from protocol import Catalog
        from night_trace import Trace
        writer=Trace(out/'backend_trace.jsonl')
        def trace(v):writer({'observed_unix':time.time(),**v})
        registry=SupportOnly();catalog=Catalog(registry)
        backend,counted=backend_for(model,codec,registry,trace,deadline)
        def resource():return {'GPU_allocated_bytes':torch.cuda.memory_allocated(0),'GPU_reserved_bytes':torch.cuda.memory_reserved(0),
          'GPU_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'GPU_peak_reserved_bytes':torch.cuda.max_memory_reserved(0)}
        from numeric_engine import execute
        result=execute(planned,backend,codec,catalog,out/'flow',deadline,resource)
        if backend.calls!=8 or counted.attempts!=backend.forward_calls or counted.attempts>512 or counted.fed>16888:raise RuntimeError('Root/call conservation')
        dump(out/'worker_summary.json',{'status':STATUS,'source_scope_sha256':digest(scope),'model_loads':1,'tokenizer_loads':1,
          'high_level_requests':8,'Executor_requests':8,'Proposer_requests':0,'CPU_task_scores':8,'candidate_executions':0,
          'input_tokens':result['ledger']['input_tokens'],'output_tokens':result['ledger']['known_completed_output_tokens'],
          'root_forward_attempts':counted.attempts,'root_fed_tokens':counted.fed,'backwards':0,'updates':0,'paid_API_calls':0,
          'resources':resource(),'peak_RSS_KiB':__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss})
        return 0
    except BaseException as exc:
        dump(out/'worker_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc()});raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',default=str(B/'EXECUTION_SCOPE.json'));p.add_argument('--authorization',default=str(B/'AUTHORIZATION_PENDING.json'));p.add_argument('--deadline',type=float);a=p.parse_args()
    try:
        if a.deadline is None:raise PermissionError('Supervised deadline required')
        raise SystemExit(run(a.scope,a.authorization,a.deadline))
    except PermissionError as exc:print({'status':'DENIED_BEFORE_HEAVY_IMPORT','error':str(exc)},flush=True);raise SystemExit(3)
