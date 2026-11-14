"""All-Proposer worker. No task scoring, prefix salvage or candidate dispatch."""
import argparse,json,os,sys,time,traceback
from pathlib import Path
from factor_common import B,STATUS,authority,setup,prepared,dump,digest

class NoTaskScores:
    def score(self,*a,**kw):raise RuntimeError('No task scoring permitted in this scope')

def execute_flow(planned,full,backend,codec,out,deadline,resource_sample=lambda:{'kind':'CPU_FIXTURE'}):
    setup()
    from interface_engine import run_engine
    before=digest(planned)
    result=run_engine(planned,full,backend,codec,NoTaskScores(),out,deadline,resource_sample)
    if len(result['responses'])!=16 or result['CPU_task_scores']!=0 or result['candidate_executions']!=0 or result['ledger']['reserved_output_tokens']!=1024:
        raise RuntimeError('All-Proposer count/conservation')
    if before!=digest(planned):raise RuntimeError('Any sealed request mutated')
    dump(Path(out)/'all_request_identity_audit.json',{'before_and_after_sha256':before,'requests':16,'candidate_executions':0,'task_scores':0})
    return result

def run(scope_path,auth_path,deadline):
    scope,design=authority(scope_path,auth_path);out=Path(scope['out']);out.mkdir(exist_ok=False)
    dump(out/'component_attempt.json',{'attempt_consumed':True,'scope_sha256':digest(scope),'pid':os.getpid()})
    try:
        setup();os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
        from interface_runtime import offline,fresh_host,verify_native,load_codec,load_real_model,backend_for
        offline();fresh_host(out,'preimport_memory.json',deadline);verify_native(design['model'],out,deadline)
        torch,codec=load_codec(design['model'])
        planned,proofs,full=prepared(codec,codec.tok.backend_tokenizer,out/'input_identity')
        dump(out/'prepared_requests.json',planned);dump(out/'prompt_contracts.json',proofs);dump(out/'full_prompts.json',full)
        if time.monotonic()>=deadline:raise RuntimeError('Deadline before model')
        model=load_real_model(torch,design['model'],out,deadline)
        from probe_prompts import SupportOnly
        from trace_writer import Trace
        writer=Trace(out/'backend_trace.jsonl')
        def trace(v):writer({'observed_unix':time.time(),**v})
        backend,counted=backend_for(model,codec,SupportOnly(),trace,deadline)
        def resource():
            try:return {'GPU_allocated_bytes':torch.cuda.memory_allocated(0),'GPU_reserved_bytes':torch.cuda.memory_reserved(0),
              'GPU_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'GPU_peak_reserved_bytes':torch.cuda.max_memory_reserved(0)}
            except Exception as exc:return {'GPU_metric_missing':repr(exc)}
        result=execute_flow(planned,full,backend,codec,out/'flow',deadline,resource)
        if backend.calls!=16 or counted.attempts!=backend.forward_calls or counted.attempts>1024 or counted.fed>33776:raise RuntimeError('Root conservation')
        dump(out/'worker_summary.json',{'status':STATUS,'source_scope_sha256':digest(scope),'model_loads':1,'tokenizer_loads':1,
          'high_level_requests':16,'Proposer_requests':16,'Executor_requests':0,'CPU_task_scores':0,'candidate_executions':0,
          'input_tokens':result['ledger']['input_tokens'],'output_tokens':result['ledger']['known_completed_output_tokens'],
          'root_forward_attempts':counted.attempts,'root_fed_tokens':counted.fed,'reserved_output_tokens':1024,
          'backwards':0,'updates':0,'paid_API_calls':0,'all_prepared_requests_sha256':digest(planned),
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
