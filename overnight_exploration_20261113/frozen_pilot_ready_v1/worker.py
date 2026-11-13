"""Denied by default; heavyweight imports only inside a consumed load attempt."""
import argparse,json,os,sys,time,traceback
from pathlib import Path
from common import B,ROOT,CAPS,check,digest,dump

def run(scope_path,auth_path,mode,deadline):
    scope,auth=check(scope_path,auth_path,mode)
    if time.monotonic()>=deadline:raise RuntimeError('Deadline before worker')
    out=Path(scope['out']);out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(B.parent/'pilot_supervision_cpu_v1'))
    from supervision import load_once
    try:
        from runtime import components
        torch,model,codec,device,metadata=load_once(out/'component_attempt.json',digest(scope),True,
          lambda:components(mode,scope,out,deadline))
        core=B.parent/'generation_backend_cpu_v1';old=B.parent/'gsm8k_pilot_cpu_v1'
        sys.path.insert(0,str(core));sys.path.insert(0,str(old))
        from decoder import Backend,TorchProvider,Trace
        from protocol import Registry,Catalog,read_journal
        from runner import Engine
        sys.path.insert(0,str(B.parent/'gsm8k_feedback_v2'))
        from logging_feedback import LoggedFeedbackRenderer
        from runtime import FixtureCatalog
        from replay import CountedCallable,ReplayBackend
        sys.path.insert(0,str(B.parent/'gsm8k_candidate_v1'))
        registry=Registry();catalog=Catalog(registry) if mode=='REAL' else FixtureCatalog(registry)
        trace=Trace(out/'backend_trace.jsonl');renderer=LoggedFeedbackRenderer(codec,registry,trace)
        actor_bound,_=renderer.actor_bound()
        if actor_bound!=933:raise RuntimeError('Reviewed actor envelope changed')
        counted=CountedCallable(model,trace,deadline,1024 if mode=='CPU_FIXTURE' else CAPS['root_forward_attempts'])
        provider=TorchProvider(counted,device,mode+'_'+scope['model_revision'])
        backend=Backend(provider,registry,codec.eos_id,codec.special_ids-{codec.eos_id},codec.valid_ids,trace,deadline)
        if mode=='CPU_FIXTURE':backend.kind='CPU_SCRIPTED_NO_LANGUAGE_MODEL'
        combined=ReplayBackend(backend,counted,trace,out,deadline)
        engine=Engine(out/'flow',registry,catalog,codec,renderer,combined,started_at=deadline-CAPS['wall_seconds'])
        result=engine.run();journal=read_journal(out/'flow/ledger.jsonl',registry)
        generated=sum(r['measured_output'] for r in journal['state']['receipts'].values())
        budget={'generation_requests':backend.calls,'score_replay_requests':combined.requests,
          'total_high_level_requests':backend.calls+combined.requests,'generation_input_tokens':journal['state']['charged']['input_tokens'],
          'score_replay_input_tokens':combined.inputs,'output_tokens':generated,
          'root_forward_attempts':counted.attempts,'decode_forward_attempts':backend.forward_calls}
        if not (budget['generation_requests']<=60 and budget['score_replay_requests']==4 and
          budget['total_high_level_requests']<=64 and budget['generation_input_tokens']+combined.inputs<=131072 and
          generated<=28928 and counted.attempts==backend.forward_calls+4<=28932):raise RuntimeError('Combined resource conservation')
        if mode=='CPU_FIXTURE' and (backend.calls!=52 or result['resources']['cache_hits']!=4 or catalog.scores!=28 or torch.cuda.is_initialized()):
            raise RuntimeError('CPU integration fixture outcome/count changed')
        status='COMPLETE_CPU_FIXTURE_NOT_CAPABILITY_DATA' if mode=='CPU_FIXTURE' else 'COMPLETE_FROZEN_CAPABILITY_AND_NUMERIC_DIAGNOSTIC_NOT_RL'
        summary={'status':status,'mode':mode,'counts':budget,'logical_episodes':28,
          'actual_model_loads':1 if mode=='REAL' else 0,'tokenizer_loads':1,'optimizer_updates':0,'backwards':0,'paid_API_calls':0,
          'component_callback_attempts':1,'CUDA_initialized':torch.cuda.is_initialized(),'replays':combined.results,
          'selected':result['selected'],'source_scope_sha256':digest(scope),'peak_RSS_KiB':__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss}
        dump(out/'worker_summary.json',summary);return 0
    except BaseException as exc:
        dump(out/'worker_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc(),'mode':mode})
        raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('REAL','CPU_FIXTURE'),default='REAL')
    p.add_argument('--scope');p.add_argument('--authorization');p.add_argument('--deadline',type=float)
    args=p.parse_args();scope=args.scope or str(B/('REAL_SCOPE.json' if args.mode=='REAL' else 'CPU_SCOPE.json'))
    auth=args.authorization or str(B/('AUTHORIZATION_PENDING.json' if args.mode=='REAL' else 'CPU_AUTH.json'))
    try:
        return run(scope,auth,args.mode,args.deadline or time.monotonic()+CAPS['wall_seconds'])
    except PermissionError as exc:
        print(json.dumps({'status':'DENIED_BEFORE_HEAVY_IMPORT','reason':str(exc),
          'torch_imported':'torch' in sys.modules,'transformers_imported':'transformers' in sys.modules}),flush=True);return 3
    except BaseException:
        traceback.print_exc();return 1
if __name__=='__main__':raise SystemExit(main())
