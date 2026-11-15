"""Approval gate before model imports; injectable CPU-only context for integration."""
import argparse,time,traceback
from pathlib import Path
from vjp_common import B,STATUS,read,dump,digest,authority,setup,verify
def run(scope_path,approval_path,deadline,context_factory=None):
    scope=authority(scope_path,approval_path);out=Path(scope['out']);out.mkdir(exist_ok=False)
    dump(out/'component_attempt.json',{'scope_sha256':digest(scope),'attempt':1})
    ctx=None
    try:
        setup()
        if context_factory is None:
            from vjp_runtime import load_context
            context_factory=load_context
        ctx=context_factory(out,deadline)
        if scope['mode']=='REAL' and ctx.kind!='REAL_NF4':raise RuntimeError('No stub in REAL authority')
        from vjp_engine import execute
        result=execute(ctx,out/'paths',deadline)
        actual=ctx.runtime_counts()
        if ctx.root_counts()['input_tokens']!=result['counts']['input_tokens']:raise RuntimeError('Root input-token accounting')
        if scope['mode']=='REAL' and (actual['model_loads']!=1 or actual['tokenizer_loads']!=1 or actual['checkpoint_installs']!=1 or actual['optimizer_construction_attempts']):raise RuntimeError('REAL loading/update conservation')
        dump(out/'worker_summary.json',{'status':STATUS,'source_scope_sha256':digest(scope),'kind':ctx.kind,'execution_outcome':result['outcome'],
          'numeric_tools_gate_pass':result['all_requested_numeric_gates_pass'],'engine_counts':result['counts'],'runtime_counts':actual,
          'parameter_hash_unchanged':result['parameter_hash_unchanged'],'optimizer_updates':0,'paid_API_calls':0,'resources':ctx.resource_snapshot()})
        return 0
    except BaseException as exc:
        dump(out/'worker_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc(),'runtime_counts':None if ctx is None else ctx.runtime_counts()});raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--scope',default=str(B/'PENDING_SCOPE.json'));p.add_argument('--approval',default=str(B/'AUTHORIZATION_PENDING.json'));p.add_argument('--deadline',type=float);a=p.parse_args()
    if a.check:
        verify();print(__import__('json').dumps({'status':'IMPLEMENTED_NOT_AUTHORIZED','model_started':False,'torch_imported':'torch' in __import__('sys').modules}));raise SystemExit(0)
    if a.deadline is None:raise PermissionError('Supervised deadline required')
    raise SystemExit(run(a.scope,a.approval,a.deadline))
