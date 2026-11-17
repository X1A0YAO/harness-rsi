"""Exclusive real execution entry point. Any infrastructure failure ends this run."""
import json,os,sys,time,traceback
from common import B,ROOT,dump,append,read,sha

def main():
    out=B/'real_execution'
    out.mkdir(exist_ok=False)
    engine=None;started=time.monotonic()
    try:
        seal=read(B/'IMPLEMENTATION_v2.json')
        for name,expected in seal['source_sha256'].items():
            if sha(B/name)!=expected:raise RuntimeError('Frozen implementation changed '+name)
        for name,expected in seal['external_source_sha256'].items():
            if sha(ROOT/name)!=expected:raise RuntimeError('External frozen source changed '+name)
        checks=read(B/'CPU_INTEGRATION_RESULTS_v2.json')
        if checks['status']!='PASS' or sha(B/'CPU_INTEGRATION_RESULTS_v2.json')!=seal['CPU_results_sha256']:raise RuntimeError('CPU integration gate absent/changed')
        cfg=read(B/'CONFIG.json');os.environ.update(cfg['prompt_environment'])
        from runtime import Engine
        engine=Engine(out,cfg)
        from experiment import run
        result=run(engine,out)
        final=engine.final();dump(out/'FINAL_CHECKS.json',final)
        dump(out/'STATUS.json',{'status':'COMPLETED_BOUNDED_PILOT','stop':result.get('stop'),'elapsed_s':time.monotonic()-started,'counts':engine.count})
        print(json.dumps({'status':'COMPLETED','stop':result.get('stop'),'counts':engine.count}),flush=True)
    except BaseException as e:
        dump(out/'FAILURE.json',{'error':repr(e),'traceback':traceback.format_exc(),'counts':None if engine is None else engine.count})
        if engine is not None:
            try:engine.torch.save({'adapter':[p.detach().cpu().clone() for p in engine.params]},out/'failure_adapter.pt')
            except BaseException:pass
        dump(out/'STATUS.json',{'status':'FAILED_STOP_NO_RETRY','error':repr(e),'elapsed_s':time.monotonic()-started,'counts':None if engine is None else engine.count})
        raise

if __name__=='__main__':main()
