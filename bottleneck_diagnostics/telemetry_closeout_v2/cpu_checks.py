"""One stdlib-only suite, injected controller cases and ONE real host query."""
import builtins,hashlib,io,json,os,subprocess,sys,time,unittest
from pathlib import Path
from unittest import mock
B=Path(__file__).resolve().parent;ROOT=B.parents[1];sys.path.insert(0,str(ROOT))
START=time.monotonic();CASES=B/'cpu_cases';CASES.mkdir(exist_ok=False)
REAL_HOST=[];ORIGINAL_IMPORT=builtins.__import__
FORBIDDEN={'torch','transformers','peft','bitsandbytes','numpy','accelerate','safetensors'}
def guarded_import(name,*args,**kwargs):
    if name.split('.')[0] in FORBIDDEN:raise RuntimeError('Heavyweight import forbidden in CPU check: '+name)
    return ORIGINAL_IMPORT(name,*args,**kwargs)
builtins.__import__=guarded_import
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):
        raise RuntimeError('Weight file reads forbidden')
sys.addaudithook(audit)
from closeout import finalize,dump,local_artifact_check,HOST_QUERY_SECONDS,FINAL_RESERVE_SECONDS
import launch_v2

class Checks(unittest.TestCase):
    def setUp(self):
        self.b=CASES/self._testMethodName;self.b.mkdir();self.out=self.b/'out';self.out.mkdir();self.sup=self.b/'sup';self.sup.mkdir()
        self.worker=self.out/'worker.json';dump(self.worker,{'status':'WORKER_COMPLETE','source_scope_sha256':'a'*64})
        self.status={'status':'WORKER_EXITED_OK','cleanup':{'confirmed_no_live_owned':True}}
        self.calls=[];self.clock=100.;self.limit=1024**2
    def query(self,*,timeout):
        self.calls.append(timeout)
        self.assertEqual(timeout,10.)
        return {'committed_bytes':4*1024**3,'commit_limit_bytes':8*1024**3}
    def finish(self,**kw):
        args=dict(supervisor=self.status,worker_path=self.worker,expected_status='WORKER_COMPLETE',
          scope_sha256='a'*64,mode='REAL',deadline=120.,directories=(self.out,self.sup),artifact_limit=self.limit,
          summary_path=self.sup/'controller_summary.json',snapshot_path=self.sup/'final_memory.json',
          host_query=self.query,now=lambda:self.clock)
        args.update(kw);result=finalize(**args)
        if result.get('terminal_summary_persisted') is not False:
            self.assertEqual(json.loads((self.sup/'controller_summary.json').read_text())['status'],result['status'])
        return result
    def test_00_old_failure_and_sources_preserved(self):
        old=ROOT/'overnight_exploration_20261113/frozen_pilot_ready_v1'
        self.assertEqual(hashlib.sha256((old/'launch.py').read_bytes()).hexdigest(),'3097cdd715a8c3e45a24449f3a33f209c4e4c6529b8b9d8d4310bc0f7b22f89f')
        self.assertEqual(json.loads((old/'real_authorization_20261114/EXIT.json').read_text())['returncode'],1)
        self.assertFalse((old/'gpu_supervision/controller_summary.json').exists())
        scope=json.loads((old/'REAL_SCOPE.json').read_text())
        for p,h in scope['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),h)
    def test_01_local_check_has_no_host_query(self):
        local_artifact_check((self.out,self.sup),self.limit);self.assertEqual(self.calls,[])
    def test_02_complete_uses_ten_seconds(self):
        r=self.finish();self.assertEqual(r['status'],'COMPLETE');self.assertEqual(self.calls,[10.]);self.assertTrue(r['fresh_final_telemetry'])
    def test_03_old_ten_ms_timeout_regression(self):
        def old_sensitive(*,timeout):
            self.calls.append(timeout)
            if timeout<1:raise subprocess.TimeoutExpired('fixture',timeout)
            return {'committed_bytes':0,'commit_limit_bytes':8*1024**3}
        self.assertEqual(self.finish(host_query=old_sensitive)['status'],'COMPLETE');self.assertEqual(self.calls,[10.])
    def test_04_timeout_is_terminal_and_persisted(self):
        def fail(*,timeout):self.calls.append(timeout);raise subprocess.TimeoutExpired('fixture',timeout)
        r=self.finish(host_query=fail);self.assertEqual(r['status'],'STOP_NO_RETRY');self.assertEqual(self.calls,[10.]);self.assertFalse(r['fresh_final_telemetry'])
    def test_05_insufficient_time_does_not_shrink_query(self):
        r=self.finish(deadline=109.99);self.assertEqual(r['status'],'STOP_NO_RETRY');self.assertEqual(self.calls,[])
    def test_06_expired_deadline_no_query(self):
        self.assertEqual(self.finish(deadline=99.)['status'],'STOP_NO_RETRY');self.assertEqual(self.calls,[])
    def test_07_query_crossing_deadline_is_failure(self):
        def slow(*,timeout):v=self.query(timeout=timeout);self.clock=121.;return v
        self.assertEqual(self.finish(host_query=slow)['status'],'STOP_NO_RETRY')
    def test_08_low_final_headroom(self):
        def low(*,timeout):self.calls.append(timeout);return {'committed_bytes':7*1024**3,'commit_limit_bytes':8*1024**3}
        self.assertEqual(self.finish(host_query=low)['status'],'STOP_NO_RETRY')
    def test_09_exact_two_gib_passes(self):
        def edge(*,timeout):return {'committed_bytes':6*1024**3,'commit_limit_bytes':8*1024**3}
        self.assertEqual(self.finish(host_query=edge)['status'],'COMPLETE')
    def test_10_nonfinite_unknown_telemetry_stops(self):
        self.assertEqual(self.finish(host_query=lambda **kw:{'committed_bytes':float('nan'),'commit_limit_bytes':8*1024**3})['status'],'STOP_NO_RETRY')
    def test_11_failed_worker_never_queries(self):
        self.status['status']='STOP_WORKER_EXIT';self.assertEqual(self.finish()['status'],'STOP_NO_RETRY');self.assertEqual(self.calls,[])
    def test_12_unconfirmed_cleanup_never_queries(self):
        self.status['cleanup']['confirmed_no_live_owned']=False;self.assertEqual(self.finish()['status'],'STOP_NO_RETRY');self.assertEqual(self.calls,[])
    def test_13_summary_identity_never_queries(self):
        self.assertEqual(self.finish(scope_sha256='b'*64)['status'],'STOP_NO_RETRY');self.assertEqual(self.calls,[])
    def test_14_artifact_failure_before_query(self):
        (self.out/'large.txt').write_text('x'*6000)
        self.assertEqual(self.finish(artifact_limit=10000)['status'],'STOP_NO_RETRY');self.assertEqual(self.calls,[])
    def test_15_artifact_growth_during_query(self):
        def grow(*,timeout):v=self.query(timeout=timeout);(self.out/'growth.txt').write_text('x'*(1024**2));return v
        self.assertEqual(self.finish(host_query=grow)['status'],'STOP_NO_RETRY')
    def test_16_snapshot_persistence_failure(self):
        def persist(p,v):
            if Path(p).name=='final_memory.json':raise OSError('Injected fsync/write failure')
            dump(p,v)
        self.assertEqual(self.finish(persist=persist)['status'],'STOP_NO_RETRY')
    def test_17_summary_persistence_failure_not_success(self):
        def persist(p,v):
            if Path(p).name=='controller_summary.json':raise OSError('Injected terminal write failure')
            dump(p,v)
        with mock.patch('sys.stdout',new=io.StringIO()):r=self.finish(persist=persist)
        self.assertEqual(r['status'],'STOP_NO_RETRY');self.assertFalse(r['terminal_summary_persisted'])
    def test_18_cpu_fixture_never_queries_host(self):
        self.assertEqual(self.finish(mode='CPU_FIXTURE')['status'],'COMPLETE');self.assertEqual(self.calls,[])
    def test_19_default_denied_before_heavy_import(self):
        p=subprocess.run([sys.executable,'-B',str(B/'launch_v2.py')],capture_output=True,text=True,timeout=10,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
        (self.b/'default_denied.log').write_text(p.stdout+p.stderr)
        self.assertEqual(p.returncode,3);r=json.loads(p.stdout);self.assertFalse(r['torch_imported']);self.assertFalse(r['transformers_imported'])
    def test_20_full_controller_mock_worker_and_timeout(self):
        sys.path.insert(0,str(ROOT/'overnight_exploration_20261113/pilot_supervision_cpu_v1'));import supervision
        for fail in (False,True):
            case=self.b/str(fail);case.mkdir();out=case/'out';sup=case/'sup'
            scope={'run_id':'cpu-injected-only','out':str(out),'supervision_out':str(sup)};calls=[];seen=[]
            def fake_supervise(command,directory,memory_fn,**kw):
                seen.append({'command_not_executed':True,'timeout_seconds':kw['timeout_seconds']})
                self.assertLessEqual(kw['timeout_seconds'],1800-FINAL_RESERVE_SECONDS)
                out.mkdir();Path(directory).mkdir();dump(out/'worker_summary.json',{'status':'COMPLETE_FROZEN_CAPABILITY_AND_NUMERIC_DIAGNOSTIC_NOT_RL','source_scope_sha256':launch_v2.digest(scope)})
                return {'status':'WORKER_EXITED_OK','cleanup':{'confirmed_no_live_owned':True}}
            def fake_host(*,timeout):
                calls.append(timeout)
                if fail:raise subprocess.TimeoutExpired('fixture',timeout)
                return {'committed_bytes':0,'commit_limit_bytes':16*1024**3}
            with mock.patch.object(launch_v2,'B',case),mock.patch.object(launch_v2,'check',return_value=(scope,{})),mock.patch.object(supervision,'supervise',fake_supervise),mock.patch.object(supervision,'host_snapshot',fake_host):
                code=launch_v2.run('injected-scope','injected-auth','REAL')
            self.assertEqual(code,1 if fail else 0);self.assertEqual(calls,[10.]);self.assertEqual(len(seen),1)
            self.assertEqual(json.loads((sup/'controller_summary.json').read_text())['status'],'STOP_NO_RETRY' if fail else 'COMPLETE')
    def test_z_one_real_windows_memory_query(self):
        from bottleneck_diagnostics.resource_load_v1.controller import host_snapshot
        def real(*,timeout):
            if REAL_HOST:raise RuntimeError('No second real host query permitted')
            REAL_HOST.append({'requested_timeout':timeout,'started_monotonic':time.monotonic()})
            value=host_snapshot(timeout=timeout);REAL_HOST[0]['elapsed_seconds']=time.monotonic()-REAL_HOST[0]['started_monotonic']
            return value
        r=self.finish(deadline=time.monotonic()+30,now=time.monotonic,host_query=real)
        self.assertEqual(r['status'],'COMPLETE');self.assertEqual(len(REAL_HOST),1)

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2,failfast=True).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    heavy=sorted(FORBIDDEN.intersection(sys.modules))
    summary={'status':'PASS_CPU_ONLY' if result.wasSuccessful() and not heavy else 'STOP_CPU_CHECK_FAILURE',
      'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
      'real_host_queries':REAL_HOST,'heavy_imports':heavy,'model_loads':0,'tokenizer_loads':0,'GPU_calls':0,
      'dummy_model_workers':0,'controller_mock_cases':2,'backwards':0,'updates':0,'paid_API_calls':0,
      'elapsed_seconds':time.monotonic()-START,'original_launch_sha256':hashlib.sha256((launch_v2.OLD/'launch.py').read_bytes()).hexdigest()}
    dump(B/'CPU_RESULTS.json',summary);print(json.dumps(summary),flush=True)
    raise SystemExit(0 if summary['status']=='PASS_CPU_ONLY' else 1)
