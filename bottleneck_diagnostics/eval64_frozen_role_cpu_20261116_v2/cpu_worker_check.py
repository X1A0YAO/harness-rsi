"""Read-only source/asset preservation and default-entry denial; no model imports."""
import ast,json,os,subprocess,sys,time
from fm_common import B,ROOT,read,save,sha
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    old=B.parent/'eval64_frozen_20261116_v1';manifest=read(old/'PUBLICATION_MANIFEST.json')
    files=manifest['files']
    for row in files:assert sha(ROOT/row['path'])==row['sha256'],row['path']
    unchanged={}
    for p in (old/'assets').glob('*.json'):
        assert sha(p)==sha(B/'assets'/p.name);unchanged[p.name]=sha(p)
    source=ast.parse((B/'fm_runtime.py').read_text())
    calls=[ast.unparse(n.func) for n in ast.walk(source) if isinstance(n,ast.Call)]
    assert 'FrozenEvaluationRoles' in calls
    assert not any(c.endswith(('.backward','.step','AdamW','gradient_checkpointing_enable')) for c in calls)
    assert read(B/'AUTHORIZATION_PENDING.json')['approved'] is False
    logs=B/'entry_denial_logs';logs.mkdir()
    denied=[]
    for program in ('fm_worker.py','fm_activate.py','fm_launch.py'):
        cmd=[sys.executable,'-B',str(B/program)]
        if program=='fm_worker.py':cmd+=['--deadline',str(time.monotonic()+20)]
        result=subprocess.run(cmd,capture_output=True,timeout=20,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
        (logs/(program+'.stdout')).write_bytes(result.stdout);(logs/(program+'.stderr')).write_bytes(result.stderr)
        assert result.returncode!=0 and b'Separate explicit evaluation approval' in result.stderr
        denied.append(program)
    assert not any((B/n).exists() for n in ('real_execution','real_supervision','DRAFT_SCOPE.json','USER_AUTHORIZATION.json','REAL_RESERVATION.json','REAL_LAUNCH_ATTEMPT.json'))
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    assert not any(m in sys.modules for m in ('torch','transformers','peft','bitsandbytes'))
    save(B/'CPU_WORKER_RESULTS.json',{'status':'PASS_SOURCE_ASSET_AND_UNAPPROVED_ENTRY_DENIAL_CPU','old_direct_files_verified':len(files),'all_copied_assets_identical':unchanged,'runtime_uses_FrozenEvaluationRoles':True,'default_entries_denied_before_loader':denied,'REAL_artifacts_created':False,'model_loads':0,'GPU_operations':0,'updates':0})
    print('PASS old files and assets preserved, runtime wired, unapproved entries denied')
if __name__=='__main__':main()
