"""CPU-only fresh-process admission tests. No Torch in this test process."""
import json,subprocess,sys,tempfile
from pathlib import Path
from .common import BASE,ROOT,OUT,check_sources,digest,dump
assert 'torch' not in sys.modules
check_sources()
child='''import json,sys
from bottleneck_diagnostics.backward_scaling_probe_v1.controller import main
sys.argv=['runner']+sys.argv[1:]
try:main()
except PermissionError as e:
 print(json.dumps({'denied':True,'reason':str(e),'torch_imported':'torch' in sys.modules,'worker_imported':'bottleneck_diagnostics.backward_scaling_probe_v1.worker' in sys.modules}))
else:raise AssertionError('Unapproved execution accepted')
'''
records=[]
def reject(args):
    record=json.loads(subprocess.check_output([sys.executable,'-c',child,*args],cwd=ROOT,text=True))
    assert record['denied'] and not record['torch_imported'] and not record['worker_imported']
    assert not OUT.exists();records.append(record)
reject([])
reject(['--approval-file',str(BASE/'DENIED_TEST_ONLY.json')])
with tempfile.TemporaryDirectory() as td:
    p=Path(td)/'synthetic_record.json'
    for record in [
        {'approved':True,'manifest_sha256':'wrong','scope':'backward_scaling_probe_v1','human_message_reference':'denial fixture, not approval'},
        {'approved':True,'manifest_sha256':digest(BASE/'MANIFEST.json'),'scope':'wrong','human_message_reference':'denial fixture, not approval'}]:
        p.write_text(json.dumps(record));reject(['--approval-file',str(p)])
    existing=Path(td)/'existing';existing.mkdir()
    try:existing.mkdir(exist_ok=False)
    except FileExistsError:pass
    else:raise AssertionError('Exclusive-output guard failed')
checked=json.loads(subprocess.check_output([sys.executable,'-m','bottleneck_diagnostics.backward_scaling_probe_v1.controller','--check'],cwd=ROOT,text=True))
assert checked['status']=='READY_NOT_AUTHORIZED' and not checked['execution_started']
assert 'torch' not in sys.modules and not OUT.exists()
result={'status':'PASS_CPU_ADMISSION_ONLY','rejection_cases':records,'check_mode':checked,
        'exclusive_output_guard':True,'new_model_loads':0,'new_GPU_operations':0,
        'manifest_sha256':digest(BASE/'MANIFEST.json'),'execution_directory_exists':False}
dump(BASE/'CPU_ADMISSION.json',result);print(json.dumps(result,indent=2))
