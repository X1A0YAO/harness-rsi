"""A single fresh worker for the explicitly resumed finite diagnostic."""
import importlib.util
import json
import os
from pathlib import Path
from bottleneck_diagnostics.contract import ROOT, PLAN, load_plan, sha
from bottleneck_diagnostics.resource_load_v1.controller import dump, host_snapshot, headroom_gib, digest

BASE=Path(__file__).resolve().parent
OUT=BASE/'execution'

def main():
    plan=load_plan()
    auth=json.loads((BASE/'AUTHORIZATION.json').read_text())
    receipt=json.loads((OUT/'admission.json').read_text())
    assert auth['approved'] and auth['max_total_updates']==98 and auth['seed']==42
    assert receipt['authorization_sha256']==sha(BASE/'AUTHORIZATION.json')
    assert auth['original_contract_sha256']==sha(PLAN)
    assert all(sha(ROOT/p)==h for p,h in auth['source_sha256'].items())
    dump(OUT/'worker_invocation.json',{'pid':os.getpid(),'authorization_sha256':sha(BASE/'AUTHORIZATION.json')})
    assert os.environ.get('PYTORCH_ALLOC_CONF') is None
    load_plan_data=json.loads((ROOT/'bottleneck_diagnostics/resource_load_v1/PLAN.json').read_text())
    native=Path(auth['native_model_path'])
    for item in load_plan_data['files']:
        p=native/item['name']
        assert p.stat().st_size==item['bytes'] and digest(p)==item['sha256']
    dump(OUT/'native_files_verified.json',{'files':load_plan_data['files']})
    snap=host_snapshot()
    dump(OUT/'before_model_admission.json',snap)
    assert headroom_gib(snap)>=12, 'Fresh before-import admission failed'
    spec=importlib.util.spec_from_file_location('resumed_runtime',BASE/'runtime.py')
    runtime=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    assert runtime.RUN_ID==auth['run_id']
    runtime.execute(plan,BASE/'AUTHORIZATION.json')

if __name__=='__main__': main()
