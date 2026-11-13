"""One frozen original-loader call, only after resource admission. No training."""
import importlib.util
import json
import os
from pathlib import Path
import traceback

from controller import BASE, ROOT, PLAN, check_plan, digest, dump, host_snapshot, headroom_gib


def main():
    plan=check_plan()
    out=BASE/'execution'
    receipt=json.loads((out/'admission.json').read_text())
    assert receipt['plan_sha256']==digest(PLAN)
    # Exclusive marker prevents an additional import/load after any failure.
    dump(out/'worker_invocation.json',{'pid':os.getpid(),'plan_sha256':digest(PLAN)})
    assert os.environ.get('PYTORCH_ALLOC_CONF') is None, 'Unexpected overriding allocator config'
    native=Path(plan['native_path'])
    for item in plan['files']:
        path=native/item['name']
        assert path.stat().st_size==item['bytes'] and digest(path)==item['sha256']
    dump(out/'native_files_verified.json',{'files':plan['files']})
    final_gate=host_snapshot()
    dump(out/'before_model_admission.json',final_gate)
    assert headroom_gib(final_gate)>=12, 'Headroom fell below admission threshold before model imports'
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
        HF_HUB_DISABLE_TELEMETRY='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false',
        TORCH_SHOW_CPP_STACKTRACES='1',TORCH_DISABLE_ADDR2LINE='1')
    path=ROOT/'bottleneck_diagnostics/load_diagnostic_v1/run_load_probe.py'
    spec=importlib.util.spec_from_file_location('frozen_original_loader',path)
    helper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.OUT=out
    assert helper.NATIVE==native
    # No Transformers monkeypatch; original warmup and init_model remain intact.
    try:
        helper.worker('gpu_native',plan)
    except BaseException:
        dump(out/'worker_exception.json',{'traceback':traceback.format_exc(),'training_updates':0})
        raise


if __name__=='__main__':
    main()
