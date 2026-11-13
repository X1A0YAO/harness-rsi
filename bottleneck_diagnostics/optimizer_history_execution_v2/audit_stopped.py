"""CPU-only audit of saved partial output. No model or optimizer creation."""
import json,os
from pathlib import Path
from .common import BASE,ROOT,OUT,digest,dump,check

def main():
    check();summary=json.loads((OUT/'summary.json').read_text())
    failure=json.loads((OUT/'seed42/failure.json').read_text())
    sup=json.loads((OUT/'seed42/supervisor.json').read_text())
    assert summary['status']=='STOP_NO_RETRY' and summary['completed_seeds']==[]
    assert (BASE/'launcher.exit_code').read_text().strip()=='1'
    assert not sup['cleanup']['owned_group_present_after_cleanup']
    try:os.killpg(sup['pgid'],0)
    except ProcessLookupError:pass
    else:raise AssertionError('Owned group remains')
    c=failure['counts'];assert c['updates']==c['update_attempts']==16
    assert c['forwards']==c['forward_attempts']==200 and c['backwards']==c['backward_attempts']==33
    assert c['logit_derivatives']==17 and c['cpu_history_maps']==4
    assert not (OUT/'seed43').exists() and not (OUT/'seed44').exists() and not (OUT/'seed42/CE').exists()
    gate=json.loads((OUT/'seed42/EXACT_J/probe16/gradient_gate.json').read_text())
    assert gate['relative_l2']>.05 and gate['cosine']>=.995
    assert not (OUT/'seed42/EXACT_J/probe16/after.pt').exists()
    steps=[json.loads(s) for s in (OUT/'seed42/EXACT_J/steps.jsonl').read_text().splitlines()]
    assert [s['step_after'] for s in steps]==list(range(1,17))
    for s in (OUT/'seed42/artifacts.jsonl').read_text().splitlines():
        item=json.loads(s);assert digest(OUT/item['path'])==item['sha256']
    import torch
    assert not torch.cuda.is_initialized()
    snap=torch.load(OUT/'seed42/EXACT_J/probe16/before.pt',map_location='cpu',weights_only=False)
    import hashlib
    h=hashlib.sha256(b''.join(t.float().numpy().tobytes() for t in snap['weights'])).hexdigest()
    assert h==steps[-1]['theta_after_sha256']
    assert all(int(v['step'])==16 for v in snap['optimizer']['state'].values())
    old=json.loads((ROOT/'bottleneck_diagnostics/endpoint_geometry_v1/analysis/AUDIT.json').read_text())
    assert all(digest(ROOT/p)==v for p,v in old['input_sha256'].items())
    t=[json.loads(s) for s in (OUT/'seed42/host_telemetry.jsonl').read_text().splitlines()]
    result={'status':'PASS_STOP_AND_PARTIAL_ACCOUNTING_ONLY','scientific_experiment_complete':False,
        'failed_gate':gate,'counts':c,'saved_weights_at_update16_sha256':h,
        'checkpoint_has_optimizer_step16':True,'worker_group_absent':True,
        'old_endpoint_records_unchanged':True,'frozen_source_and_plan_hashes_valid':True,
        'minimum_sampled_commit_headroom_gib':min(r['headroom_gib'] for r in t),
        'no_CE_or_later_seed_started':True,'no_model_operations_in_audit':True,'cuda_initialized':torch.cuda.is_initialized(),
        'artifacts_sha256':{str(p.relative_to(ROOT)):digest(p) for p in OUT.rglob('*') if p.is_file()},
        'audit_source_sha256':digest(Path(__file__))}
    dump(BASE/'STOP_AUDIT.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='artifacts_sha256'},indent=2))

if __name__=='__main__':main()
