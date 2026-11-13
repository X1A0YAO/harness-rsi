"""One bounded process/allocator recovery for the seed44 model-load OOM only."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
import gc,hashlib,json,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
import harness_rsi_ppo_kl_pilot as core
import torch
OUT=core.OUT
prior=json.loads((OUT/"run_manifest.json").read_text())
assert len([r for r in prior if r["kind"]=="main"])==12
assert not any(r["seed"]==44 for r in prior)
assert (OUT/"FAILURE_TRACEBACK.log").exists()
assert not (OUT/"recovery_manifest_seed44.json").exists()
env=json.loads((OUT/"environment.json").read_text())
assert hashlib.sha256((ROOT/"harness_rsi_ppo_kl_pilot.py").read_bytes()).hexdigest()==env["source_sha256"]
cache=json.loads((OUT/"reference_cache.json").read_text())
records=[]
core.dump(OUT/"RECOVERY_PLAN.json",{"reason":"First OOM at seed44 initialization before any seed44 optimizer update",
    "maximum_recovery_attempts":1,"seed":44,"completed_arms_repeated":0,
    "change":"fresh process plus PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
    "training_hyperparameters_unchanged":True,"model_revision":core.REV,
    "original_driver_exit_code":(OUT/"driver.exit_code").read_text().strip(),
    "original_completed_manifest_sha256":hashlib.sha256((OUT/"run_manifest.json").read_bytes()).hexdigest()})
try:
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True);torch.manual_seed(44)
    print("ONE RECOVERY ATTEMPT: SEED44 ONLY; fixed optimizer/reward/model",flush=True)
    model,tok=core.original.init_model("Qwen/Qwen3-1.7B",8,core.REV)
    ids=core.original.action_ids(tok)
    reference=torch.tensor(cache["log_probabilities"],device="cuda",dtype=torch.float32).detach()
    assert core.digest_tensor(reference)==cache["hash"]
    params=[p for p in model.parameters() if p.requires_grad]
    initial=[p.detach().cpu().clone() for p in params]
    for arm in core.ARMS:
        result=core.run_arm(model,tok,ids,reference,initial,44,arm,24,"main")
        records.append(result);core.dump(OUT/"recovery_manifest_seed44.json",records)
    print("RECOVERY COMPLETE: all six seed44 arms",flush=True)
except BaseException:
    (OUT/"RECOVERY_FAILURE_TRACEBACK.log").write_text(traceback.format_exc())
    core.dump(OUT/"recovery_manifest_seed44.json",records)
    raise
