"""Freeze read-only CPU scope before executing diagnostics."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    old=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1'
    files=[old/'EXECUTION_ARCHIVE.json',old/'COMPLETE_EXECUTION_LOGS.zip',old/'EXECUTION_AUDIT.json',old/'IMPLEMENTATION.json',
      old/'real_execution/prepared_requests.json',old/'real_execution/full_prompts.json',old/'real_execution/prompt_contracts.json',
      old/'real_execution/flow/summary.json',old/'real_execution/backend_trace.jsonl',
      ROOT/'bottleneck_diagnostics/output_semantics_contract_v1/contracts.py',
      ROOT/'overnight_exploration_20261113/generation_backend_cpu_v1/decoder.py']
    files += [B/n for n in ('prefix_contracts.py','build_factorial.py','prepare_inputs.py','cpu_diagnose.py')]
    value={'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files},
      'tokenizer_path':'/home/lxy/harness-rsi-load-probe-v1/model/tokenizer.json',
      'tokenizer_sha256':'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
      'tokenizers_version':'0.22.2','CPU_budget':{'wall_seconds':120,'cleanup_seconds':5,'tokenizer_loads':1,
        'model_loads':0,'GPU_calls':0,'model_requests':0,'updates':0,'paid_API_calls':0,'new_artifact_bytes':16777216}}
    with (B/'SOURCE_MANIFEST.json').open('x') as f:json.dump(value,f,indent=2)
if __name__=='__main__':main()
