"""Lightweight read-only status; no model imports."""
import json,time
from pathlib import Path
B=Path(__file__).resolve().parent;o=B/'real_execution';s=B/'real_supervision'
def read(p):return json.loads(p.read_text())
files=list(o.iterdir()) if o.exists() else []
value={'requests':sum(p.name.startswith('request_') for p in files),'pipelines':sum(p.name.startswith('pipeline_') for p in files),'scores':sum(p.name.startswith('teacher_') for p in files),'adapter_check':(o/'ADAPTER_LOAD_VERIFICATION.json').exists(),'policy_seal':(o/'EVALUATION_POLICY_SEAL.json').exists(),'failure':(o/'worker_failure.json').exists(),'complete':(o/'worker_summary.json').exists()}
if (B/'REAL_RESERVATION.json').exists():value['elapsed_minutes']=(time.time()-read(B/'REAL_RESERVATION.json')['started_unix'])/60
if (s/'telemetry.jsonl').exists():
    lines=(s/'telemetry.jsonl').read_text().splitlines()
    if lines:value['headroom_gib']=json.loads(lines[-1])['headroom_gib']
print(json.dumps(value))
