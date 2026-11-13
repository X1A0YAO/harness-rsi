"""Read-only wake inspection. Never imports model libraries or launches workers."""
import datetime,hashlib,json,os
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent
state=json.loads((B/'STATE.json').read_text())
original=ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/summary.json'
assert hashlib.sha256(original.read_bytes()).hexdigest()==state['original_summary_sha256']
summary=json.loads(original.read_text());assert summary['status']=='STOP_NO_RETRY'
assert state['effective_GPU_allowed'] is False
assert state['consumed']['GPU_probes']==state['consumed']['training_updates']==state['consumed']['GPU_seconds']==0
matches=[];unreadable=[]
names={'worker.py','harness_rsi_4060_smoke.py','harness_rsi_bottleneck_diagnostics.py',
       'harness_rsi_round3_credit.py','harness_rsi_ppo_kl_pilot.py'}
for p in Path('/proc').iterdir():
    if not p.name.isdigit() or int(p.name)==os.getpid():continue
    try:args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
    except (FileNotFoundError,ProcessLookupError):continue
    except PermissionError:unreadable.append(int(p.name));continue
    found=any((x.startswith('bottleneck_diagnostics.') and x.endswith('.worker')) or
              (x.startswith(str(ROOT)) and Path(x).name in names) or
              x.endswith('/optimizer_maps_cpu_v1/analyze.py') or
              x.endswith(('/verifier_semantics_v1/setup.py','/contract_v2/test_journal.py',
                          '/ifeval_metadata_v1/analyze.py','/contract_v1/test_contract.py',
                          '/verifier_repair_v2/setup.py','/verifier_repair_v2/run_cases.py',
                          '/bootstrap_readonly_v1/probe.py','/stage_cache_v1/run_audit.py',
                          '/input_contract_v1/run_preflight.py','/gsm8k_candidate_v1/acquire.py',
                          '/gsm8k_candidate_v1/audit.py','/gsm8k_candidate_v1/analyze_completed.py',
                          '/gsm8k_pilot_cpu_v1/test_runner.py','/gsm8k_pilot_cpu_v1/analyze_completed.py',
                          '/gsm8k_tokenizer_v1/preflight.py','/gsm8k_tokenizer_v1/analyze_completed.py',
                          '/gsm8k_feedback_v2/verify.py','/gsm8k_feedback_v2/analyze_completed.py',
                          '/generation_backend_cpu_v1/verify.py','/generation_backend_cpu_v1/analyze_completed.py',
                          '/pilot_supervision_cpu_v1/verify.py','/pilot_supervision_cpu_v1/fixture_worker.py',
                          '/pilot_supervision_cpu_v1/analyze_completed.py')) or
              x.startswith(str(B/'verifier_semantics_v1/.venv/bin/python')) or
              x.startswith(str(B/'verifier_repair_v2/.venv/bin/python')) for x in args)
    if found:matches.append({'pid':int(p.name),'argv':args})
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
cutoff=datetime.datetime.fromisoformat(state['new_experiment_cutoff'])
result={'observed_at':now.isoformat(),'original_status':summary['status'],
 'completed_paired_seeds':len(summary['completed_seeds']),
 'CPU_map_attempt_exit':int((ROOT/'bottleneck_diagnostics/optimizer_maps_cpu_v1/exit_code').read_text()),
 'matching_live_processes':matches,'unreadable_processes':unreadable,
 'process_inventory_complete':not unreadable,'GPU_allowed':False,
 'allowed_work':'SUMMARY_ONLY_AFTER_CUTOFF' if now>=cutoff else 'OFFLINE_ANALYSIS_AND_PREPARATION_ONLY',
 'no_worker_launch_performed':True,'late_wake_must_not_backfill':True}
print(json.dumps(result,indent=2))
