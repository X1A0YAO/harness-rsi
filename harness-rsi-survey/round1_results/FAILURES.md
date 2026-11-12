# Failures, blockers and limitations

1. Initial attempt stopped because the script was absent in the task directory. User subsequently supplied it in D:/Proj; exact copy was made into the task directory. Prior environment.json/environment_checks.log are preserved and describe the earlier, not current, state.
2. Windows python alias returned exit 9009. Used the existing WSL2 Ubuntu and existing uv-managed Python 3.10.22; no driver/WSL/system-Python changes.
3. A preliminary GitHub ref query was reset by the remote network endpoint. Final sync status is determined by SYNC_RECEIPT.json and final response, not assumed from this query.
4. Original official-cu128-index dependency download was intentionally stopped after ~26 minutes of slow but continuing progress (no install exception had occurred). One bounded repair retained all version pins, kept the official torch wheel, and routed NVIDIA dependencies via PyPI. Its torch/dependency command has a 1200-second timeout and remaining-package install a 600-second timeout. Logs: setup.log, setup_retry1.log, dependency_diagnosis.json. No further install retry is authorized by this execution plan.
5. Original fixed-revision model download timed out after 1200 seconds before any GPU arm. One bounded model-retrieval repair disables Xet, uses HTTP resume, retains the same revision, allows 1800 seconds and verifies each weight shard's SHA256. No model change or extra training arm is allowed. See attempt_20261112_b/REPAIR.json.

Performance regressions (not process crashes):
- seed 43 / outcome_24: 0.0625 -> 0.0.
- seed 43 / scloo_24: 0.0625 -> 0.0.
- seed 43 / outcome_48_budget_matched: 0.0625 -> 0.0.
- seed 44 / outcome_24: 0.0625 -> -0.175.

Full traceback (attempt_20261112_a):
```text
Traceback (most recent call last):
  File "/mnt/d/Proj/harness-rsi-survey/round1_results/attempt_20261112_a/run_pilot.py", line 106, in <module>
    subprocess.run(download_command, timeout=1200, check=True)
  File "/home/lxy/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/lib/python3.10/subprocess.py", line 505, in run
    stdout, stderr = process.communicate(input, timeout=timeout)
  File "/home/lxy/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/lib/python3.10/subprocess.py", line 1154, in communicate
    stdout, stderr = self._communicate(input, endtime, timeout)
  File "/home/lxy/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/lib/python3.10/subprocess.py", line 2047, in _communicate
    self.wait(timeout=self._remaining_time(endtime))
  File "/home/lxy/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/lib/python3.10/subprocess.py", line 1209, in wait
    return self._wait(timeout=timeout)
  File "/home/lxy/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/lib/python3.10/subprocess.py", line 1951, in _wait
    raise TimeoutExpired(self.args, timeout)
subprocess.TimeoutExpired: Command '['/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python', '-u', '-c', "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B', revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e', token=False, allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.jinja'], max_workers=4)"]' timed out after 1199.999981372 seconds

```
All 11 prescribed GPU runs passed; no OOM fix, model fallback, training retry or failed seed was omitted.

Warnings are preserved verbatim in per-run logs. See REPORT.md for scope, initialization saturation, zero-variance groups, timing and inference limits. No fabricated CPU fallback metrics.
