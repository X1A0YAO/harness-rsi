# Exact executed commands and environment

Working directory: D:/Proj/harness-rsi-survey (WSL /mnt/d/Proj/harness-rsi-survey).

```bash
# Original input preserved in attempt_20261112_a/original_input.py
python3 -m py_compile harness_rsi_4060_smoke.py
python3 harness_rsi_4060_smoke.py --self-test
python3 round1_results/attempt_20261112_a/audit_math.py
bash round1_results/attempt_20261112_a/setup.sh
# First uv pip process deliberately terminated after ~26 minutes of slow downloads.
bash round1_results/attempt_20261112_a/setup_retry1.sh
# One bounded source-routing repair; same version pins, torch from official wheel.
# Setup creates .venv-round1 using uv and existing Python 3.10.22.
# Exact commands/pins are in setup*.sh and their logs.
bash round1_results/attempt_20261112_a/launch.sh
python3 round1_results/prepare_download_retry.py
bash round1_results/attempt_20261112_b/launch.sh
```

Executed per-run commands (NOT commands for unstarted arms):

```bash
/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python -u harness_rsi_4060_smoke.py --method outcome --steps 4 --group-size 4 --seed 42 --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --output runs/round1_20261112_b/seed42/outcome_smoke
/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python -u harness_rsi_4060_smoke.py --method scloo --steps 4 --group-size 4 --seed 42 --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --output runs/round1_20261112_b/seed42/scloo_smoke
/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python -u harness_rsi_4060_smoke.py --method outcome --steps 24 --group-size 4 --seed 42 --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --output runs/round1_20261112_b/seed42/outcome_24
/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python -u harness_rsi_4060_smoke.py --method scloo --steps 24 --group-size 4 --seed 42 --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --output runs/round1_20261112_b/seed42/scloo_24
/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python -u harness_rsi_4060_smoke.py --method outcome --steps 48 --group-size 4 --seed 42 --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --output runs/round1_20261112_b/seed42/outcome_48_budget_matched
/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python -u harness_rsi_4060_smoke.py --method outcome --steps 24 --group-size 4 --seed 43 --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --output runs/round1_20261112_b/seed43/outcome_24
/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python -u harness_rsi_4060_smoke.py --method scloo --steps 24 --group-size 4 --seed 43 --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --output runs/round1_20261112_b/seed43/scloo_24
/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python -u harness_rsi_4060_smoke.py --method outcome --steps 48 --group-size 4 --seed 43 --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --output runs/round1_20261112_b/seed43/outcome_48_budget_matched
/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python -u harness_rsi_4060_smoke.py --method outcome --steps 24 --group-size 4 --seed 44 --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --output runs/round1_20261112_b/seed44/outcome_24
/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python -u harness_rsi_4060_smoke.py --method scloo --steps 24 --group-size 4 --seed 44 --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --output runs/round1_20261112_b/seed44/scloo_24
/mnt/d/Proj/harness-rsi-survey/.venv-round1/bin/python -u harness_rsi_4060_smoke.py --method outcome --steps 48 --group-size 4 --seed 44 --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --output runs/round1_20261112_b/seed44/outcome_48_budget_matched
```

The launcher fixes HF_ENDPOINT=https://huggingface.co. The runner sets project-local HF_HOME, disables implicit tokens and telemetry, pins the resolved model revision, downloads the selected files separately, then switches ALL GPU runs offline. Original model retrieval timed out after 1200 seconds; one HTTP repair disables Xet, allows 1800 seconds, and checks SHA256 of every weight shard. The exact commands are preserved in both runner logs, REPAIR.json, verified_weights.json and model_download.json if successful. Do not reuse existing output directories. Per-arm timeout: 900 seconds. Seeds 43/44 are skipped if seed-42 Stage C alone exceeds 900 seconds. No automatic training retry or model fallback is performed.

Generate report: `.venv-round1/bin/python round1_results/attempt_20261112_a/make_report.py`.
Sync authorized text artifacts: `./round1_results/sync_github.ps1` from PowerShell. Virtualenv/cache/adapters excluded. No credentials are included.
