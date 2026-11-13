#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
python3 -c 'import datetime; assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc), "Overnight start cutoff"'
set +e
env USE_TORCH=0 USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout --signal=TERM --kill-after=10s 120s .venv-round1/bin/python -u overnight_exploration_20261113/input_contract_v1/run_preflight.py > overnight_exploration_20261113/input_contract_v1/cpu.log 2>&1
status=$?
printf '%s\n' "$status" > overnight_exploration_20261113/input_contract_v1/exit_code
exit "$status"
