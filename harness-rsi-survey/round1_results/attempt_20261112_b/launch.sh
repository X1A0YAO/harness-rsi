#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi-survey
test ! -e round1_results/attempt_20261112_b/runner.log
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=https://huggingface.co
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
set +e
.venv-round1/bin/python -u round1_results/attempt_20261112_b/run_pilot.py 2>&1 | tee round1_results/attempt_20261112_b/runner.log
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > round1_results/attempt_20261112_b/runner.exit_code
exit "$status"
