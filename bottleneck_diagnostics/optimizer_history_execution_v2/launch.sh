#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
set +e
timeout --signal=TERM --kill-after=10s 21600s python3 -u -m bottleneck_diagnostics.optimizer_history_execution_v2.controller > bottleneck_diagnostics/optimizer_history_execution_v2/launcher.log 2>&1
status=$?
printf '%s\n' "$status" > bottleneck_diagnostics/optimizer_history_execution_v2/launcher.exit_code
exit "$status"
