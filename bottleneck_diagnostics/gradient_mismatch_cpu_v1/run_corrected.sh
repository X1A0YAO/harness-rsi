#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
set +e
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout --signal=TERM --kill-after=10s 300s .venv-round1/bin/python bottleneck_diagnostics/gradient_mismatch_cpu_v1/analyze_corrected.py > bottleneck_diagnostics/gradient_mismatch_cpu_v1/corrected.log 2>&1
status=$?
printf '%s\n' "$status" > bottleneck_diagnostics/gradient_mismatch_cpu_v1/corrected.exit_code
exit "$status"
