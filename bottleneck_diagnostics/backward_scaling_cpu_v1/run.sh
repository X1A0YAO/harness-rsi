#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
set +e
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout --signal=TERM --kill-after=10s 180s .venv-round1/bin/python bottleneck_diagnostics/backward_scaling_cpu_v1/check_paths.py > bottleneck_diagnostics/backward_scaling_cpu_v1/cpu.log 2>&1
status=$?
printf '%s\n' "$status" > bottleneck_diagnostics/backward_scaling_cpu_v1/exit_code
exit "$status"
