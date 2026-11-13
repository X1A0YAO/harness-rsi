#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
set +e
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout --signal=TERM --kill-after=10s 180s round2_ppo_kl_pilot/.venv-plots/bin/python bottleneck_diagnostics/credit_geometry_proxy_cpu_v1/analyze.py > bottleneck_diagnostics/credit_geometry_proxy_cpu_v1/cpu.log 2>&1
status=$?
printf '%s\n' "$status" > bottleneck_diagnostics/credit_geometry_proxy_cpu_v1/exit_code
exit "$status"
