#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
set +e
timeout 30s python3 credit_validity_boundary_v1/check.py > credit_validity_boundary_v1/cpu.log 2>&1
status=$?
printf '%s\n' "$status" > credit_validity_boundary_v1/exit_code
exit "$status"
