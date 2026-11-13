#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
out=credit_allocation_diagnostic_v1
test ! -e "$out/analysis.log"
test ! -e "$out/results.json"
set +e
timeout --signal=TERM --kill-after=5s 180s python3 "$out/analyze.py" 2>&1 | tee "$out/analysis.log"
status=${PIPESTATUS[0]}
set -e
printf '%s\n' "$status" > "$out/exit_code"
exit "$status"
