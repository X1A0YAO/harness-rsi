#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
base=bottleneck_diagnostics/resume_seed42_v1
set -o noclobber
set +e
timeout --signal=TERM --kill-after=10s 1800s python3 -u -m bottleneck_diagnostics.resume_seed42_v1.controller > "$base/launcher.log" 2>&1
status=$?
printf '%s\n' "$status" > "$base/launcher.exit_code"
exit "$status"
