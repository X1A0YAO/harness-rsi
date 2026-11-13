#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
test "$#" -eq 1
set -o noclobber
set +e
timeout --signal=TERM --kill-after=10s 600s python3 -u -m bottleneck_diagnostics.backward_scaling_probe_v1.controller --approval-file "$1" > bottleneck_diagnostics/backward_scaling_probe_v1/launcher.log 2>&1
status=$?
printf '%s\n' "$status" > bottleneck_diagnostics/backward_scaling_probe_v1/launcher.exit_code
exit "$status"
