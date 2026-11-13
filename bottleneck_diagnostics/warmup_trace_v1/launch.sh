#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ "$#" != 1 ]; then echo 'Separate warmup-trace approval required' >&2; exit 2; fi
mkdir bottleneck_diagnostics/warmup_trace_v1/launcher
set +e
timeout --signal=TERM --kill-after=30 600 .venv-round1/bin/python -u bottleneck_diagnostics/warmup_trace_v1/run.py --approval-file "$1" > bottleneck_diagnostics/warmup_trace_v1/launcher/driver.log 2>&1
status=$?
printf '%s\n' "$status" > bottleneck_diagnostics/warmup_trace_v1/launcher/exit_code
exit "$status"
