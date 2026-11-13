#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ "$#" != 1 ]; then echo 'Separate load-only approval record required' >&2; exit 2; fi
logdir=bottleneck_diagnostics/load_diagnostic_v1/launcher
mkdir "$logdir"
set +e
timeout --signal=TERM --kill-after=30 900 .venv-round1/bin/python -u bottleneck_diagnostics/load_diagnostic_v1/run_load_probe.py --approval-file "$1" > "$logdir/driver.log" 2>&1
status=$?
printf '%s\n' "$status" > "$logdir/exit_code"
exit "$status"
