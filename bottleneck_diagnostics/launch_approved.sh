#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" != 1 ]; then echo "An exact-contract human approval record is required" >&2; exit 2; fi
logdir=bottleneck_diagnostics/execution_bottleneck_v1_seed42_20261113
mkdir "$logdir"
set +e
timeout --signal=TERM --kill-after=30 1800 .venv-round1/bin/python -u harness_rsi_bottleneck_diagnostics.py --approval-file "$1" > "$logdir/driver.log" 2>&1
status=$?
printf '%s\n' "$status" > "$logdir/exit_code"
exit "$status"
