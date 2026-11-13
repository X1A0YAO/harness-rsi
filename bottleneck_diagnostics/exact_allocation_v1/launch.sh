#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir bottleneck_diagnostics/exact_allocation_v1/launcher
set +e
timeout --signal=TERM --kill-after=30 600 .venv-round1/bin/python -u bottleneck_diagnostics/exact_allocation_v1/run.py > bottleneck_diagnostics/exact_allocation_v1/launcher/driver.log 2>&1
status=$?
printf '%s\n' "$status" > bottleneck_diagnostics/exact_allocation_v1/launcher/exit_code
exit "$status"
