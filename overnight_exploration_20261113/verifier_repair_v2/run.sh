#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
python3 -c 'import datetime; assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc), "Overnight start cutoff"'
set +e
timeout --signal=TERM --kill-after=10s 180s overnight_exploration_20261113/verifier_repair_v2/.venv/bin/python -u overnight_exploration_20261113/verifier_repair_v2/run_cases.py > overnight_exploration_20261113/verifier_repair_v2/fixture.log 2>&1
status=$?
printf '%s\n' "$status" > overnight_exploration_20261113/verifier_repair_v2/fixture.exit_code
exit "$status"
