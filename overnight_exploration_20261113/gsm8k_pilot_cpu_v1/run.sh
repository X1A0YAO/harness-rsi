#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
python3 -c 'import datetime; assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc), "Overnight start cutoff"'
set +e
timeout --signal=TERM --kill-after=10s 120s python3 -u overnight_exploration_20261113/gsm8k_pilot_cpu_v1/test_runner.py > overnight_exploration_20261113/gsm8k_pilot_cpu_v1/cpu.log 2>&1
status=$?
printf '%s\n' "$status" > overnight_exploration_20261113/gsm8k_pilot_cpu_v1/exit_code
exit "$status"
