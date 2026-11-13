#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
python3 -c 'import datetime; assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc), "Overnight start cutoff"'
set +e
timeout --signal=TERM --kill-after=10s 100s python3 -u overnight_exploration_20261113/gsm8k_candidate_v1/acquire.py > overnight_exploration_20261113/gsm8k_candidate_v1/acquire.log 2>&1
status=$?
printf '%s\n' "$status" > overnight_exploration_20261113/gsm8k_candidate_v1/acquire_exit_code
if [ "$status" -ne 0 ]; then exit "$status"; fi
timeout --signal=TERM --kill-after=10s 60s python3 -u overnight_exploration_20261113/gsm8k_candidate_v1/audit.py > overnight_exploration_20261113/gsm8k_candidate_v1/cpu.log 2>&1
status=$?
printf '%s\n' "$status" > overnight_exploration_20261113/gsm8k_candidate_v1/exit_code
exit "$status"
