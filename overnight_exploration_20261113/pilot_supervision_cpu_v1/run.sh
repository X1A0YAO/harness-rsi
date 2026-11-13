#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
python3 -c 'import datetime; assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc), "Overnight start cutoff"'
set +e
env CUDA_VISIBLE_DEVICES='' timeout --signal=TERM --kill-after=10s 90s python3 -u overnight_exploration_20261113/pilot_supervision_cpu_v1/verify.py > overnight_exploration_20261113/pilot_supervision_cpu_v1/cpu.log 2>&1
status=$?
printf '%s\n' "$status" > overnight_exploration_20261113/pilot_supervision_cpu_v1/exit_code
exit "$status"
