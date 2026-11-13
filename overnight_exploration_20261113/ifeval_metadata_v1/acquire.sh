#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
set +e
timeout --signal=TERM --kill-after=10s 600s python3 -u overnight_exploration_20261113/ifeval_metadata_v1/acquire.py > overnight_exploration_20261113/ifeval_metadata_v1/acquisition.log 2>&1
status=$?
printf '%s\n' "$status" > overnight_exploration_20261113/ifeval_metadata_v1/acquisition.exit_code
exit "$status"
