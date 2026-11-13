#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
set +e
timeout --signal=TERM --kill-after=10s 180s python3 -u overnight_exploration_20261113/ifeval_metadata_v1/analyze.py > overnight_exploration_20261113/ifeval_metadata_v1/metadata.log 2>&1
status=$?
printf '%s\n' "$status" > overnight_exploration_20261113/ifeval_metadata_v1/exit_code
exit "$status"
