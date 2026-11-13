#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
set +e
timeout --signal=TERM --kill-after=10s 900s bash overnight_exploration_20261113/verifier_repair_v2/full.sh > overnight_exploration_20261113/verifier_repair_v2/full.log 2>&1
status=$?
printf '%s\n' "$status" > overnight_exploration_20261113/verifier_repair_v2/full.exit_code
exit "$status"
