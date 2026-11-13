#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
set +e
timeout --signal=TERM --kill-after=10s 60s python3 overnight_exploration_20261113/contract_v1/test_contract.py > overnight_exploration_20261113/contract_v1/cpu.log 2>&1
status=$?
printf '%s\n' "$status" > overnight_exploration_20261113/contract_v1/exit_code
exit "$status"
