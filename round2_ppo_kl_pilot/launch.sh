#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi-survey
test ! -e round2_ppo_kl_pilot/driver.log
set +e
timeout 10800 .venv-round1/bin/python -u harness_rsi_ppo_kl_pilot.py > round2_ppo_kl_pilot/driver.log 2>&1
status=$?
printf '%s\n' "$status" > round2_ppo_kl_pilot/driver.exit_code
exit "$status"
