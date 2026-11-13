#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for seed in 42 43 44; do
  test ! -e "round3_credit_assignment/driver_seed${seed}.log"
  if [ "$seed" != 42 ]; then
    python3 -c 'import json; assert json.load(open("round3_credit_assignment/SEED42_GATE.json"))["additional_seeds_allowed"]' || break
  fi
  set +e
  timeout 5400 .venv-round1/bin/python -u harness_rsi_round3_credit.py --seed "$seed" > "round3_credit_assignment/driver_seed${seed}.log" 2>&1
  status=$?
  printf '%s\n' "$status" > "round3_credit_assignment/driver_seed${seed}.exit_code"
  set -e
  if [ "$status" != 0 ]; then exit "$status"; fi
done
