#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
python3 round3_credit_assignment/preserve_history.py after > round3_credit_assignment/history_after.log 2>&1
round2_ppo_kl_pilot/.venv-plots/bin/python round3_credit_assignment/analyze_learning.py > round3_credit_assignment/analysis.log 2>&1
