#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
python3 round3_credit_assignment/finalize_metadata.py > round3_credit_assignment/finalization.log
round2_ppo_kl_pilot/.venv-plots/bin/python round3_credit_assignment/analyze_learning.py > round3_credit_assignment/analysis.log 2>&1
