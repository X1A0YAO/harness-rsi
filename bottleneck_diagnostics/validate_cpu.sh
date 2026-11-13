#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test ! -e bottleneck_diagnostics/validation_cpu.log
CUDA_VISIBLE_DEVICES='' .venv-round1/bin/python -u harness_rsi_bottleneck_diagnostics.py --self-test --test-output bottleneck_diagnostics/validation_20261113_a > bottleneck_diagnostics/validation_cpu.log 2>&1
.venv-round1/bin/python -m bottleneck_diagnostics.prepare_contract
.venv-round1/bin/python harness_rsi_bottleneck_diagnostics.py --check-plan
