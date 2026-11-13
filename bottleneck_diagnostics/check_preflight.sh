#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash -n bottleneck_diagnostics/launch_approved.sh
bash -n bottleneck_diagnostics/validate_cpu.sh
.venv-round1/bin/python -m bottleneck_diagnostics.check_preflight
