#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv-round1/bin/python -m bottleneck_diagnostics.record_package
