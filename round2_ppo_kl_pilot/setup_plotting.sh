#!/usr/bin/env bash
# Isolated postprocessing only. Never modifies the training environment.
set -euo pipefail
cd "$(dirname "$0")/.."
test -f round2_ppo_kl_pilot/recovery_seed44.exit_code
export UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
uv=/home/lxy/.local/bin/uv
"$uv" venv --python .venv-round1/bin/python round2_ppo_kl_pilot/.venv-plots
timeout 600 "$uv" pip install --python round2_ppo_kl_pilot/.venv-plots/bin/python matplotlib==3.10.7 --index-url https://pypi.org/simple
"$uv" pip freeze --python round2_ppo_kl_pilot/.venv-plots/bin/python > round2_ppo_kl_pilot/PLOTTING_DEPENDENCIES.txt
