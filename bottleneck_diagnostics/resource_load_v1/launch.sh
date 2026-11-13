#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
out=bottleneck_diagnostics/resource_load_v1
test ! -e "$out/execution"
test ! -e "$out/launcher.log"
set +e
timeout --signal=TERM --kill-after=20s 610s python3 "$out/controller.py" --execute > "$out/launcher.log" 2>&1
status=$?
set -e
printf '%s\n' "$status" > "$out/launcher.exit_code"
exit "$status"
