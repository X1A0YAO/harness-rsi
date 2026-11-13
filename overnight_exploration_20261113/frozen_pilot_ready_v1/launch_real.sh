#!/usr/bin/env bash
# Prepared source only. Default approval is false; overnight GPU authority is zero.
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
set -o noclobber
exec timeout --signal=TERM --kill-after=10s 1800s python3 -u overnight_exploration_20261113/frozen_pilot_ready_v1/launch.py "$@"
