#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi
python3 paper/review_evidence.py > paper/review_evidence.log
python3 sync/prepare_publication.py
