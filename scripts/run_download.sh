#!/usr/bin/env bash
set -euo pipefail
source /mnt/c/Users/mohan/disease-prediction/scripts/env.sh
cd "$DP_PROJECT/backend"
python training/download.py "$@"