#!/usr/bin/env bash
set -uo pipefail
source /mnt/c/Users/mohan/disease-prediction/scripts/env.sh
cd "$DP_PROJECT/backend"
python -u training/download.py kidney > /mnt/c/Users/mohan/disease-prediction/kidney_dl.log 2>&1
echo "EXIT=$?" >> /mnt/c/Users/mohan/disease-prediction/kidney_dl.log