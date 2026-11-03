#!/usr/bin/env bash
# One-off quality pass for the weakest specialist (kidney CT), run via the
# Windows scheduled task so an editor restart cannot kill it.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT/backend"
mkdir -p logs models

rm -f models/kidney_disease.h5 models/kidney_disease_metrics.json models/kidney_disease_confusion.png

python -u -m training.train --model kidney_disease --epochs 18 --lr 3e-4 --batch-size 32 \
  > logs/kidney_retrain.log 2>&1
