#!/usr/bin/env bash
# Train the router, then every specialist. Safe to re-run: models that already
# exist are skipped unless FORCE=1.
#
#   bash scripts/train_all.sh                     # all five
#   bash scripts/train_all.sh brain_tumor         # one model
#   DP_EPOCHS=25 FORCE=1 bash scripts/train_all.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT/backend"

mkdir -p logs models

if [ ! -f "$DP_DATA/splits/router.json" ]; then
  echo "== building split manifests =="
  python -m training.split || exit 1
fi

MODELS="${*:-router brain_tumor bone_fracture pneumonia kidney_disease}"
EPOCHS="${DP_EPOCHS:-20}"
BATCH="${DP_BATCH:-32}"

for model in $MODELS; do
  # A model counts as done only when both the checkpoint and the completion
  # metrics exist; a checkpoint without metrics is from an interrupted run.
  if [ -f "models/$model.h5" ] && [ -f "models/${model}_metrics.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "== $model: already trained (FORCE=1 to retrain) =="
    continue
  fi
  echo "== training $model (epochs=$EPOCHS batch=$BATCH) =="
  python -u -m training.train --model "$model" --epochs "$EPOCHS" --batch-size "$BATCH" \
    2>&1 | tee "logs/$model.log"
  status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ]; then
    echo "!! $model failed with exit $status (see logs/$model.log)"
    exit "$status"
  fi
done

echo "== training complete =="
ls -lh models/*.h5 2>/dev/null
