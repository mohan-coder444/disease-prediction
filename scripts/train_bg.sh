#!/usr/bin/env bash
# Launch the full training run detached from the calling shell (setsid), so an
# editor/server restart cannot kill a multi-hour GPU job.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs backend/logs

# Drop the partial checkpoints from interrupted runs so nothing is skipped.
rm -f backend/models/router.h5 backend/models/router_metrics.json
rm -f backend/models/brain_tumor.h5 backend/models/brain_tumor_metrics.json

setsid nohup env FORCE=1 DP_EPOCHS="${DP_EPOCHS:-20}" \
  bash "$ROOT/scripts/train_all.sh" > "$ROOT/logs/train_all.out" 2>&1 < /dev/null &

echo "$!" > "$ROOT/logs/train_all.pid"
echo "training started detached (pid $!), log: logs/train_all.out"
