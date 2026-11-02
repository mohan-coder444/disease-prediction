#!/usr/bin/env bash
# Evaluate every trained model on the held-out test split.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT/backend"

python -u -m training.evaluate "$@" 2>&1 | tee logs/evaluate.log
