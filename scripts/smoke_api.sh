#!/usr/bin/env bash
# Quick end-to-end check against a running server on :8000.
set -uo pipefail

BASE="${BASE:-http://localhost:8000}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
IMG="$(find "$HOME/dp-data/raw/brain/glioma" -name '*.jpg' | head -1)"

echo "== forced route (brain) =="
curl -s -F "file=@$IMG" -F "organ=brain" "$BASE/api/predict" | python -c "import json,sys; d=json.load(sys.stdin); print({k:d.get(k) for k in ('id','organ','prediction','confidence','healthy')})"

echo "== auto route =="
code=$(curl -s -o /tmp/auto.json -w '%{http_code}' -F "file=@$IMG" -F "organ=auto" "$BASE/api/predict")
echo "status=$code body=$(cat /tmp/auto.json)"

echo "== history =="
curl -s "$BASE/api/history?limit=3" | python -c "import json,sys; d=json.load(sys.stdin); print('total',d['total'],[i['prediction'] for i in d['items']])"

echo "== stats =="
curl -s "$BASE/api/history/stats"
echo
