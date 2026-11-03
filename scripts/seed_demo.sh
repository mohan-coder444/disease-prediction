#!/usr/bin/env bash
# Seed the history with one real auto-routed prediction per organ.
set -uo pipefail

BASE="${BASE:-http://127.0.0.1:8000}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

echo "== clearing history =="
curl -s -X DELETE "$BASE/api/history"; echo

for organ in brain bone chest kidney; do
  img="$(find "$HOME/dp-data/raw/$organ" -name '*.jpg' 2>/dev/null | head -1)"
  if [ -z "$img" ]; then
    img="$(find "$HOME/dp-data/raw/$organ" -name '*.png' 2>/dev/null | head -1)"
  fi
  echo "== $organ: $img"
  curl -s -F "file=@$img" -F "organ=auto" "$BASE/api/predict" \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); r=d.get("routing") or {}; print({k: d.get(k) for k in ("id","organ","prediction","confidence","healthy")}, "routed", r.get("organ"), r.get("confidence"))'
done

echo "== history =="
curl -s "$BASE/api/history?limit=10" \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print("total", d["total"]); [print(i["organ"], i["prediction"], i["confidence"]) for i in d["items"]]'
