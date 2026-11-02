#!/usr/bin/env bash
echo "=== class counts on disk ==="
for d in "$HOME"/dp-data/raw/*/; do
  [ -d "$d" ] || continue
  organ=$(basename "$d")
  total=0
  line=""
  for c in "$d"*/; do
    [ -d "$c" ] || continue
    cls=$(basename "$c")
    n=$(ls -1 "$c" 2>/dev/null | wc -l)
    line="$line  $cls=$n"
    total=$((total + n))
  done
  echo "$organ: TOTAL=$total"
  echo "$line"
done
echo "=== disk ==="
df -h "$HOME" | tail -1