#!/usr/bin/env bash
echo "=== brain tree ==="
find "$HOME/dp-data/raw/brain" -maxdepth 2 -type d | head -20
echo "=== brain file counts (find) ==="
for c in "$HOME"/dp-data/raw/brain/*/; do
  cls=$(basename "$c")
  n=$(find "$c" -maxdepth 1 -type f | wc -l)
  echo "  $cls = $n"
done
echo "=== du ==="
du -sh "$HOME/dp-data/raw"/* 2>/dev/null
echo "=== sample filenames ==="
find "$HOME/dp-data/raw/brain" -type f | head -8
echo "=== counts json ==="
cat "$HOME/dp-data/raw/brain/_counts.json" 2>/dev/null