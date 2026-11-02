#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

echo "=== uv version ==="
uv --version

echo "=== installing python 3.12 (TF does not support 3.14) ==="
uv python install 3.12

echo "=== creating venv ==="
cd /mnt/c/Users/mohan/disease-prediction/backend
uv venv --python 3.12 .venv

echo "=== venv python ==="
./.venv/bin/python --version