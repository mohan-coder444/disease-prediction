#!/usr/bin/env bash
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export VIRTUAL_ENV="$HOME/.venvs/dp"
export PATH="$VIRTUAL_ENV/bin:$PATH"

echo "=== tensorflow + cuda ==="
uv pip install "tensorflow[and-cuda]" 2>&1
echo "TF_EXIT=$?"

echo "=== rest of stack ==="
uv pip install "numpy<2.2" opencv-python-headless pillow pandas scikit-learn \
  matplotlib fastapi "uvicorn[standard]" python-multipart sqlalchemy pydantic \
  huggingface_hub pyarrow 2>&1
echo "REST_EXIT=$?"

echo "=== DONE ==="
date