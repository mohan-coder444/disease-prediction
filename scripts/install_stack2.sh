#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export VIRTUAL_ENV="$HOME/.venvs/dp"
export PATH="$VIRTUAL_ENV/bin:$PATH"

echo "=== installing tensorflow with CUDA wheels ==="
uv pip install "tensorflow[and-cuda]"

echo "=== installing rest of stack ==="
uv pip install \
  "numpy<2.2" \
  opencv-python-headless \
  pillow \
  pandas \
  scikit-learn \
  matplotlib \
  fastapi \
  "uvicorn[standard]" \
  python-multipart \
  sqlalchemy \
  pydantic \
  huggingface_hub \
  pyarrow

echo "=== verifying ==="
python - <<'PY'
import tensorflow as tf
print("TF", tf.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))
PY