#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

# Venv lives in the WSL ext4 filesystem, NOT /mnt/c.
# TensorFlow's import + graph execution are dramatically faster on ext4 than
# on the Windows drvfs mount, which matters for multi-hour training runs.
VENV="$HOME/.venvs/dp"
echo "=== creating venv at $VENV ==="
uv venv --python 3.12 "$VENV"

export VIRTUAL_ENV="$VENV"
export PATH="$VENV/bin:$PATH"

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
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)
if gpus:
    print("CUDA:", tf.sysconfig.get_build_info())
PY