#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export VIRTUAL_ENV="$HOME/.venvs/dp"
export PATH="$VIRTUAL_ENV/bin:$PATH"

python - <<'PY'
import tensorflow as tf, sys
print("python", sys.version.split()[0])
print("TF", tf.__version__)
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print("memory_growth set OK")
    except Exception as e:
        print("mem growth err", e)
for m in ("numpy","cv2","PIL","pandas","sklearn","fastapi","uvicorn","sqlalchemy","pydantic","huggingface_hub","pyarrow","matplotlib"):
    try:
        mod = __import__(m)
        print(f"  {m}: {getattr(mod,'__version__','ok')}")
    except Exception as e:
        print(f"  {m}: MISSING ({e})")
PY