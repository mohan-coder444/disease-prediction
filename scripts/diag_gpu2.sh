#!/usr/bin/env bash
export PATH="$HOME/.local/bin:$PATH"
export VIRTUAL_ENV="$HOME/.venvs/dp"
export PATH="$VIRTUAL_ENV/bin:$PATH"

SP="$VIRTUAL_ENV/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib:$SP/nvidia/cuda_runtime/lib:$SP/nvidia/cufft/lib:$SP/nvidia/curand/lib:$SP/nvidia/cusolver/lib:$SP/nvidia/cusparse/lib:$SP/nvidia/cuda_cupti/lib:$SP/nvidia/cuda_nvrtc/lib:$SP/nvidia/nccl/lib:$SP/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}"

echo "=== LD_LIBRARY_PATH set ==="
echo "=== testing each lib dlopen ==="
python - <<'PY'
import ctypes, site, os, glob
sp = site.getsitepackages()[0]
for so in sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib", "*.so*"))):
    try:
        ctypes.CDLL(so)
        print("  OK  ", os.path.basename(so))
    except OSError as e:
        print("  FAIL", os.path.basename(so), "->", str(e)[:160])
PY

echo
echo "=== TF GPU check with LD_LIBRARY_PATH ==="
python -c "
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
print('GPUs:', gpus)
" 2>&1 | grep -v -E "oneDNN|cpu_feature|absl::" | tail -20