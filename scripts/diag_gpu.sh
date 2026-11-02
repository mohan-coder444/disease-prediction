#!/usr/bin/env bash
export PATH="$HOME/.local/bin:$PATH"
export VIRTUAL_ENV="$HOME/.venvs/dp"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export TF_CPP_MIN_LOG_LEVEL=0

echo "=== nvidia pip packages installed ==="
uv pip list 2>/dev/null | grep -i -E "nvidia|cuda|cudnn|nccl" || echo "none"

echo
echo "=== site-packages nvidia dirs ==="
python - <<'PY'
import site, os, glob
for sp in site.getsitepackages():
    nv = os.path.join(sp, "nvidia")
    if os.path.isdir(nv):
        print("nvidia dir:", nv)
        for d in sorted(os.listdir(nv)):
            p = os.path.join(nv, d)
            so = glob.glob(os.path.join(p, "**", "*.so*"), recursive=True)
            if so:
                print(f"  {d}: {len(so)} libs  e.g. {os.path.basename(so[0])}")
            else:
                print(f"  {d}: (no .so found)")
PY

echo
echo "=== full dlopen error ==="
python -c "
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
" 2>&1 | grep -i -E "dlopen|cannot open|cuda|cudnn|libcu" | head -20

echo
echo "=== ldconfig for libcudnn/libcublas ==="
ldconfig -p 2>/dev/null | grep -E "libcudnn|libcublas" | head -5 || echo "not in ldconfig"