#!/usr/bin/env bash
set -euo pipefail
source /mnt/c/Users/mohan/disease-prediction/scripts/env.sh

python - <<'PY'
import tensorflow as tf, time
gpus = tf.config.list_physical_devices("GPU")
print("TF", tf.__version__)
print("GPU:", gpus[0].name if gpus else "NONE")
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)

import numpy as np
# Real matmul workload to confirm the GPU is actually executing.
a = np.random.rand(2048, 2048).astype("float32")
b = np.random.rand(2048, 2048).astype("float32")

t0 = time.time()
for _ in range(5):
    _ = tf.matmul(tf.constant(a), tf.constant(b))
_ = tf.identity(_)
gpu_time = time.time() - t0

with tf.device("/CPU:0"):
    t0 = time.time()
    for _ in range(5):
        _ = tf.matmul(tf.constant(a), tf.constant(b))
    _ = tf.identity(_)
cpu_time = time.time() - t0

print(f"matmul x5  GPU={gpu_time:.3f}s  CPU={cpu_time:.3f}s  speedup={cpu_time/gpu_time:.1f}x")
PY