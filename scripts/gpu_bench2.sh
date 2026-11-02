#!/usr/bin/env bash
set -euo pipefail
source /mnt/c/Users/mohan/disease-prediction/scripts/env.sh

python - <<'PY'
import tensorflow as tf, time, numpy as np
print("GPU:", tf.config.list_physical_devices("GPU")[0].name)

# Realistic conv workload at the paper's specialist input size (224x224x3)
def bench(device, n=10):
    with tf.device(device):
        x = tf.random.normal([n, 224, 224, 3])
        k = tf.random.normal([32, 3, 3, 3])
        # warmup
        y = tf.nn.conv2d(x, k, strides=2, padding="SAME"); _ = tf.identity(y)
        t0 = time.time()
        for _ in range(5):
            y = tf.nn.conv2d(x, k, strides=2, padding="SAME")
        _ = tf.identity(y)
        return time.time() - t0

g = bench("/GPU:0")
c = bench("/CPU:0")
print(f"conv 224x224x3 x10  GPU={g:.3f}s  CPU={c:.3f}s  speedup={c/g:.1f}x")
print("VERDICT:", "GPU training is viable" if g < c else "GPU NOT faster - training would be CPU-bound")
PY