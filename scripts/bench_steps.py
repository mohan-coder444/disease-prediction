import time
import numpy as np
import tensorflow as tf

print("TF", tf.__version__)
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

from app.architectures import build_model
from app import config
from training.data import load_manifest, make_dataset

print("\n-- synthetic step benchmark --")
for name in ("brain_tumor", "bone_fracture"):
    model = build_model(name)
    x = np.random.rand(32, 224, 224, 3).astype("float32") * 255
    y = np.random.randint(0, len(config.label_names(name)), size=(32,))
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(32).repeat()
    model.fit(ds, epochs=1, steps_per_epoch=1, verbose=0)  # warmup
    t0 = time.time()
    model.fit(ds, epochs=1, steps_per_epoch=5, verbose=0)
    print(f"{name}: {(time.time()-t0)/5:.3f} s/step (synthetic, GPU)")

print("\n-- real data throughput --")
splits = load_manifest("brain_tumor")
ds = make_dataset(splits["train"], 224, 32, training=True)
it = iter(ds)
t0 = time.time()
for _ in range(5):
    batch, labels = next(it)
print(f"data only: {(time.time()-t0)/5:.3f} s/batch")
print("batch", batch.shape, float(batch.numpy().min()), float(batch.numpy().max()))
