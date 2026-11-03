"""Record completion metadata for a model whose run was interrupted after its
best checkpoint had already been saved."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app import config  # noqa: E402

MODEL = "kidney_disease"

rows = list(csv.DictReader((config.BASE_DIR / "logs" / f"{MODEL}.csv").open()))
best_val = max(float(r["val_accuracy"]) for r in rows)
epochs = len(rows)

import tensorflow as tf  # noqa: E402

model = tf.keras.models.load_model(str(config.model_path(MODEL)), compile=False)

path = config.metrics_path(MODEL)
metrics = json.loads(path.read_text())
metrics["best_val_accuracy"] = round(best_val, 6)
metrics["epochs_run"] = epochs
metrics["params"] = int(model.count_params())
metrics["classes"] = config.label_names(MODEL)
metrics["input_size"] = 224
metrics["note"] = "weights from best checkpoint; run interrupted after epoch %d/15" % epochs
path.write_text(json.dumps(metrics, indent=2))

print(f"{MODEL}: best_val={best_val:.4f} epochs={epochs} params={model.count_params():,}")
