"""
Train one of the five CNNs from scratch.

    python -m training.train --model router --epochs 15
    python -m training.train --model brain_tumor --epochs 25 --batch-size 32

Artefacts (paths from config):
    models/<name>.h5              best checkpoint by validation accuracy
    models/<name>_history.json    per-epoch loss/accuracy + run metadata
    logs/<name>.csv               CSVLogger output
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone

import tensorflow as tf
from tensorflow import keras

from app import config
from app.architectures import INPUT_SIZE, build_model
from .data import balanced_class_weights, describe, load_manifest, make_dataset


def _configure_gpu() -> str:
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return "cpu"
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass
    return gpus[0].name


def train_model(
    name: str,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    limit: int | None = None,
) -> dict:
    if name not in config.ALL_MODELS:
        raise KeyError(f"unknown model {name!r}; known: {config.ALL_MODELS}")

    keras.utils.set_random_seed(1337)
    device = _configure_gpu()
    print(f"[{name}] training on {device}")

    splits = load_manifest(name)
    if limit:
        splits = {k: v[:limit] for k, v in splits.items()}
    print(describe(name, splits))

    n_classes = len(config.label_names(name))
    input_size = INPUT_SIZE[name]
    light_aug = name == "bone_fracture"
    train_ds = make_dataset(splits["train"], input_size, batch_size, training=True,
                            light_aug=light_aug)
    val_ds = make_dataset(splits["val"], input_size, batch_size, training=False)

    model = build_model(name)
    model.optimizer.learning_rate.assign(learning_rate)
    model.summary(print_fn=lambda line: print("  " + line))

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = config.BASE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(config.model_path(name)),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=6, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.CSVLogger(str(log_dir / f"{name}.csv")),
        keras.callbacks.TerminateOnNaN(),
    ]

    weights = balanced_class_weights(splits["train"], n_classes)
    print(f"[{name}] class weights: {weights}")

    started = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        steps_per_epoch=max(1, len(splits["train"]) // batch_size),
        class_weight=weights,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed = time.time() - started

    best = max(history.history.get("val_accuracy", [0.0]))
    payload = {
        "model": name,
        "device": device,
        "classes": config.label_names(name),
        "input_size": input_size,
        "epochs_requested": epochs,
        "epochs_run": len(history.history.get("loss", [])),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "params": int(model.count_params()),
        "class_weights": weights,
        "dataset": {k: len(v) for k, v in splits.items()},
        "best_val_accuracy": round(float(best), 6),
        "final_val_accuracy": round(float(history.history["val_accuracy"][-1]), 6),
        "final_val_loss": round(float(history.history["val_loss"][-1]), 6),
        "train_seconds": round(elapsed, 1),
        "history": {k: [round(float(x), 6) for x in v] for k, v in history.history.items()},
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    metrics_file = config.metrics_path(name)
    existing = {}
    if metrics_file.exists():
        try:
            existing = json.loads(metrics_file.read_text())
        except json.JSONDecodeError:
            existing = {}
    existing.update(payload)  # keep test metrics from evaluate.py
    metrics_file.write_text(json.dumps(existing, indent=2))

    print(
        f"[{name}] done in {elapsed/60:.1f} min | best val_acc={best:.4f} | "
        f"saved {config.model_path(name)}"
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Train one disease-prediction CNN from scratch")
    ap.add_argument("--model", required=True, choices=config.ALL_MODELS)
    ap.add_argument("--epochs", type=int, default=int(os.environ.get("DP_EPOCHS", "20")))
    ap.add_argument("--batch-size", type=int, default=int(os.environ.get("DP_BATCH", "32")))
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: cap records per split")
    args = ap.parse_args()

    train_model(args.model, args.epochs, args.batch_size, args.lr, args.limit)


if __name__ == "__main__":
    main()
