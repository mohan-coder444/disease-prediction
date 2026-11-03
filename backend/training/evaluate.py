"""
Evaluate trained models on the held-out test split.

    python -m training.evaluate                 # every model that exists
    python -m training.evaluate --model router

Writes test accuracy, per-class precision/recall/F1 and the confusion matrix
into ``models/<name>_metrics.json`` and a PNG next to the model.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from app import config  # noqa: E402
from app.architectures import INPUT_SIZE  # noqa: E402
from .data import load_manifest, make_dataset  # noqa: E402


def _load_model(name: str):
    import tensorflow as tf

    path = config.model_path(name)
    if not path.exists():
        raise FileNotFoundError(f"no trained model at {path}")
    return tf.keras.models.load_model(str(path), compile=False)


def evaluate_model(name: str) -> dict:
    import tensorflow as tf

    model = _load_model(name)
    splits = load_manifest(name)
    names = config.label_names(name)
    records = splits["test"]
    if not records:
        raise ValueError(f"{name}: empty test split -- run training.split")

    ds = make_dataset(records, INPUT_SIZE[name], batch_size=32, training=False)
    probs = model.predict(ds, verbose=0)
    y_true = np.array([y for _, y in records])
    y_pred = probs.argmax(axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true, y_pred, labels=list(range(len(names))), target_names=names,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names)))).tolist()

    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 2, 1.4 * len(names) + 1.6))
    im = ax.imshow(np.array(cm), cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{name} — test accuracy {acc:.3f}")
    for i, row in enumerate(cm):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > (max(map(max, cm)) / 2) else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    png = config.MODEL_DIR / f"{name}_confusion.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)

    payload = {
        "classes": config.label_names(name),
        "input_size": INPUT_SIZE[name],
        "test_accuracy": round(acc, 6),
        "test_macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "test_weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "test_samples": int(len(y_true)),
        "per_class": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 6),
                "recall": round(float(report[cls]["recall"]), 6),
                "f1": round(float(report[cls]["f1-score"]), 6),
                "support": int(report[cls]["support"]),
            }
            for cls in names
        },
        "confusion_matrix": cm,
        "confusion_png": png.name,
    }

    metrics_file = config.metrics_path(name)
    existing = {}
    if metrics_file.exists():
        try:
            existing = json.loads(metrics_file.read_text())
        except json.JSONDecodeError:
            existing = {}
    existing.update(payload)
    metrics_file.write_text(json.dumps(existing, indent=2))

    print(f"\n=== {name} ===")
    print(f"test accuracy : {acc:.4f}  (macro F1 {payload['test_macro_f1']:.4f}, n={len(y_true)})")
    print(classification_report(y_true, y_pred, labels=list(range(len(names))),
                                target_names=names, zero_division=0))
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate trained models on the test split")
    ap.add_argument("--model", choices=config.ALL_MODELS, default=None)
    args = ap.parse_args()

    if args.model:
        evaluate_model(args.model)
        return

    evaluated = []
    for name in config.ALL_MODELS:
        if not config.model_path(name).exists():
            print(f"[{name}] skipped (not trained)")
            continue
        evaluate_model(name)
        evaluated.append(name)
    print(f"\nevaluated: {evaluated or 'none'}")


if __name__ == "__main__":
    main()
