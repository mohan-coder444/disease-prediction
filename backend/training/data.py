"""
Manifest -> tf.data pipeline.

Manifests are written by ``training/split.py`` and live in ``~/dp-data/splits``.
Every label is resolved through ``config.label_index`` so the softmax position
always matches ``config.DISEASES[...]["classes"]`` (the paper's order), never
the alphabetical order of folder names.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from app import config

AUTOTUNE = tf.data.AUTOTUNE
ROUTER_EVAL_PER_ORGAN = int(os.environ.get("DP_ROUTER_EVAL_PER_ORGAN", "400"))


def _read_manifest(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"missing split manifest {path}. Run: python -m training.split"
        )
    return json.loads(path.read_text())


def load_manifest(model_name: str) -> dict[str, list[tuple[str, int]]]:
    """
    Return {"train": [(path, label)], "val": [...], "test": [...]}.

    Specialists read their organ manifest (class -> split -> paths). The router
    reads ``router.json`` for its training pool (train-only, balanced) and
    derives validation/test from the organs' val/test splits -- never from
    train, otherwise the router would be scored on images it memorised.
    """
    splits: dict[str, list[tuple[str, int]]] = {"train": [], "val": [], "test": []}

    if model_name == config.ROUTER_MODEL:
        router = _read_manifest(config.SPLIT_DIR / "router.json")
        for organ in config.ORGANS:
            idx = config.label_index(config.ROUTER_MODEL, organ)
            splits["train"].extend((p, idx) for p in router.get(organ, []))

        for organ in config.ORGANS:
            idx = config.label_index(config.ROUTER_MODEL, organ)
            man = _read_manifest(config.SPLIT_DIR / f"{organ}.json")
            for split, bucket in (("val", "val"), ("test", "test")):
                pool: list[str] = []
                for classes in man.values():
                    pool.extend(classes.get(bucket, []))
                pool.sort()
                step = max(1, len(pool) // ROUTER_EVAL_PER_ORGAN)
                splits[split].extend((p, idx) for p in pool[::step][:ROUTER_EVAL_PER_ORGAN])
        return splits

    if model_name not in config.DISEASES:
        raise KeyError(f"unknown model {model_name!r}; known: {config.ALL_MODELS}")

    organ = config.DISEASES[model_name]["organ"]
    man = _read_manifest(config.SPLIT_DIR / f"{organ}.json")
    for class_name, buckets in man.items():
        idx = config.label_index(model_name, class_name)
        for split in ("train", "val", "test"):
            splits[split].extend((p, idx) for p in buckets.get(split, []))
    return splits


def _augmenter(light: bool = False) -> keras.Sequential:
    if light:
        # Micro-fractures vanish under rotation/zoom; flip and mild contrast only.
        return keras.Sequential(
            [
                layers.RandomFlip("horizontal"),
                layers.RandomContrast(0.05),
            ],
            name="augment_light",
        )
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10),
        ],
        name="augment",
    )


def make_dataset(
    records: list[tuple[str, int]],
    input_size: int,
    batch_size: int = 32,
    training: bool = False,
    shuffle_buffer: int = 2048,
    seed: int = 1337,
    light_aug: bool = False,
) -> tf.data.Dataset:
    """Decode JPEGs at ``input_size``; augment only for training batches."""
    if not records:
        raise ValueError("empty record list -- check the split manifests")

    paths = [p for p, _ in records]
    labels = [y for _, y in records]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(min(len(records), shuffle_buffer), seed=seed, reshuffle_each_iteration=True)
    ds = ds.repeat() if training else ds

    augment = _augmenter(light_aug)

    def load(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image = tf.image.convert_image_dtype(image, tf.float32)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (input_size, input_size), method="bilinear")
        image = tf.clip_by_value(image * 255.0, 0.0, 255.0)
        return image, label

    def augment_fn(image, label):
        return augment(image, training=True), label

    ds = ds.map(load, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(augment_fn, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=training)
    return ds.prefetch(AUTOTUNE)


def class_counts(records: list[tuple[str, int]], n_classes: int) -> dict[int, int]:
    counts = {i: 0 for i in range(n_classes)}
    for _, y in records:
        counts[int(y)] += 1
    return counts


def balanced_class_weights(records: list[tuple[str, int]], n_classes: int) -> dict[int, float]:
    """Inverse-frequency weights, normalised around 1.0 (chest is 2.7:1)."""
    counts = class_counts(records, n_classes)
    total = sum(counts.values())
    present = {c: n for c, n in counts.items() if n > 0}
    if not present:
        return {}
    mean = total / len(present)
    return {c: round(mean / n, 4) for c, n in present.items()}


def describe(name: str, splits: dict[str, list[tuple[str, int]]]) -> str:
    lines = [f"[{name}] classes={config.label_names(name)}"]
    for split in ("train", "val", "test"):
        counts = class_counts(splits[split], len(config.label_names(name)))
        lines.append(f"  {split:5s} {len(splits[split]):6d}  {counts}")
    return "\n".join(lines)
