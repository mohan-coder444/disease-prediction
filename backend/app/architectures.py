"""
CNN architectures, built from scratch exactly as the paper describes.

Paper Section 3.2 (Router Network Design):
    "Router's convolution and pooling layers recognize the mentioned above
     global features, while the output of the router, which includes a softmax
     layer, indicates the probability of being one of the four organ classes."
    -> lightweight, low resolution (52x52 per Section 3.6 / 4.4)

Paper Section 3.3 (Specialist Network Design):
    conv + pooling for feature extraction, dense + softmax output.
    Higher resolution because pathology is fine-grained (hairline fracture,
    lung opacity, kidney stone). Brain tumour net is described as "relatively
    more complicated" than the router, so it gets an extra conv block.

Training setup shared by all five nets (Section 3.4 / 3.8):
    Adam optimizer, sparse categorical cross-entropy, ReLU in hidden layers,
    softmax at the output, dropout between dense layers.

No transfer learning, no pretrained weights -- trained from scratch as agreed.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .config import ROUTER_INPUT


def _block(filters: int, kernel: int = 3) -> layers.Layer:
    """conv -> relu -> conv -> relu -> maxpool -> BN, the repeated paper motif."""
    return keras.Sequential(
        [
            layers.Conv2D(filters, kernel, activation="relu", padding="same"),
            layers.Conv2D(filters, kernel, activation="relu", padding="same"),
            layers.MaxPooling2D(2),
            layers.BatchNormalization(),
        ],
        name=f"block_{filters}",
    )


def _head(n_classes: int, dense_units: int, dropout: float) -> keras.Sequential:
    """
    global-pool -> dense -> dropout -> dense(softmax), per Section 3.3.

    Global average pooling replaces flatten. The paper describes a dense head
    but does not pin the feature count; flattening 14x14x256 gives a 50k-wide
    vector and a 25M-parameter first dense layer, which collapsed to chance on
    this dataset size. Pooling keeps the same conv/dense/softmax structure at
    ~1/50th the parameters and trains stably from scratch.
    """
    return keras.Sequential(
        [
            layers.GlobalAveragePooling2D(name="pool"),
            layers.Dense(dense_units, activation="relu", name="fc1"),
            layers.Dropout(dropout, name="dropout"),
            layers.Dense(n_classes, activation="softmax", name="output"),
        ]
    )


def build_router_cnn(n_classes: int = 4, input_size: int = ROUTER_INPUT) -> keras.Model:
    """
    Lightweight organ router. Deliberately small: organ identity is a global
    shape cue (skull outline, thorax form, skeleton, abdominal CT slice) that
    survives low resolution.
    """
    model = keras.Sequential(
        [
            keras.Input(shape=(input_size, input_size, 3), name="input"),
            layers.Rescaling(1.0 / 255, name="rescale"),
            _block(16),
            _block(32),
            _block(64),
            keras.layers.Dropout(0.3, name="dropout_conv"),
            _head(n_classes, dense_units=128, dropout=0.5),
        ],
        name="all_in_one_router",
    )
    return _compile(model)


def build_specialist_cnn(n_classes: int, depth: str = "standard") -> keras.Model:
    """
    Specialist disease classifier at 224x224.

    `depth="deep"` is used for the brain tumour net, which the paper calls out
    as needing more sophisticated feature extraction to separate glioma from
    meningioma from pituitary on shape/contour/texture (Section 3.3).
    """
    if depth == "deep":
        filters = [32, 64, 128, 256]
        dense_units = 512
        dropout = 0.5
    else:
        filters = [32, 64, 128]
        dense_units = 256
        dropout = 0.4

    layers_list = [keras.Input(shape=(224, 224, 3), name="input")]
    layers_list.append(layers.Rescaling(1.0 / 255, name="rescale"))
    for f in filters:
        layers_list.append(_block(f))
    layers_list.append(keras.layers.Dropout(0.3, name="dropout_conv"))
    layers_list.append(_head(n_classes, dense_units, dropout))

    model = keras.Sequential(layers_list, name="specialist_cnn")
    return _compile(model)


def _compile(model: keras.Model) -> keras.Model:
    """Adam + sparse categorical cross-entropy, per Section 3.4."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# Registry so train.py and inference both build the exact same graph.
BUILDERS = {
    "router": lambda: build_router_cnn(n_classes=4),
    "brain_tumor": lambda: build_specialist_cnn(4, depth="deep"),
    "bone_fracture": lambda: build_specialist_cnn(2, depth="deep"),
    "pneumonia": lambda: build_specialist_cnn(2),
    "kidney_disease": lambda: build_specialist_cnn(4, depth="deep"),
}

INPUT_SIZE = {
    "router": ROUTER_INPUT,
    "brain_tumor": 224,
    "bone_fracture": 224,
    "pneumonia": 224,
    "kidney_disease": 224,
}


def build_model(name: str) -> keras.Model:
    if name not in BUILDERS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(BUILDERS)}")
    return BUILDERS[name]()