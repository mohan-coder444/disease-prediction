"""
Load the five CNNs and run the router -> specialist pipeline.

Called by the API layer, and usable directly:

    from app.inference import ENGINE
    result = ENGINE.predict(image_bytes)                 # auto-route
    result = ENGINE.predict(image_bytes, organ="chest")  # skip the router

The models include their own Rescaling(1/255) layer, so tensors are fed as
0-255 float32 exactly like the training pipeline does.
"""

from __future__ import annotations

import io
import json
import threading
import time

import numpy as np
from PIL import Image, ImageOps

from . import config


class ModelNotReady(RuntimeError):
    """Raised when a model file has not been trained yet."""


class Engine:
    def __init__(self) -> None:
        self._models: dict[str, object] = {}
        self._lock = threading.Lock()

    # -- model management -------------------------------------------------
    def load(self, name: str):
        import tensorflow as tf

        if name not in config.ALL_MODELS:
            raise KeyError(f"unknown model {name!r}")
        with self._lock:
            if name in self._models:
                return self._models[name]
            path = config.model_path(name)
            if not path.exists():
                raise ModelNotReady(f"model not trained: {name} (expected {path})")
            model = tf.keras.models.load_model(str(path), compile=False)
            self._models[name] = model
            return model

    def unload(self) -> None:
        with self._lock:
            self._models.clear()

    def status(self) -> dict:
        models = {}
        for name in config.ALL_MODELS:
            path = config.model_path(name)
            meta = {
                "name": name,
                "classes": config.label_names(name),
                "input_size": 52 if name == config.ROUTER_MODEL else 224,
                "trained": path.exists(),
                "loaded": name in self._models,
            }
            if path.exists():
                meta["size_mb"] = round(path.stat().st_size / 1e6, 1)
            metrics_file = config.metrics_path(name)
            if metrics_file.exists():
                try:
                    metrics = json.loads(metrics_file.read_text())
                except json.JSONDecodeError:
                    metrics = {}
                for key in ("best_val_accuracy", "test_accuracy", "test_macro_f1"):
                    if key in metrics:
                        meta[key] = metrics[key]
            models[name] = meta
        return {
            "ready": all(m["trained"] for m in models.values()),
            "organs": config.ORGANS,
            "models": models,
        }

    # -- inference --------------------------------------------------------
    @staticmethod
    def _prepare(image: Image.Image, size: int) -> np.ndarray:
        image = ImageOps.exif_transpose(image).convert("RGB")
        w, h = image.size
        if w != h:
            side = max(w, h)
            canvas = Image.new("RGB", (side, side), (0, 0, 0))
            canvas.paste(image, ((side - w) // 2, (side - h) // 2))
            image = canvas
        image = image.resize((size, size), Image.BILINEAR)
        return np.asarray(image, dtype=np.float32)[None, ...]

    def _probabilities(self, name: str, batch: np.ndarray) -> np.ndarray:
        model = self.load(name)
        return np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float32)

    def _class_payload(self, name: str, probs: np.ndarray, top: int) -> list[dict]:
        names = config.label_names(name)
        display = config.DISEASES.get(name, {}).get("display", {})
        order = np.argsort(probs)[::-1][:top]
        return [
            {
                "class": names[i],
                "label": display.get(names[i], names[i]),
                "probability": round(float(probs[i]), 6),
            }
            for i in order
        ]

    def predict(self, image_bytes: bytes, organ: str = "auto", top: int = 5) -> dict:
        if organ not in ("auto", *config.ORGANS):
            raise ValueError(f"organ must be one of auto/{'/'.join(config.ORGANS)}")

        started = time.perf_counter()
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image.load()
        except Exception as exc:  # noqa: BLE001 - surfaced as a 400 by the API
            raise ValueError(f"not a readable image: {exc}") from exc

        routing = None
        organ_ms = 0.0
        chosen = organ

        if organ == "auto":
            t0 = time.perf_counter()
            router_probs = self._probabilities(config.ROUTER_MODEL, self._prepare(image, 52))
            organ_ms = (time.perf_counter() - t0) * 1000
            idx = int(router_probs.argmax())
            chosen = config.ORGANS[idx]
            routing = {
                "organ": chosen,
                "confidence": round(float(router_probs[idx]), 6),
                "probabilities": [
                    {"organ": o, "probability": round(float(router_probs[i]), 6)}
                    for i, o in enumerate(config.ORGANS)
                ],
            }

        specialist = config.ORGAN_META[chosen]["specialist"]
        t0 = time.perf_counter()
        probs = self._probabilities(specialist, self._prepare(image, 224))
        disease_ms = (time.perf_counter() - t0) * 1000

        idx = int(probs.argmax())
        classes = config.label_names(specialist)
        predicted = classes[idx]
        healthy = predicted in config.DISEASES[specialist]["healthy"]

        return {
            "organ": chosen,
            "organ_label": config.ORGAN_META[chosen]["label"],
            "modality": config.ORGAN_META[chosen]["modality"],
            "model": specialist,
            "model_name": config.DISEASES[specialist]["name"],
            "prediction": predicted,
            "prediction_label": config.DISEASES[specialist]["display"].get(predicted, predicted),
            "confidence": round(float(probs[idx]), 6),
            "healthy": healthy,
            "probabilities": self._class_payload(specialist, probs, top),
            "routing": routing,
            "timings_ms": {"router": round(organ_ms, 1), "specialist": round(disease_ms, 1),
                           "total": round((time.perf_counter() - started) * 1000, 1)},
        }


ENGINE = Engine()
