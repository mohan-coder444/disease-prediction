"""Inference-pipeline tests that need no trained weights."""

import io
from unittest.mock import patch

import numpy as np
from PIL import Image

from app import config
from app.inference import ENGINE


def _jpeg(width=120, height=80, color=(90, 120, 150)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, "JPEG")
    return buf.getvalue()


def test_prepare_pads_to_square_and_scales():
    image = Image.new("RGB", (100, 50), (255, 0, 0))
    batch = ENGINE._prepare(image, 224)
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32
    assert 0.0 <= batch.min() and batch.max() <= 255.0
    # padded with black on the top/bottom, so the corner is dark
    assert batch[0, 0, 0].max() < 10


def test_unknown_organ_rejected():
    try:
        ENGINE.predict(_jpeg(), organ="liver")
    except ValueError as exc:
        assert "organ" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_status_covers_every_model_in_canonical_order():
    status = ENGINE.status()
    assert set(status["models"]) == set(config.ALL_MODELS)
    assert status["models"]["router"]["classes"] == config.ORGANS
    assert status["models"]["brain_tumor"]["classes"] == [
        "glioma", "meningioma", "pituitary", "notumor",
    ]
    assert status["models"]["brain_tumor"]["input_size"] == 224
    assert status["models"]["router"]["input_size"] == 52


def test_class_payload_is_descending_and_uses_display_names():
    probs = np.array([0.05, 0.10, 0.70, 0.15], dtype=np.float32)
    payload = ENGINE._class_payload("brain_tumor", probs, top=4)
    assert [p["class"] for p in payload] == ["pituitary", "notumor", "meningioma", "glioma"]
    assert payload[0]["label"] == "Pituitary Tumour"
    assert abs(sum(p["probability"] for p in payload) - 1.0) < 1e-6


def test_auto_route_uses_router_then_specialist():
    organ_probs = np.array([0.02, 0.01, 0.94, 0.03], dtype=np.float32)  # chest
    disease_probs = np.array([0.12, 0.88], dtype=np.float32)  # pneumonia

    def fake_probs(name, batch):
        return organ_probs if name == "router" else disease_probs

    with patch.object(ENGINE, "_probabilities", side_effect=fake_probs):
        result = ENGINE.predict(_jpeg(), organ="auto")

    assert result["organ"] == "chest"
    assert result["model"] == "pneumonia"
    assert result["prediction"] == "pneumonia"
    assert result["healthy"] is False
    assert result["routing"]["confidence"] == 0.94
    assert result["confidence"] == 0.88
    assert result["probabilities"][0]["class"] == "pneumonia"


def test_forced_organ_skips_router():
    disease_probs = np.array([0.97, 0.03], dtype=np.float32)
    calls = []

    def fake_probs(name, batch):
        calls.append(name)
        return disease_probs

    with patch.object(ENGINE, "_probabilities", side_effect=fake_probs):
        result = ENGINE.predict(_jpeg(), organ="bone")

    assert calls == ["bone_fracture"]
    assert result["routing"] is None
    assert result["organ"] == "bone"
    assert result["prediction"] == "fractured"


def test_non_image_payload_rejected():
    try:
        ENGINE.predict(b"this is not an image", organ="auto")
    except ValueError as exc:
        assert "readable image" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
