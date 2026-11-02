"""
Central configuration and the class / organ routing tables.

Everything the app needs to know about the five CNNs lives here, so adding an
organ or a disease class is a one-place change (paper Section 3.1 describes the
router -> specialist handoff as a simple class-to-model map).
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# --- paths ---------------------------------------------------------------
MODEL_DIR = Path(os.environ.get("DP_MODELS", BASE_DIR / "models"))
DATA_DIR = Path(os.environ.get("DP_DATA", Path.home() / "dp-data"))
SPLIT_DIR = DATA_DIR / "splits"
DB_PATH = Path(os.environ.get("DP_DB", BASE_DIR / "app.db"))
UPLOAD_DIR = Path(os.environ.get("DP_UPLOADS", BASE_DIR / "uploads"))
FRONTEND_DIR = Path(os.environ.get("DP_FRONTEND", BASE_DIR.parent / "frontend"))

MAX_UPLOAD_BYTES = int(os.environ.get("DP_MAX_UPLOAD", 10 * 1024 * 1024))

# --- input geometry (paper Sections 3.6 / 4.4) --------------------------
# Router runs on low-res (global organ shape); specialists run on high-res
# because pathology detail (hairline fracture, lung opacity, stone) is fine.
ROUTER_INPUT = 52
SPECIALIST_INPUT = 224

# --- organs --------------------------------------------------------------
ORGANS = ["brain", "bone", "chest", "kidney"]

ORGAN_META = {
    "brain": {
        "label": "Brain",
        "modality": "MRI",
        "accent": "#6366f1",
        "blurb": "Magnetic resonance imaging of the brain",
        "specialist": "brain_tumor",
    },
    "bone": {
        "label": "Bone",
        "modality": "X-ray",
        "accent": "#f59e0b",
        "blurb": "Radiographic imaging of musculoskeletal trauma",
        "specialist": "bone_fracture",
    },
    "chest": {
        "label": "Chest",
        "modality": "X-ray",
        "accent": "#06b6d4",
        "blurb": "Radiographic imaging of the thorax",
        "specialist": "pneumonia",
    },
    "kidney": {
        "label": "Kidney",
        "modality": "CT",
        "accent": "#10b981",
        "blurb": "Computed tomography of the abdomen",
        "specialist": "kidney_disease",
    },
}

# --- disease classes, index-aligned with each model's softmax order -------
DISEASES = {
    "brain_tumor": {
        "organ": "brain",
        "name": "Brain Tumor Classifier",
        "classes": ["glioma", "meningioma", "pituitary", "notumor"],
        "display": {
            "glioma": "Glioma",
            "meningioma": "Meningioma",
            "pituitary": "Pituitary Tumour",
            "notumor": "No Tumour Detected",
        },
        "healthy": ["notumor"],
    },
    "bone_fracture": {
        "organ": "bone",
        "name": "Bone Fracture Classifier",
        "classes": ["fractured", "not_fractured"],
        "display": {
            "fractured": "Fracture Detected",
            "not_fractured": "No Fracture Detected",
        },
        "healthy": ["not_fractured"],
    },
    "pneumonia": {
        "organ": "chest",
        "name": "Pneumonia Classifier",
        "classes": ["normal", "pneumonia"],
        "display": {
            "normal": "No Pneumonia Detected",
            "pneumonia": "Pneumonia Detected",
        },
        "healthy": ["normal"],
    },
    "kidney_disease": {
        "organ": "kidney",
        "name": "Kidney Disease Classifier",
        "classes": ["Cyst", "Normal", "Stone", "Tumor"],
        "display": {
            "Cyst": "Renal Cyst",
            "Normal": "Normal Kidney",
            "Stone": "Kidney Stone",
            "Tumor": "Renal Mass (Tumour)",
        },
        "healthy": ["Normal"],
    },
}

ROUTER_MODEL = "router"

ALL_MODELS = [ROUTER_MODEL] + list(DISEASES.keys())

# Canonical label order per model. This is the single source of truth for
# softmax index -> class name. Folder names are looked up in this list, never
# sorted independently (sorted() would place "notumor" before "pituitary" and
# silently mislabel brain predictions).
CLASS_ORDER: dict[str, list[str]] = {
    name: list(meta["classes"]) for name, meta in DISEASES.items()
}
CLASS_ORDER[ROUTER_MODEL] = list(ORGANS)


def label_names(model_name: str) -> list[str]:
    """Ordered class names for ``model_name``, matching the softmax output."""
    if model_name not in CLASS_ORDER:
        raise KeyError(f"unknown model {model_name!r}; known: {sorted(CLASS_ORDER)}")
    return list(CLASS_ORDER[model_name])


def label_index(model_name: str, class_name: str) -> int:
    """Index of ``class_name`` in ``model_name``'s softmax vector."""
    names = label_names(model_name)
    try:
        return names.index(class_name)
    except ValueError:
        raise KeyError(
            f"{class_name!r} is not a class of {model_name!r}; known: {names}"
        ) from None


def model_path(model_name: str) -> Path:
    return MODEL_DIR / f"{model_name}.h5"


def metrics_path(model_name: str) -> Path:
    return MODEL_DIR / f"{model_name}_metrics.json"