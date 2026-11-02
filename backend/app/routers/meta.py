"""Metadata endpoints: model readiness and dataset inventory."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import APIRouter

from .. import config
from ..inference import ENGINE

router = APIRouter(prefix="/api", tags=["meta"])

_CACHE: dict[str, object] = {"at": 0.0, "data": None}
_CACHE_TTL = 60.0


def _count_images(root: Path) -> dict[str, int]:
    if not root.is_dir():
        return {}
    return {
        entry.name: sum(1 for f in entry.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for entry in root.iterdir()
        if entry.is_dir()
    }


def _dataset_inventory() -> dict:
    raw_root = config.DATA_DIR / "raw"
    organs = {}
    for organ in config.ORGANS:
        meta = config.ORGAN_META[organ]
        raw = _count_images(raw_root / organ)
        splits = {}
        manifest = config.SPLIT_DIR / f"{organ}.json"
        if manifest.exists():
            try:
                data = json.loads(manifest.read_text())
                splits = {
                    split: sum(len(bucket.get(split, [])) for bucket in data.values())
                    for split in ("train", "val", "test")
                }
            except (json.JSONDecodeError, AttributeError):
                splits = {}
        organs[organ] = {
            "label": meta["label"],
            "modality": meta["modality"],
            "accent": meta["accent"],
            "blurb": meta["blurb"],
            "specialist": meta["specialist"],
            "raw_total": sum(raw.values()),
            "classes": raw,
            "splits": splits,
        }

    router_manifest = config.SPLIT_DIR / "router.json"
    router_counts = {}
    if router_manifest.exists():
        try:
            router_counts = {k: len(v) for k, v in json.loads(router_manifest.read_text()).items()}
        except (json.JSONDecodeError, AttributeError):
            router_counts = {}

    return {
        "organs": organs,
        "router_train": router_counts,
        "total_images": sum(o["raw_total"] for o in organs.values()),
        "data_root": str(config.DATA_DIR),
    }


@router.get("/health")
def health():
    status = ENGINE.status()
    trained = [name for name, meta in status["models"].items() if meta["trained"]]
    return {
        "status": "ok" if status["ready"] else "degraded",
        "models_trained": len(trained),
        "models_total": len(status["models"]),
        "trained": trained,
        "data_root": str(config.DATA_DIR),
    }


@router.get("/models")
def models():
    return ENGINE.status()


@router.get("/datasets")
def datasets():
    now = time.time()
    if _CACHE["data"] is None or now - float(_CACHE["at"]) > _CACHE_TTL:
        _CACHE["data"] = _dataset_inventory()
        _CACHE["at"] = now
    return _CACHE["data"]


@router.get("/taxonomy")
def taxonomy():
    return {
        "organs": [
            {"key": organ, **config.ORGAN_META[organ]} for organ in config.ORGANS
        ],
        "diseases": config.DISEASES,
        "router_model": config.ROUTER_MODEL,
    }
