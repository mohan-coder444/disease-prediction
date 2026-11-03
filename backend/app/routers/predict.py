"""Prediction endpoint: upload -> route -> classify -> persist."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from .. import config
from ..db import Prediction, get_db, iso_utc
from ..inference import ENGINE, ModelNotReady

router = APIRouter(prefix="/api", tags=["predict"])


@router.post("/predict")
async def predict(
    file: UploadFile = File(...),
    organ: str = Form("auto"),
    db: Session = Depends(get_db),
):
    organ = (organ or "auto").lower().strip()
    if organ not in ("auto", *config.ORGANS):
        raise HTTPException(400, f"organ must be 'auto' or one of {config.ORGANS}")

    payload = await file.read(config.MAX_UPLOAD_BYTES + 1)
    if not payload:
        raise HTTPException(400, "empty upload")
    if len(payload) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"file larger than {config.MAX_UPLOAD_BYTES // (1024*1024)} MB")

    try:
        result = ENGINE.predict(payload, organ=organ)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except ModelNotReady as exc:
        raise HTTPException(503, str(exc)) from exc

    row = Prediction(
        filename=file.filename or "upload",
        organ=result["organ"],
        model=result["model"],
        prediction=result["prediction"],
        prediction_label=result["prediction_label"],
        confidence=result["confidence"],
        healthy=result["healthy"],
        probabilities=json.dumps(result["probabilities"]),
        routing=json.dumps(result["routing"]) if result["routing"] else None,
        image=payload,
        mime=file.content_type or "image/jpeg",
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    return {**result, "id": row.id, "created_at": iso_utc(row.created_at), "image_url": f"/api/history/{row.id}/image"}
