"""History endpoints backed by SQLite."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..db import Prediction, get_db

router = APIRouter(prefix="/api/history", tags=["history"])


@router.get("")
def list_history(limit: int = 20, organ: str | None = None, db: Session = Depends(get_db)):
    limit = max(1, min(limit, 200))
    query = db.query(Prediction)
    if organ:
        query = query.filter(Prediction.organ == organ)
    rows = query.order_by(Prediction.id.desc()).limit(limit).all()
    total_query = db.query(func.count(Prediction.id))
    if organ:
        total_query = total_query.filter(Prediction.organ == organ)
    return {"items": [row.summary() for row in rows], "total": total_query.scalar()}


@router.get("/stats")
def history_stats(db: Session = Depends(get_db)):
    rows = db.query(Prediction.organ, func.count(Prediction.id)).group_by(Prediction.organ).all()
    total = db.query(func.count(Prediction.id)).scalar() or 0
    healthy = db.query(func.count(Prediction.id)).filter(Prediction.healthy.is_(True)).scalar() or 0
    return {
        "total": total,
        "by_organ": {organ: count for organ, count in rows},
        "healthy": healthy,
        "flagged": total - healthy,
    }


@router.get("/{prediction_id}/image")
def history_image(prediction_id: int, db: Session = Depends(get_db)):
    row = db.get(Prediction, prediction_id)
    if not row:
        raise HTTPException(404, "prediction not found")
    return Response(content=row.image, media_type=row.mime or "image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"})


@router.delete("/{prediction_id}")
def delete_prediction(prediction_id: int, db: Session = Depends(get_db)):
    row = db.get(Prediction, prediction_id)
    if not row:
        raise HTTPException(404, "prediction not found")
    db.delete(row)
    db.commit()
    return {"deleted": prediction_id}


@router.delete("")
def clear_history(db: Session = Depends(get_db)):
    deleted = db.query(Prediction).delete()
    db.commit()
    return {"deleted": deleted}
