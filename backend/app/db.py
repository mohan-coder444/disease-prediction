"""SQLite persistence for prediction history (SQLAlchemy 2.x)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    LargeBinary,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from . import config

engine = create_engine(
    f"sqlite:///{config.DB_PATH.as_posix()}",
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso_utc(value: datetime | None) -> str | None:
    """Serialize as explicit UTC; SQLite returns naive datetimes without a zone."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, index=True)
    filename = Column(String(255), nullable=False)
    organ = Column(String(32), nullable=False, index=True)
    model = Column(String(64), nullable=False)
    prediction = Column(String(64), nullable=False)
    prediction_label = Column(String(128), nullable=False)
    confidence = Column(Float, nullable=False)
    healthy = Column(Boolean, default=False)
    probabilities = Column(Text, nullable=False, default="[]")
    routing = Column(Text, nullable=True)
    image = Column(LargeBinary, nullable=False)
    mime = Column(String(64), nullable=False, default="image/jpeg")

    def summary(self) -> dict:
        import json

        return {
            "id": self.id,
            "created_at": iso_utc(self.created_at),
            "filename": self.filename,
            "organ": self.organ,
            "model": self.model,
            "prediction": self.prediction,
            "prediction_label": self.prediction_label,
            "confidence": round(self.confidence, 6),
            "healthy": bool(self.healthy),
            "probabilities": json.loads(self.probabilities or "[]"),
            "routing": json.loads(self.routing) if self.routing else None,
            "image_url": f"/api/history/{self.id}/image",
        }


def init_db() -> None:
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
