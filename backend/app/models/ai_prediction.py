from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum as SQLEnum,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
)
from sqlalchemy.orm import relationship

from app.core.database import Base
from app.models.enums import PredictionResult, PredictionStatus


class AIPrediction(Base):
    __tablename__ = "ai_predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    examination_id = Column(
        Integer,
        ForeignKey("examinations.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    examination_image_id = Column(
        Integer,
        ForeignKey("examination_images.id", ondelete="SET NULL"),
        nullable=True,
    )
    model_version = Column(String(100), nullable=False)
    prediction_status = Column(
        SQLEnum(PredictionStatus),
        nullable=False,
        default=PredictionStatus.PREDICT,
        index=True,
    )
    # Nullable agar ABSTAIN tidak pernah mengisi hasil diagnostik palsu (mis. negative)
    predicted_result = Column(SQLEnum(PredictionResult), nullable=True)
    probability = Column(Float, nullable=True)
    abstain_reason = Column(String(64), nullable=True)
    uncertainty_score = Column(Float, nullable=True)
    raw_probability = Column(Float, nullable=True)
    uncertainty_details = Column(JSON, nullable=True)
    requires_radiologist_review = Column(Boolean, nullable=False, default=True)
    inference_ms = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Relasi
    examination = relationship("Examination", back_populates="ai_prediction")
    examination_image = relationship("ExaminationImage", back_populates="ai_predictions")
