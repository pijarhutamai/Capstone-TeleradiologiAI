from datetime import datetime
from typing import Optional
from pydantic import BaseModel, ConfigDict

from app.models.enums import PredictionResult, PredictionStatus


class AIPredictionOut(BaseModel):
    id: int
    examination_id: int
    examination_image_id: Optional[int] = None
    model_version: str
    prediction_status: PredictionStatus = PredictionStatus.PREDICT
    predicted_result: Optional[PredictionResult] = None
    probability: Optional[float] = None
    abstain_reason: Optional[str] = None
    uncertainty_score: Optional[float] = None
    requires_radiologist_review: bool = True
    inference_ms: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True, protected_namespaces=())
