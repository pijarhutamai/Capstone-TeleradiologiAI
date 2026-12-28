from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, ConfigDict

from app.models.enums import (
    DiseaseType,
    ExaminationStatus,
    ImageQualityStatus,
    ModalityType,
    PredictionResult,
    PredictionStatus,
    VerificationDecision,
)
from app.schemas.ai import AIPredictionOut
from app.schemas.image_quality import ExaminationImageOut, ImageQualitySummaryOut
from app.schemas.prediction import AssignmentSummaryOut, SelectivePredictionOut
from app.schemas.verification import VerificationOut


class ExaminationAssignRequest(BaseModel):
    mode: str = "automatic"  # "automatic" | "manual"
    radiologist_id: Optional[int] = None


class ExaminationListItem(BaseModel):
    id: int
    disease_type: DiseaseType
    expected_modality: Optional[ModalityType] = None
    medical_record_no: str = "-"
    patient_name: str = "-"
    birth_date: str = "2000-01-01"
    gender: str = "Laki-Laki"
    symptoms: str = "-"
    assignment_mode: Optional[str] = None
    image_path: str
    images: List[str] = []
    status: ExaminationStatus
    image_quality_status: ImageQualityStatus = ImageQualityStatus.PENDING
    prediction_status: PredictionStatus = PredictionStatus.PENDING
    abstain_reason: Optional[str] = None
    failure_reason: Optional[str] = None
    uncertainty_score: Optional[float] = None
    requires_radiologist_review: bool = False
    uploaded_by: int
    uploader_name: Optional[str] = None
    assigned_radiologist_id: Optional[int] = None
    assigned_radiologist_name: Optional[str] = None
    predicted_result: Optional[PredictionResult] = None
    ai_probability: Optional[float] = None
    ai_inference_ms: Optional[int] = None
    final_result: Optional[PredictionResult] = None
    decision: Optional[VerificationDecision] = None
    notes: Optional[str] = None
    verified_at: Optional[datetime] = None
    created_at: datetime
    assigned_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class ExaminationDetailOut(BaseModel):
    id: int
    examination_id: int
    uploaded_by: int
    uploader_name: Optional[str] = None
    assigned_radiologist_id: Optional[int] = None
    assigned_radiologist_name: Optional[str] = None
    disease_type: DiseaseType
    expected_modality: Optional[ModalityType] = None
    medical_record_no: str = "-"
    patient_name: str = "-"
    birth_date: str = "2000-01-01"
    gender: str = "Laki-Laki"
    symptoms: str = "-"
    assignment_mode: Optional[str] = None
    image_path: str
    images: List[str] = []
    status: ExaminationStatus
    image_quality_status: ImageQualityStatus = ImageQualityStatus.PENDING
    prediction_status: PredictionStatus = PredictionStatus.PENDING
    failure_reason: Optional[str] = None
    image_quality: ImageQualitySummaryOut
    ai_result: SelectivePredictionOut
    assignment: AssignmentSummaryOut
    active_image: Optional[ExaminationImageOut] = None
    image_attempts_count: int = 0
    retake_allowed: bool = False
    created_at: datetime
    assigned_at: Optional[datetime] = None
    ai_prediction: Optional[AIPredictionOut] = None
    verification: Optional[VerificationOut] = None

    model_config = ConfigDict(from_attributes=True)
