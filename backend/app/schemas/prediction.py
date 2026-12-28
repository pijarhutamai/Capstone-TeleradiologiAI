from datetime import datetime
from typing import Any, Dict, Optional
from pydantic import BaseModel, ConfigDict

from app.models.enums import (
    DiseaseType,
    ExaminationStatus,
    ModalityType,
    PredictionResult,
    PredictionStatus,
    VerificationDecision,
)
from app.schemas.image_quality import ImageQualitySummaryOut
from app.schemas.verification import VerificationOut


class SelectivePredictionOut(BaseModel):
    prediction_status: PredictionStatus
    predicted_result: Optional[PredictionResult] = None
    probability: Optional[float] = None
    model_version: Optional[str] = None
    inference_ms: Optional[int] = None
    uncertainty_score: Optional[float] = None
    abstain_reason: Optional[str] = None
    failure_reason: Optional[str] = None
    recommended_action: Optional[str] = None
    requires_radiologist_review: bool = False
    decision_notice: Optional[str] = None

    model_config = ConfigDict(protected_namespaces=())


class AssignmentSummaryOut(BaseModel):
    status: str  # "NOT_ASSIGNED" | "ASSIGNMENT_PENDING" | "ASSIGNED" | "NOT_ELIGIBLE"
    method: Optional[str] = None  # "AUTOMATIC" | "MANUAL"
    radiologist_id: Optional[int] = None
    radiologist_name: Optional[str] = None
    assigned_at: Optional[datetime] = None


class ExaminationStatusOut(BaseModel):
    examination_id: int
    status: ExaminationStatus
    disease_type: DiseaseType
    expected_modality: Optional[ModalityType] = None
    image_quality: ImageQualitySummaryOut
    ai_result: SelectivePredictionOut
    assignment: AssignmentSummaryOut
    verification_status: str  # "NOT_VERIFIED" | "VERIFIED" | "FINALIZED"
    retake_allowed: bool = False


class FinalResultOut(BaseModel):
    examination_id: int
    status: ExaminationStatus
    disease_type: DiseaseType
    expected_modality: Optional[ModalityType] = None
    is_finalized: bool
    ai_result: SelectivePredictionOut
    verification: Optional[VerificationOut] = None
    final_clinical_result: Optional[PredictionResult] = None
    radiologist_decision: Optional[VerificationDecision] = None
    radiologist_notes: Optional[str] = None
    verified_at: Optional[datetime] = None
    disclaimer: str = (
        "Output AI adalah dukungan keputusan skrining dan bukan diagnosis final. "
        "Keputusan klinis akhir berada pada verifikasi dokter radiologi."
    )


class AuditLogOut(BaseModel):
    id: int
    examination_id: Optional[int] = None
    actor_user_id: Optional[int] = None
    actor_role: Optional[str] = None
    action: str
    previous_status: Optional[str] = None
    new_status: Optional[str] = None
    details: Optional[Dict[str, Any]] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
