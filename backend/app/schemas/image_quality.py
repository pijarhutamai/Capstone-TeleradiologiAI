from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict

from app.models.enums import DiseaseType, ImageQualityStatus, ModalityType


class ImageQualitySummaryOut(BaseModel):
    status: ImageQualityStatus
    quality_status: ImageQualityStatus
    quality_score: Optional[float] = None
    modality: Optional[str] = None
    checks: Dict[str, Any] = {}
    issues: List[Dict[str, Any]] = []
    failure_reason: Optional[str] = None
    recommended_action: Optional[str] = None
    retake_instruction: Optional[str] = None
    allow_inference: bool = False
    dimensions: Optional[Dict[str, int]] = None
    limitations_note: Optional[str] = None


class ExaminationImageOut(BaseModel):
    id: int
    examination_id: int
    attempt_number: int
    original_filename: str
    mime_type: str
    file_size: int
    sha256_hash: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    expected_modality: Optional[str] = None
    declared_modality: Optional[str] = None
    quality_status: ImageQualityStatus
    quality_score: Optional[float] = None
    failure_reason: Optional[str] = None
    quality_details: Optional[Dict[str, Any]] = None
    inference_attempts: int = 0
    is_active: bool
    uploaded_at: datetime
    content_url: str

    model_config = ConfigDict(from_attributes=True)


class ImageValidationPrecheckOut(BaseModel):
    valid_input: bool
    disease_type: DiseaseType
    expected_modality: ModalityType
    detected_mime_type: Optional[str] = None
    file_size: int = 0
    dimensions: Optional[Dict[str, int]] = None
    image_quality: Optional[ImageQualitySummaryOut] = None
    failure_reason: Optional[str] = None
    recommended_action: Optional[str] = None
    allow_inference: bool = False
    issues: List[Dict[str, Any]] = []
