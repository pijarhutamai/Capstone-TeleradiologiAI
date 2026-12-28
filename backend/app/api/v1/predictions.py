"""
API endpoints for retrieving Image Quality Assessment (IQA) results,
re-evaluating IQA, and retrieving tri-state Selective Prediction status.
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.v1.deps import get_current_user, require_role
from app.api.v1.examinations import (
    RETAKE_ALLOWED_STATUSES,
    build_image_quality_summary,
    build_selective_prediction_summary,
    get_authorized_examination,
)
from app.core.database import get_db
from app.models.enums import (
    ExaminationStatus,
    ImageQualityStatus,
    PredictionStatus,
    UserRole,
)
from app.models.user import User
from app.schemas.image_quality import ImageQualitySummaryOut
from app.schemas.prediction import SelectivePredictionOut
from app.services.audit_service import record_audit_event
from app.services.image_quality_service import assess_image_quality
from app.services.state_machine import assert_valid_transition
from app.services.storage import resolve_safe_upload_path

router = APIRouter(prefix="/examinations", tags=["Kualitas Citra & Prediksi Selektif (Safety Gates)"])


@router.get("/{examination_id}/quality", response_model=ImageQualitySummaryOut)
def get_examination_quality(
    examination_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Mengambil hasil Image Quality Assessment (Gate 1) untuk citra aktif pemeriksaan."""
    exam = get_authorized_examination(db=db, examination_id=examination_id, current_user=current_user)
    return build_image_quality_summary(exam)


@router.post("/{examination_id}/quality-check", response_model=ImageQualitySummaryOut)
def run_examination_quality_check(
    examination_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """
    Menjalankan ulang evaluasi Image Quality Assessment (Gate 1) pada citra aktif
    sebelum inferensi AI.
    """
    exam = get_authorized_examination(
        db=db,
        examination_id=examination_id,
        current_user=current_user,
        require_owner_faskes=True,
    )
    if exam.status not in RETAKE_ALLOWED_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "QUALITY_CHECK_NOT_ALLOWED",
                "current_status": exam.status.value,
                "message": "Evaluasi ulang IQA hanya diizinkan sebelum pemeriksaan selesai dianalisis.",
            },
        )

    active = exam.active_image
    rel_path = active.image_path if active is not None else exam.image_path
    safe_file = resolve_safe_upload_path(rel_path)

    iqa = assess_image_quality(
        image_input=safe_file if safe_file is not None else b"",
        disease_type=exam.disease_type,
        declared_modality=active.declared_modality if active is not None else None,
    )

    previous_status = exam.status.value
    target_status = (
        ExaminationStatus.uploaded if iqa.allow_inference else ExaminationStatus.retake_required
    )
    assert_valid_transition(exam.status, target_status, context="evaluasi kualitas citra (IQA)")

    exam.status = target_status
    exam.image_quality_status = iqa.quality_status
    exam.prediction_status = (
        PredictionStatus.PENDING if iqa.allow_inference else PredictionStatus.RETAKE_REQUIRED
    )
    exam.failure_reason = iqa.failure_reason.value if iqa.failure_reason else None

    if active is not None:
        active.quality_status = iqa.quality_status
        active.quality_score = iqa.quality_score
        active.failure_reason = iqa.failure_reason.value if iqa.failure_reason else None
        active.quality_details = iqa.to_dict()

    record_audit_event(
        db=db,
        action="IMAGE_QUALITY_ASSESSED",
        examination_id=exam.id,
        actor=current_user,
        previous_status=previous_status,
        new_status=exam.status.value,
        details={
            "quality_status": iqa.quality_status.value,
            "quality_score": iqa.quality_score,
            "failure_reason": iqa.failure_reason.value if iqa.failure_reason else None,
        },
    )

    db.commit()
    return ImageQualitySummaryOut(**iqa.to_dict())


@router.get("/{examination_id}/prediction", response_model=SelectivePredictionOut)
def get_examination_prediction_status(
    examination_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Mengambil status tri-state selective prediction (PREDICT | RETAKE_REQUIRED | ABSTAIN)
    untuk suatu pemeriksaan.
    """
    exam = get_authorized_examination(db=db, examination_id=examination_id, current_user=current_user)
    return build_selective_prediction_summary(exam)
