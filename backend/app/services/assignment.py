from datetime import datetime, timezone
from typing import Optional
from fastapi import HTTPException, status
from sqlalchemy import and_, func
from sqlalchemy.orm import Session

from app.models.enums import (
    ExaminationStatus,
    ImageQualityStatus,
    PredictionStatus,
    UserRole,
)
from app.models.examination import Examination
from app.models.user import User
from app.services.audit_service import record_audit_event
from app.services.state_machine import assert_valid_transition

ELIGIBLE_ASSIGNMENT_PREDICTION_STATUSES = {
    PredictionStatus.PREDICT,
    PredictionStatus.ABSTAIN,
}


def find_least_loaded_radiologist(db: Session) -> User:
    """
    Algoritma Automatic Load Balancing (Least Queue):
    Mencari dokter radiologi dengan jumlah antrean tugas aktif (status 'analyzed')
    paling sedikit. Kasus PREDICT maupun ABSTAIN yang sudah dianalisis dihitung sama.
    """
    pending_count = func.count(Examination.id).label("pending_count")
    query = (
        db.query(User, pending_count)
        .outerjoin(
            Examination,
            and_(
                Examination.assigned_radiologist_id == User.id,
                Examination.status == ExaminationStatus.analyzed,
            ),
        )
        .filter(User.role == UserRole.radiologist)
        .group_by(User.id)
        .order_by(pending_count.asc(), User.id.asc())
    )

    result = query.first()
    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error_code": "NO_RADIOLOGIST_AVAILABLE",
                "message": "Tidak ada dokter radiologi yang terdaftar di sistem.",
            },
        )
    return result[0]


def ensure_assignment_eligibility(examination: Examination) -> None:
    """
    Memastikan pemeriksaan layak ditugaskan ke dokter radiologi:
    - RETAKE_REQUIRED TIDAK BOLEH ditugaskan sebelum citra pengganti yang layak diunggah.
    - Kasus PREDICT dan ABSTAIN yang telah lolos IQA dan selesai analisis layak ditugaskan.
    """
    if examination.status == ExaminationStatus.retake_required or (
        examination.prediction_status == PredictionStatus.RETAKE_REQUIRED
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "RETAKE_REQUIRED_BEFORE_ASSIGNMENT",
                "status": examination.status.value,
                "prediction_status": examination.prediction_status.value,
                "message": (
                    "Pemeriksaan berstatus RETAKE_REQUIRED tidak dapat ditugaskan ke dokter "
                    "radiologi sebelum Faskes mengunggah citra pengganti yang memenuhi standar kualitas."
                ),
            },
        )

    if examination.status == ExaminationStatus.ai_failed or (
        examination.prediction_status == PredictionStatus.AI_FAILED
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "AI_ANALYSIS_FAILED",
                "message": (
                    "Analisis AI gagal dijalankan. Ulangi analisis atau unggah ulang citra "
                    "sebelum menugaskan ke dokter radiologi."
                ),
            },
        )

    if examination.status not in (
        ExaminationStatus.analyzed,
        ExaminationStatus.assignment_pending,
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "EXAMINATION_NOT_READY_FOR_ASSIGNMENT",
                "current_status": examination.status.value,
                "message": (
                    f"Pemeriksaan harus selesai dianalisis ('analyzed' atau 'assignment_pending') "
                    f"sebelum penugasan dokter radiologi (status saat ini: '{examination.status.value}')."
                ),
            },
        )

    if examination.image_quality_status == ImageQualityStatus.FAIL:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "IMAGE_QUALITY_FAILED",
                "message": "Citra gagal pemeriksaan kualitas teknis (IQA) dan tidak dapat ditugaskan.",
            },
        )

    if examination.prediction_status not in ELIGIBLE_ASSIGNMENT_PREDICTION_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "PREDICTION_STATUS_NOT_ASSIGNABLE",
                "prediction_status": examination.prediction_status.value,
                "message": (
                    "Hanya pemeriksaan dengan prediction_status PREDICT atau ABSTAIN "
                    "yang dapat ditugaskan ke dokter radiologi."
                ),
            },
        )


def assign_examination(
    examination: Examination,
    mode: str,
    db: Session,
    radiologist_id: Optional[int] = None,
    actor: Optional[User] = None,
) -> Examination:
    """
    Menugaskan pemeriksaan ke dokter radiologi (Manual atau Automatic Least Queue).
    Mendukung baik kasus PREDICT maupun ABSTAIN; menolak RETAKE_REQUIRED.
    """
    ensure_assignment_eligibility(examination)

    normalized_mode = mode.strip().lower()
    target_radiologist: Optional[User] = None

    if normalized_mode == "manual":
        if not radiologist_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Mode manual wajib menyertakan 'radiologist_id'.",
            )
        target_radiologist = (
            db.query(User)
            .filter(User.id == radiologist_id, User.role == UserRole.radiologist)
            .first()
        )
        if not target_radiologist:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dokter radiologi dengan id {radiologist_id} tidak ditemukan.",
            )

    elif normalized_mode == "automatic":
        try:
            target_radiologist = find_least_loaded_radiologist(db)
        except HTTPException:
            # Jika belum ada dokter radiologi, tandai assignment_pending secara terukur
            if examination.status == ExaminationStatus.analyzed:
                prev_status = examination.status.value
                assert_valid_transition(examination.status, ExaminationStatus.assignment_pending)
                examination.status = ExaminationStatus.assignment_pending
                record_audit_event(
                    db=db,
                    action="ASSIGNMENT_PENDING_NO_RADIOLOGIST",
                    examination_id=examination.id,
                    actor=actor,
                    previous_status=prev_status,
                    new_status=examination.status.value,
                    details={"mode": normalized_mode},
                )
                db.commit()
            raise

    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mode penugasan harus 'manual' atau 'automatic'.",
        )

    previous_status = examination.status.value
    if examination.status == ExaminationStatus.assignment_pending:
        assert_valid_transition(examination.status, ExaminationStatus.analyzed)
        examination.status = ExaminationStatus.analyzed

    examination.assigned_radiologist_id = target_radiologist.id
    examination.assignment_mode = normalized_mode
    examination.assigned_at = datetime.now(timezone.utc)

    record_audit_event(
        db=db,
        action="RADIOLOGIST_ASSIGNED",
        examination_id=examination.id,
        actor=actor,
        previous_status=previous_status,
        new_status=examination.status.value,
        details={
            "mode": normalized_mode,
            "assigned_radiologist_id": target_radiologist.id,
            "prediction_status": examination.prediction_status.value,
        },
    )

    db.commit()
    db.refresh(examination)
    return examination
