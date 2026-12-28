"""
Radiologist Verification Service.

Handles radiologist verification for both PREDICT and ABSTAIN examinations while:
- Enforcing strict RBAC (only the assigned radiologist can verify).
- Blocking verification of RETAKE_REQUIRED, UPLOADED, PROCESSING, AI_FAILED, or FINALIZED exams.
- Keeping AI prediction records completely separate and immutable (never overwriting
  historical AI outputs when the radiologist modifies or rejects).
- Supporting manual clinical review on ABSTAIN cases (where predicted_result is None).
"""

from datetime import datetime, timezone
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.models.enums import (
    ExaminationStatus,
    PredictionStatus,
    VerificationDecision,
)
from app.models.examination import Examination
from app.models.user import User
from app.models.verification import Verification
from app.schemas.verification import VerificationCreate
from app.services.audit_service import record_audit_event
from app.services.state_machine import assert_valid_transition


def submit_verification(
    examination: Examination,
    verif_data: VerificationCreate,
    radiologist: User,
    db: Session,
) -> Examination:
    """
    Validate permissions, state transitions, and clinical notes, then save
    radiologist verification separately from ai_predictions.
    """
    if examination.assigned_radiologist_id != radiologist.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Pemeriksaan ini ditugaskan ke dokter radiologi lain.",
        )

    if examination.status == ExaminationStatus.finalized:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "EXAMINATION_ALREADY_FINALIZED",
                "message": "Pemeriksaan sudah difinalisasi dan tidak dapat diubah lagi.",
            },
        )

    if examination.status == ExaminationStatus.retake_required or (
        examination.prediction_status == PredictionStatus.RETAKE_REQUIRED
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "RETAKE_REQUIRED",
                "message": "Pemeriksaan memerlukan unggah ulang citra sebelum verifikasi.",
            },
        )

    assert_valid_transition(
        examination.status,
        ExaminationStatus.verified,
        context="verifikasi dokter radiologi",
    )

    if examination.prediction_status not in (
        PredictionStatus.PREDICT,
        PredictionStatus.ABSTAIN,
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "PREDICTION_NOT_READY",
                "message": (
                    f"Pemeriksaan belum siap diverifikasi (prediction_status="
                    f"'{examination.prediction_status.value}')."
                ),
            },
        )

    cleaned_notes = (verif_data.notes or "").strip()
    if verif_data.decision in (VerificationDecision.reject, VerificationDecision.modify) and not cleaned_notes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "NOTES_REQUIRED",
                "message": f"Catatan alasan wajib diisi saat memilih keputusan '{verif_data.decision.value}'.",
            },
        )

    if examination.prediction_status == PredictionStatus.ABSTAIN and not cleaned_notes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "NOTES_REQUIRED_FOR_ABSTAIN",
                "message": (
                    "Catatan telaah klinis wajib diisi untuk kasus AI ABSTAIN / INCONCLUSIVE."
                ),
            },
        )

    previous_status = examination.status.value
    existing_verif = (
        db.query(Verification)
        .filter(Verification.examination_id == examination.id)
        .first()
    )
    now = datetime.now(timezone.utc)

    if not existing_verif:
        verif = Verification(
            examination_id=examination.id,
            radiologist_id=radiologist.id,
            decision=verif_data.decision,
            final_result=verif_data.final_result,
            notes=cleaned_notes,
            verified_at=now,
        )
        db.add(verif)
    else:
        existing_verif.radiologist_id = radiologist.id
        existing_verif.decision = verif_data.decision
        existing_verif.final_result = verif_data.final_result
        existing_verif.notes = cleaned_notes
        existing_verif.verified_at = now

    # PENTING: Jangan pernah menimpa ai_predictions saat dokter memodifikasi/menolak hasil AI!
    examination.status = ExaminationStatus.verified

    record_audit_event(
        db=db,
        action="VERIFICATION_SUBMITTED",
        examination_id=examination.id,
        actor=radiologist,
        previous_status=previous_status,
        new_status=examination.status.value,
        details={
            "decision": verif_data.decision.value,
            "final_result": verif_data.final_result.value,
            "ai_prediction_status": examination.prediction_status.value,
            "was_abstained": examination.prediction_status == PredictionStatus.ABSTAIN,
        },
    )

    db.commit()
    db.refresh(examination)
    return examination
