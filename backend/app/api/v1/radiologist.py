from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session, joinedload

from app.api.v1.deps import require_role
from app.api.v1.examinations import (
    _exam_base_query,
    serialize_examination,
    serialize_examination_list_item,
)
from app.core.database import get_db
from app.models.enums import ExaminationStatus, PredictionStatus, UserRole
from app.models.examination import Examination
from app.models.user import User
from app.schemas.examination import ExaminationDetailOut, ExaminationListItem
from app.schemas.verification import VerificationCreate
from app.services.verification_service import submit_verification

router = APIRouter(prefix="/radiologist", tags=["Portal Dokter Radiologi"])


@router.get("/worklist", response_model=List[ExaminationListItem])
def get_radiologist_worklist(
    status_filter: Optional[ExaminationStatus] = None,
    prediction_status_filter: Optional[PredictionStatus] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.radiologist)),
):
    """
    Tampilan tabel antrean kerja dokter radiologi:
    Mengambil daftar pemeriksaan yang ditugaskan ke dokter yang sedang login
    (mencakup kasus PREDICT maupun ABSTAIN; kasus RETAKE_REQUIRED tidak masuk antrean).
    """
    query = (
        _exam_base_query(db)
        .filter(Examination.assigned_radiologist_id == current_user.id)
        .filter(Examination.status != ExaminationStatus.retake_required)
    )

    if status_filter:
        query = query.filter(Examination.status == status_filter)
    if prediction_status_filter:
        query = query.filter(Examination.prediction_status == prediction_status_filter)

    exams = query.order_by(Examination.created_at.asc()).all()
    return [serialize_examination_list_item(e) for e in exams]


@router.post("/examinations/{examination_id}/verify", response_model=ExaminationDetailOut)
def verify_examination(
    examination_id: int,
    verif_data: VerificationCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.radiologist)),
):
    """
    Dokter Radiologi memverifikasi hasil pemeriksaan (baik kasus PREDICT maupun ABSTAIN):
    - decision: accept | reject | modify
    - final_result: positive | negative
    - notes: text catatan telaah (wajib diisi untuk reject, modify, dan kasus ABSTAIN)
    - Hasil AI awal tetap disimpan terpisah dan tidak pernah ditimpa.
    - Mengubah status pemeriksaan menjadi 'verified'.
    """
    exam = _exam_base_query(db).filter(Examination.id == examination_id).first()
    if not exam:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Pemeriksaan tidak ditemukan",
        )

    submit_verification(
        examination=exam,
        verif_data=verif_data,
        radiologist=current_user,
        db=db,
    )
    loaded = _exam_base_query(db).filter(Examination.id == examination_id).first()
    return serialize_examination(loaded)
