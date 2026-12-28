"""
API endpoints for medical image validation, retake/replacement, upload history,
and RBAC-authenticated secure image retrieval (preventing public URL exposure).
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.v1.deps import get_current_user, require_role
from app.api.v1.examinations import (
    RETAKE_ALLOWED_STATUSES,
    _exam_base_query,
    execute_examination_analysis,
    get_authorized_examination,
    serialize_examination,
    serialize_examination_image,
)
from app.core.database import get_db
from app.core.safety_config import get_expected_modality
from app.models.enums import (
    DiseaseType,
    ExaminationStatus,
    ImageQualityStatus,
    PredictionStatus,
    UserRole,
)
from app.models.examination import Examination
from app.models.examination_image import ExaminationImage
from app.models.user import User
from app.schemas.examination import ExaminationDetailOut
from app.schemas.image_quality import (
    ExaminationImageOut,
    ImageQualitySummaryOut,
    ImageValidationPrecheckOut,
)
from app.services.audit_service import record_audit_event
from app.services.image_quality_service import assess_image_quality
from app.services.image_validation_service import validate_uploaded_image
from app.services.state_machine import assert_valid_transition
from app.services.storage import resolve_safe_upload_path, save_image_bytes

router = APIRouter(prefix="/examinations", tags=["Citra Medis & Kualitas (Images & Retake)"])


@router.post("/validate-image", response_model=ImageValidationPrecheckOut)
def validate_image_precheck(
    image: UploadFile = File(..., description="Berkas citra medis untuk pre-check validasi & IQA"),
    disease_type: DiseaseType = Form(..., description="pneumonia | bone_cancer | brain_tumor"),
    modality: Optional[str] = Form(None, description="Opsional: deklarasi modalitas citra"),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """
    Endpoint pre-check stateless untuk Stage 1 (Input Validation) + Stage 2 (Gate 1 IQA)
    sebelum membuat record pemeriksaan. Tidak menyimpan file ke disk.
    """
    image.file.seek(0)
    raw_bytes = image.file.read()

    validation = validate_uploaded_image(
        raw_bytes=raw_bytes,
        filename=image.filename or "upload",
        disease_type=disease_type,
        declared_content_type=image.content_type,
        declared_modality=modality,
    )

    if not validation.valid:
        return ImageValidationPrecheckOut(
            valid_input=False,
            disease_type=disease_type,
            expected_modality=validation.expected_modality,
            detected_mime_type=validation.detected_mime_type,
            file_size=validation.file_size,
            dimensions=(
                {"width": validation.width, "height": validation.height}
                if validation.width and validation.height
                else None
            ),
            image_quality=None,
            failure_reason=validation.failure_reason.value if validation.failure_reason else None,
            recommended_action="RETAKE",
            allow_inference=False,
            issues=[issue.to_dict() for issue in validation.issues],
        )

    iqa = assess_image_quality(
        image_input=raw_bytes,
        disease_type=disease_type,
        declared_modality=modality,
    )
    iqa_dict = iqa.to_dict()
    return ImageValidationPrecheckOut(
        valid_input=True,
        disease_type=disease_type,
        expected_modality=validation.expected_modality,
        detected_mime_type=validation.detected_mime_type,
        file_size=validation.file_size,
        dimensions={"width": validation.width, "height": validation.height}
        if validation.width and validation.height
        else None,
        image_quality=ImageQualitySummaryOut(**iqa_dict),
        failure_reason=iqa.failure_reason.value if iqa.failure_reason else None,
        recommended_action=iqa.recommended_action,
        allow_inference=iqa.allow_inference,
        issues=iqa.issues,
    )


@router.post("/{examination_id}/retake", response_model=ExaminationDetailOut)
def replace_examination_image(
    examination_id: int,
    image: UploadFile = File(..., description="Berkas citra medis pengganti"),
    modality: Optional[str] = Form(None, description="Opsional: deklarasi modalitas citra"),
    auto_analyze: bool = Form(
        False,
        description="Jika true dan IQA lolos, langsung jalankan analisis AI dalam permintaan yang sama",
    ),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """
    Mengunggah citra pengganti (retake) untuk pemeriksaan yang sama tanpa membuat
    record pemeriksaan baru. Record citra sebelumnya dipertahankan (is_active=False)
    untuk jejak audit.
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
                "error_code": "RETAKE_NOT_ALLOWED_IN_STATUS",
                "current_status": exam.status.value,
                "message": (
                    f"Penggantian citra hanya diizinkan pada status "
                    f"{sorted(s.value for s in RETAKE_ALLOWED_STATUSES)} "
                    f"(status saat ini: '{exam.status.value}')."
                ),
            },
        )

    image.file.seek(0)
    raw_bytes = image.file.read()

    # STAGE 1: Input Validation
    validation = validate_uploaded_image(
        raw_bytes=raw_bytes,
        filename=image.filename or "retake",
        disease_type=exam.disease_type,
        declared_content_type=image.content_type,
        declared_modality=modality,
    )
    if not validation.valid:
        record_audit_event(
            db=db,
            action="IMAGE_RETAKE_VALIDATION_FAILED",
            examination_id=exam.id,
            actor=current_user,
            previous_status=exam.status.value,
            new_status=exam.status.value,
            details={
                "failure_reason": validation.failure_reason.value if validation.failure_reason else None,
                "detected_mime_type": validation.detected_mime_type,
                "file_size": validation.file_size,
            },
            commit=True,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=validation.to_error_payload(),
        )

    # Simpan berkas citra baru
    saved = save_image_bytes(
        data=raw_bytes,
        original_filename=validation.original_filename,
        extension=validation.extension,
        disease_type=exam.disease_type.value,
    )

    # STAGE 2: Gate 1 IQA
    iqa = assess_image_quality(
        image_input=raw_bytes,
        disease_type=exam.disease_type,
        declared_modality=modality,
    )

    # Nonaktifkan citra aktif sebelumnya (pertahankan di DB untuk audit trail!)
    previous_images = (
        db.query(ExaminationImage)
        .filter(ExaminationImage.examination_id == exam.id)
        .order_by(ExaminationImage.attempt_number.asc())
        .all()
    )
    next_attempt = (previous_images[-1].attempt_number + 1) if previous_images else 1
    previous_active_id: Optional[int] = None
    for prev in previous_images:
        if prev.is_active:
            previous_active_id = prev.id
            prev.is_active = False

    expected_mod = exam.expected_modality or get_expected_modality(exam.disease_type)
    new_img = ExaminationImage(
        examination_id=exam.id,
        attempt_number=next_attempt,
        original_filename=validation.original_filename,
        image_path=saved["path"],
        mime_type=validation.detected_mime_type or "application/octet-stream",
        file_size=validation.file_size,
        sha256_hash=validation.sha256_hash,
        image_width=validation.width,
        image_height=validation.height,
        expected_modality=expected_mod.value,
        declared_modality=(
            validation.declared_modality.value if validation.declared_modality else None
        ),
        quality_status=iqa.quality_status,
        quality_score=iqa.quality_score,
        failure_reason=iqa.failure_reason.value if iqa.failure_reason else None,
        quality_details=iqa.to_dict(),
        is_active=True,
        uploaded_by=current_user.id,
    )
    db.add(new_img)
    db.flush()

    previous_status = exam.status.value
    target_status = (
        ExaminationStatus.uploaded if iqa.allow_inference else ExaminationStatus.retake_required
    )
    assert_valid_transition(exam.status, target_status, context="penggantian citra (retake)")

    exam.status = target_status
    exam.image_path = saved["path"]
    existing_paths = list(exam.image_paths) if isinstance(exam.image_paths, list) else []
    existing_paths.append(saved["path"])
    exam.image_paths = existing_paths
    exam.image_quality_status = iqa.quality_status
    exam.prediction_status = (
        PredictionStatus.PENDING if iqa.allow_inference else PredictionStatus.RETAKE_REQUIRED
    )
    exam.failure_reason = iqa.failure_reason.value if iqa.failure_reason else None

    record_audit_event(
        db=db,
        action="IMAGE_REPLACED",
        examination_id=exam.id,
        actor=current_user,
        previous_status=previous_status,
        new_status=exam.status.value,
        details={
            "previous_image_id": previous_active_id,
            "new_image_id": new_img.id,
            "attempt_number": next_attempt,
            "quality_status": iqa.quality_status.value,
            "quality_score": iqa.quality_score,
            "failure_reason": iqa.failure_reason.value if iqa.failure_reason else None,
        },
    )

    db.commit()
    loaded = _exam_base_query(db).filter(Examination.id == exam.id).first()

    if auto_analyze and iqa.allow_inference:
        loaded = execute_examination_analysis(exam=loaded, db=db, actor=current_user)

    return serialize_examination(loaded)


@router.get("/{examination_id}/images", response_model=List[ExaminationImageOut])
def list_examination_images(
    examination_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Mengambil seluruh riwayat unggahan citra (termasuk citra lama yang diganti saat retake)
    untuk pemeriksaan yang diotorisasi, tanpa mengekspos path filesystem internal.
    """
    exam = get_authorized_examination(db=db, examination_id=examination_id, current_user=current_user)
    return [serialize_examination_image(img) for img in exam.examination_images]


@router.get("/{examination_id}/images/active/content")
def get_active_examination_image_content(
    examination_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Mengirim berkas citra aktif secara terotentikasi (hanya Faskes pemilik atau Radiolog tertugas).
    """
    exam = get_authorized_examination(db=db, examination_id=examination_id, current_user=current_user)
    active = exam.active_image
    rel_path = active.image_path if active is not None else exam.image_path
    media_type = active.mime_type if active is not None else "application/octet-stream"

    safe_file = resolve_safe_upload_path(rel_path)
    if safe_file is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Berkas citra medis tidak ditemukan.",
        )

    return FileResponse(
        path=str(safe_file),
        media_type=media_type,
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/{examination_id}/images/{image_id}/content")
def get_examination_image_content(
    examination_id: int,
    image_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Mengirim berkas citra tertentu (aktif maupun historis) secara terotentikasi.
    """
    exam = get_authorized_examination(db=db, examination_id=examination_id, current_user=current_user)
    target = next((img for img in exam.examination_images if img.id == image_id), None)
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Citra tidak ditemukan pada pemeriksaan ini.",
        )

    safe_file = resolve_safe_upload_path(target.image_path)
    if safe_file is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Berkas citra medis tidak ditemukan.",
        )

    return FileResponse(
        path=str(safe_file),
        media_type=target.mime_type,
        headers={"Cache-Control": "private, no-store"},
    )
