import json
import os
from typing import List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session, joinedload

from app.api.v1.deps import get_current_user, require_role
from app.core.config import settings
from app.core.safety_config import (
    get_expected_modality,
    get_selective_prediction_config,
)
from app.core.database import get_db
from app.models.ai_prediction import AIPrediction
from app.models.audit_log import AuditLog
from app.models.draft import Draft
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
from app.schemas.ai import AIPredictionOut
from app.schemas.examination import (
    ExaminationAssignRequest,
    ExaminationDetailOut,
    ExaminationListItem,
)
from app.schemas.image_quality import ExaminationImageOut, ImageQualitySummaryOut
from app.schemas.prediction import (
    AssignmentSummaryOut,
    AuditLogOut,
    ExaminationStatusOut,
    FinalResultOut,
    SelectivePredictionOut,
)
from app.schemas.verification import VerificationOut
from app.services.ai_engine import run_safety_ai_pipeline
from app.services.assignment import assign_examination
from app.services.audit_service import record_audit_event
from app.services.image_quality_service import (
    FAILURE_TO_RETAKE_ACTION,
    IQA_LIMITATIONS_NOTE,
    assess_image_quality,
)
from app.services.image_validation_service import validate_uploaded_image
from app.services.state_machine import assert_valid_transition
from app.services.storage import (
    AUXILIARY_ATTACHMENT_EXTENSIONS,
    is_image_path,
    resolve_safe_upload_path,
    save_image_bytes,
    save_uploaded_file,
)

router = APIRouter(prefix="/examinations", tags=["Pemeriksaan Medis (Examinations)"])

RETAKE_ALLOWED_STATUSES = {
    ExaminationStatus.retake_required,
    ExaminationStatus.uploaded,
    ExaminationStatus.ai_failed,
}


def _exam_base_query(db: Session):
    return db.query(Examination).options(
        joinedload(Examination.uploader),
        joinedload(Examination.assigned_radiologist),
        joinedload(Examination.examination_images),
        joinedload(Examination.ai_prediction),
        joinedload(Examination.verification).joinedload(
            Examination.verification.property.mapper.class_.radiologist
        ),
    )


def get_authorized_examination(
    db: Session,
    examination_id: int,
    current_user: User,
    require_owner_faskes: bool = False,
) -> Examination:
    """
    Ambil pemeriksaan beserta relasinya dengan penegakan RBAC ketat:
    - Faskes hanya dapat mengakses pemeriksaan yang diunggahnya sendiri.
    - Dokter Radiologi hanya dapat mengakses pemeriksaan yang ditugaskan kepadanya.
    """
    exam = _exam_base_query(db).filter(Examination.id == examination_id).first()
    if not exam:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Pemeriksaan tidak ditemukan",
        )

    if require_owner_faskes:
        if current_user.role != UserRole.faskes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Endpoint ini hanya dapat diakses oleh pengguna Faskes.",
            )
        if exam.uploaded_by != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Pemeriksaan ini milik faskes lain.",
            )
        return exam

    if current_user.role == UserRole.faskes and exam.uploaded_by != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Pemeriksaan ini milik faskes lain.",
        )
    if current_user.role == UserRole.radiologist and exam.assigned_radiologist_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Pemeriksaan ini ditugaskan ke dokter radiologi lain.",
        )
    return exam


def _authenticated_image_url(examination_id: int, image_id: Optional[int] = None) -> str:
    if image_id is not None:
        return f"{settings.API_V1_STR}/examinations/{examination_id}/images/{image_id}/content"
    return f"{settings.API_V1_STR}/examinations/{examination_id}/images/active/content"


def _image_urls(exam: Examination) -> List[str]:
    active = exam.active_image
    if active is not None:
        return [_authenticated_image_url(exam.id, active.id)]
    return [_authenticated_image_url(exam.id)]


def serialize_examination_image(img: ExaminationImage) -> ExaminationImageOut:
    return ExaminationImageOut(
        id=img.id,
        examination_id=img.examination_id,
        attempt_number=img.attempt_number,
        original_filename=img.original_filename,
        mime_type=img.mime_type,
        file_size=img.file_size,
        sha256_hash=img.sha256_hash,
        image_width=img.image_width,
        image_height=img.image_height,
        expected_modality=img.expected_modality,
        declared_modality=img.declared_modality,
        quality_status=img.quality_status,
        quality_score=img.quality_score,
        failure_reason=img.failure_reason,
        quality_details=img.quality_details,
        inference_attempts=img.inference_attempts,
        is_active=img.is_active,
        uploaded_at=img.uploaded_at,
        content_url=_authenticated_image_url(img.examination_id, img.id),
    )


def build_image_quality_summary(exam: Examination) -> ImageQualitySummaryOut:
    active = exam.active_image
    expected_mod = (
        exam.expected_modality.value
        if exam.expected_modality
        else get_expected_modality(exam.disease_type).value
    )
    if active is not None and isinstance(active.quality_details, dict):
        qd = active.quality_details
        q_status = active.quality_status
        return ImageQualitySummaryOut(
            status=q_status,
            quality_status=q_status,
            quality_score=active.quality_score,
            modality=qd.get("modality", expected_mod),
            checks=qd.get("checks", {}),
            issues=qd.get("issues", []),
            failure_reason=active.failure_reason or qd.get("failure_reason"),
            recommended_action=qd.get("recommended_action"),
            retake_instruction=qd.get("retake_instruction"),
            allow_inference=bool(qd.get("allow_inference", q_status == ImageQualityStatus.PASS)),
            dimensions=(
                {"width": active.image_width, "height": active.image_height}
                if active.image_width and active.image_height
                else qd.get("dimensions")
            ),
            limitations_note=qd.get("limitations_note", IQA_LIMITATIONS_NOTE),
        )

    q_status = exam.image_quality_status or ImageQualityStatus.PENDING
    return ImageQualitySummaryOut(
        status=q_status,
        quality_status=q_status,
        quality_score=None,
        modality=expected_mod,
        checks={},
        issues=[],
        failure_reason=exam.failure_reason if q_status == ImageQualityStatus.FAIL else None,
        recommended_action="RETAKE" if q_status == ImageQualityStatus.FAIL else None,
        allow_inference=(q_status == ImageQualityStatus.PASS),
        limitations_note=IQA_LIMITATIONS_NOTE,
    )


def build_selective_prediction_summary(exam: Examination) -> SelectivePredictionOut:
    pred = exam.ai_prediction
    p_status = exam.prediction_status or PredictionStatus.PENDING

    if p_status == PredictionStatus.RETAKE_REQUIRED or exam.status == ExaminationStatus.retake_required:
        active = exam.active_image
        reason = (active.failure_reason if active else None) or exam.failure_reason
        retake_inst = None
        if active and isinstance(active.quality_details, dict):
            retake_inst = active.quality_details.get("retake_instruction")
        return SelectivePredictionOut(
            prediction_status=PredictionStatus.RETAKE_REQUIRED,
            predicted_result=None,
            probability=None,
            model_version=None,
            inference_ms=None,
            uncertainty_score=None,
            abstain_reason=None,
            failure_reason=reason,
            recommended_action=retake_inst or "UPLOAD_CLEARER_IMAGE",
            requires_radiologist_review=False,
            decision_notice=(
                "Citra gagal validasi kualitas teknis. Tidak ada prediksi AI yang dihasilkan; "
                "Faskes wajib mengunggah citra pengganti."
            ),
        )

    if p_status == PredictionStatus.AI_FAILED or exam.status == ExaminationStatus.ai_failed:
        return SelectivePredictionOut(
            prediction_status=PredictionStatus.AI_FAILED,
            predicted_result=None,
            probability=None,
            model_version=None,
            inference_ms=None,
            uncertainty_score=None,
            abstain_reason=None,
            failure_reason=exam.failure_reason or "INFERENCE_FAILED",
            recommended_action="RETRY_ANALYSIS",
            requires_radiologist_review=False,
            decision_notice="Proses analisis AI mengalami kegagalan teknis terkendali.",
        )

    if pred is not None and pred.prediction_status == PredictionStatus.ABSTAIN:
        return SelectivePredictionOut(
            prediction_status=PredictionStatus.ABSTAIN,
            predicted_result=None,
            probability=None,
            model_version=pred.model_version,
            inference_ms=pred.inference_ms,
            uncertainty_score=pred.uncertainty_score,
            abstain_reason=pred.abstain_reason,
            failure_reason=None,
            recommended_action="REFER_TO_RADIOLOGIST",
            requires_radiologist_review=True,
            decision_notice=(
                "Model AI menahan prediksi (ABSTAIN / INCONCLUSIVE) karena tingkat keandalan "
                "belum memenuhi ambang batas. ABSTAIN bukan berarti NEGATIF; wajib ditelaah dokter radiologi."
            ),
        )

    if pred is not None and pred.prediction_status == PredictionStatus.PREDICT:
        return SelectivePredictionOut(
            prediction_status=PredictionStatus.PREDICT,
            predicted_result=pred.predicted_result,
            probability=pred.probability,
            model_version=pred.model_version,
            inference_ms=pred.inference_ms,
            uncertainty_score=pred.uncertainty_score,
            abstain_reason=None,
            failure_reason=None,
            recommended_action=None,
            requires_radiologist_review=True,
            decision_notice=(
                "Hasil AI merupakan dukungan keputusan skrining (decision support), "
                "bukan diagnosis final, dan wajib diverifikasi dokter radiologi."
            ),
        )

    return SelectivePredictionOut(
        prediction_status=PredictionStatus.PENDING,
        predicted_result=None,
        probability=None,
        requires_radiologist_review=False,
        decision_notice="Menunggu eksekusi analisis AI.",
    )


def build_assignment_summary(exam: Examination) -> AssignmentSummaryOut:
    if exam.assigned_radiologist_id is not None:
        return AssignmentSummaryOut(
            status="ASSIGNED",
            method=exam.assignment_mode.upper() if exam.assignment_mode else None,
            radiologist_id=exam.assigned_radiologist_id,
            radiologist_name=exam.assigned_radiologist.name if exam.assigned_radiologist else None,
            assigned_at=exam.assigned_at,
        )
    if exam.status in (ExaminationStatus.retake_required, ExaminationStatus.ai_failed):
        return AssignmentSummaryOut(status="NOT_ELIGIBLE")
    if exam.status in (ExaminationStatus.analyzed, ExaminationStatus.assignment_pending):
        return AssignmentSummaryOut(status="ASSIGNMENT_PENDING")
    return AssignmentSummaryOut(status="NOT_ASSIGNED")


def serialize_examination_list_item(exam: Examination) -> ExaminationListItem:
    """Helper untuk item tabel/list pemeriksaan lengkap dengan data pasien, AI, dan verifikasi."""
    active = exam.active_image
    ai_pred = exam.ai_prediction
    expected_mod = exam.expected_modality or get_expected_modality(exam.disease_type)
    is_predict = ai_pred is not None and ai_pred.prediction_status == PredictionStatus.PREDICT
    requires_review = exam.prediction_status in (
        PredictionStatus.PREDICT,
        PredictionStatus.ABSTAIN,
    )

    return ExaminationListItem(
        id=exam.id,
        disease_type=exam.disease_type,
        expected_modality=expected_mod,
        medical_record_no=exam.medical_record_no,
        patient_name=exam.patient_name,
        birth_date=exam.birth_date,
        gender=exam.gender,
        symptoms=exam.symptoms,
        assignment_mode=exam.assignment_mode,
        image_path=_authenticated_image_url(exam.id, active.id if active else None),
        images=_image_urls(exam),
        status=exam.status,
        image_quality_status=exam.image_quality_status or ImageQualityStatus.PENDING,
        prediction_status=exam.prediction_status or PredictionStatus.PENDING,
        abstain_reason=ai_pred.abstain_reason if ai_pred else None,
        failure_reason=exam.failure_reason,
        uncertainty_score=ai_pred.uncertainty_score if ai_pred else None,
        requires_radiologist_review=requires_review,
        uploaded_by=exam.uploaded_by,
        uploader_name=exam.uploader.name if exam.uploader else None,
        assigned_radiologist_id=exam.assigned_radiologist_id,
        assigned_radiologist_name=exam.assigned_radiologist.name if exam.assigned_radiologist else None,
        predicted_result=ai_pred.predicted_result if is_predict else None,
        ai_probability=ai_pred.probability if is_predict else None,
        ai_inference_ms=ai_pred.inference_ms if ai_pred else None,
        final_result=exam.verification.final_result if exam.verification else None,
        decision=exam.verification.decision if exam.verification else None,
        notes=exam.verification.notes if exam.verification else None,
        verified_at=exam.verification.verified_at if exam.verification else None,
        created_at=exam.created_at,
        assigned_at=exam.assigned_at,
    )


def serialize_examination(exam: Examination) -> ExaminationDetailOut:
    """Helper untuk menyusun detail pemeriksaan lengkap dengan safety gates, AI, dan Verifikasi."""
    ai_out = None
    if exam.ai_prediction:
        pred = exam.ai_prediction
        is_abstain = pred.prediction_status == PredictionStatus.ABSTAIN
        ai_out = AIPredictionOut(
            id=pred.id,
            examination_id=pred.examination_id,
            examination_image_id=pred.examination_image_id,
            model_version=pred.model_version,
            prediction_status=pred.prediction_status,
            predicted_result=None if is_abstain else pred.predicted_result,
            probability=None if is_abstain else pred.probability,
            abstain_reason=pred.abstain_reason,
            uncertainty_score=pred.uncertainty_score,
            requires_radiologist_review=pred.requires_radiologist_review,
            inference_ms=pred.inference_ms,
            created_at=pred.created_at,
        )

    verif_out = None
    if exam.verification:
        verif_out = VerificationOut(
            id=exam.verification.id,
            examination_id=exam.verification.examination_id,
            radiologist_id=exam.verification.radiologist_id,
            decision=exam.verification.decision,
            final_result=exam.verification.final_result,
            notes=exam.verification.notes,
            verified_at=exam.verification.verified_at,
            radiologist_name=exam.verification.radiologist.name if exam.verification.radiologist else None,
        )

    active = exam.active_image
    expected_mod = exam.expected_modality or get_expected_modality(exam.disease_type)

    return ExaminationDetailOut(
        id=exam.id,
        examination_id=exam.id,
        uploaded_by=exam.uploaded_by,
        uploader_name=exam.uploader.name if exam.uploader else None,
        assigned_radiologist_id=exam.assigned_radiologist_id,
        assigned_radiologist_name=exam.assigned_radiologist.name if exam.assigned_radiologist else None,
        disease_type=exam.disease_type,
        expected_modality=expected_mod,
        medical_record_no=exam.medical_record_no,
        patient_name=exam.patient_name,
        birth_date=exam.birth_date,
        gender=exam.gender,
        symptoms=exam.symptoms,
        assignment_mode=exam.assignment_mode,
        image_path=_authenticated_image_url(exam.id, active.id if active else None),
        images=_image_urls(exam),
        status=exam.status,
        image_quality_status=exam.image_quality_status or ImageQualityStatus.PENDING,
        prediction_status=exam.prediction_status or PredictionStatus.PENDING,
        failure_reason=exam.failure_reason,
        image_quality=build_image_quality_summary(exam),
        ai_result=build_selective_prediction_summary(exam),
        assignment=build_assignment_summary(exam),
        active_image=serialize_examination_image(active) if active else None,
        image_attempts_count=len(exam.examination_images) if exam.examination_images else 0,
        retake_allowed=(exam.status in RETAKE_ALLOWED_STATUSES),
        created_at=exam.created_at,
        assigned_at=exam.assigned_at,
        ai_prediction=ai_out,
        verification=verif_out,
    )


def execute_examination_analysis(
    exam: Examination,
    db: Session,
    actor: User,
) -> Examination:
    """
    Menjalankan pipeline Safety-by-Design (Gate 1 -> Gate 2 -> Gate 3 -> Gate 4)
    untuk pemeriksaan dengan perlindungan idempotensi, retry terkendali, dan
    larangan menimpa hasil AI historis.
    """
    # 1. Proteksi hasil historis yang sudah diverifikasi / difinalisasi
    if exam.status in (ExaminationStatus.verified, ExaminationStatus.finalized):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "HISTORICAL_RESULT_IMMUTABLE",
                "status": exam.status.value,
                "message": (
                    "Pemeriksaan sudah diverifikasi/difinalisasi. "
                    "Hasil AI historis tidak dapat dijalankan ulang atau ditimpa."
                ),
            },
        )

    if exam.status == ExaminationStatus.processing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "ANALYSIS_IN_PROGRESS",
                "message": "Analisis AI sedang berlangsung untuk pemeriksaan ini.",
            },
        )

    active_image = exam.active_image

    # 2. Idempotensi: jika sudah dianalisis untuk citra aktif yang sama, kembalikan hasil tanpa re-run
    if (
        exam.status in (ExaminationStatus.analyzed, ExaminationStatus.assignment_pending)
        and exam.ai_prediction is not None
        and (
            active_image is None
            or exam.ai_prediction.examination_image_id == active_image.id
        )
    ):
        record_audit_event(
            db=db,
            action="AI_INFERENCE_IDEMPOTENT_HIT",
            examination_id=exam.id,
            actor=actor,
            previous_status=exam.status.value,
            new_status=exam.status.value,
            details={
                "prediction_status": exam.prediction_status.value,
                "examination_image_id": active_image.id if active_image else None,
            },
            commit=True,
        )
        return _exam_base_query(db).filter(Examination.id == exam.id).first()

    # 3. Blokir inferensi langsung bila status RETAKE_REQUIRED (Gate 1 sudah gagal)
    if exam.status == ExaminationStatus.retake_required:
        record_audit_event(
            db=db,
            action="AI_INFERENCE_BLOCKED_IQA",
            examination_id=exam.id,
            actor=actor,
            previous_status=exam.status.value,
            new_status=exam.status.value,
            details={
                "failure_reason": exam.failure_reason,
                "examination_image_id": active_image.id if active_image else None,
            },
            commit=True,
        )
        return _exam_base_query(db).filter(Examination.id == exam.id).first()

    # 4. Kendali retry saat status AI_FAILED
    sp_cfg = get_selective_prediction_config(exam.disease_type)
    max_retries = min(settings.MAX_INFERENCE_RETRIES, sp_cfg.max_inference_retries)
    if exam.status == ExaminationStatus.ai_failed and active_image is not None:
        if active_image.inference_attempts >= max_retries:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "error_code": "MAX_INFERENCE_RETRIES_EXCEEDED",
                    "attempts": active_image.inference_attempts,
                    "max_retries": max_retries,
                    "message": (
                        f"Batas maksimal percobaan ulang inferensi ({max_retries}x) untuk citra ini "
                        "telah tercapai. Unggah citra pengganti atau hubungi administrator."
                    ),
                },
            )

    # 5. Transisi status ke PROCESSING
    previous_status = exam.status.value
    assert_valid_transition(exam.status, ExaminationStatus.processing, context="memulai analisis AI")
    exam.status = ExaminationStatus.processing
    if active_image is not None:
        active_image.inference_attempts += 1
    db.flush()

    # 6. Jalankan multi-stage safety pipeline (Gate 1 -> 2 -> 3 -> 4)
    pipeline_res = run_safety_ai_pipeline(exam)
    iqa = pipeline_res.iqa
    decision = pipeline_res.decision

    # Sinkronkan hasil Gate 1 ke active_image jika tersedia
    if active_image is not None:
        active_image.quality_status = iqa.quality_status
        active_image.quality_score = iqa.quality_score
        active_image.failure_reason = iqa.failure_reason.value if iqa.failure_reason else None
        active_image.quality_details = iqa.to_dict()
        if iqa.width and iqa.height:
            active_image.image_width = iqa.width
            active_image.image_height = iqa.height

    # 7a. GATE 1 FAIL -> RETAKE_REQUIRED (JANGAN simpan prediksi diagnostik)
    if decision.prediction_status == PredictionStatus.RETAKE_REQUIRED:
        assert_valid_transition(exam.status, ExaminationStatus.retake_required)
        exam.status = ExaminationStatus.retake_required
        exam.image_quality_status = ImageQualityStatus.FAIL
        exam.prediction_status = PredictionStatus.RETAKE_REQUIRED
        exam.failure_reason = decision.failure_reason

        record_audit_event(
            db=db,
            action="AI_INFERENCE_BLOCKED_IQA",
            examination_id=exam.id,
            actor=actor,
            previous_status=previous_status,
            new_status=exam.status.value,
            details={
                "failure_reason": decision.failure_reason,
                "quality_score": iqa.quality_score,
                "examination_image_id": active_image.id if active_image else None,
            },
        )
        db.commit()
        return _exam_base_query(db).filter(Examination.id == exam.id).first()

    # 7b. GATE 2 / GATE 3 CONTROLLED FAILURE -> AI_FAILED (JANGAN simpan prediksi palsu)
    if decision.prediction_status == PredictionStatus.AI_FAILED:
        assert_valid_transition(exam.status, ExaminationStatus.ai_failed)
        exam.status = ExaminationStatus.ai_failed
        exam.image_quality_status = ImageQualityStatus.PASS
        exam.prediction_status = PredictionStatus.AI_FAILED
        exam.failure_reason = pipeline_res.error_code or "INFERENCE_FAILED"

        record_audit_event(
            db=db,
            action="AI_INFERENCE_FAILED",
            examination_id=exam.id,
            actor=actor,
            previous_status=previous_status,
            new_status=exam.status.value,
            details={
                "error_code": exam.failure_reason,
                "examination_image_id": active_image.id if active_image else None,
                "attempt": active_image.inference_attempts if active_image else 1,
            },
        )
        db.commit()
        return _exam_base_query(db).filter(Examination.id == exam.id).first()

    # 7c. PREDICT atau ABSTAIN -> simpan AIPrediction dan transisi ke ANALYZED
    assert_valid_transition(exam.status, ExaminationStatus.analyzed)
    is_abstain = decision.prediction_status == PredictionStatus.ABSTAIN

    existing_pred = db.query(AIPrediction).filter(AIPrediction.examination_id == exam.id).first()
    if existing_pred is None:
        ai_pred = AIPrediction(
            examination_id=exam.id,
            examination_image_id=active_image.id if active_image else None,
            model_version=decision.model_version or "unknown",
            prediction_status=decision.prediction_status,
            predicted_result=None if is_abstain else decision.predicted_result,
            probability=None if is_abstain else decision.probability,
            abstain_reason=decision.abstain_reason.value if decision.abstain_reason else None,
            uncertainty_score=decision.uncertainty_score,
            raw_probability=decision.raw_probability,
            uncertainty_details=decision.uncertainty_details,
            requires_radiologist_review=True,
            inference_ms=decision.inference_ms or 1,
        )
        db.add(ai_pred)
    else:
        existing_pred.examination_image_id = active_image.id if active_image else None
        existing_pred.model_version = decision.model_version or "unknown"
        existing_pred.prediction_status = decision.prediction_status
        existing_pred.predicted_result = None if is_abstain else decision.predicted_result
        existing_pred.probability = None if is_abstain else decision.probability
        existing_pred.abstain_reason = (
            decision.abstain_reason.value if decision.abstain_reason else None
        )
        existing_pred.uncertainty_score = decision.uncertainty_score
        existing_pred.raw_probability = decision.raw_probability
        existing_pred.uncertainty_details = decision.uncertainty_details
        existing_pred.requires_radiologist_review = True
        existing_pred.inference_ms = decision.inference_ms or 1

    exam.status = ExaminationStatus.analyzed
    exam.image_quality_status = ImageQualityStatus.PASS
    exam.prediction_status = decision.prediction_status
    exam.failure_reason = None

    audit_action = "AI_INFERENCE_ABSTAIN" if is_abstain else "AI_INFERENCE_PREDICT"
    record_audit_event(
        db=db,
        action=audit_action,
        examination_id=exam.id,
        actor=actor,
        previous_status=previous_status,
        new_status=exam.status.value,
        details={
            "prediction_status": decision.prediction_status.value,
            "predicted_result": (
                None if is_abstain else (decision.predicted_result.value if decision.predicted_result else None)
            ),
            "probability": None if is_abstain else decision.probability,
            "abstain_reason": decision.abstain_reason.value if decision.abstain_reason else None,
            "uncertainty_score": decision.uncertainty_score,
            "model_version": decision.model_version,
            "inference_ms": decision.inference_ms,
            "examination_image_id": active_image.id if active_image else None,
        },
    )

    db.commit()
    return _exam_base_query(db).filter(Examination.id == exam.id).first()


@router.post("/upload", response_model=ExaminationDetailOut, status_code=status.HTTP_201_CREATED)
def upload_examination(
    image: Optional[UploadFile] = File(None, description="Berkas citra medis utama"),
    files: List[UploadFile] = File(default=[], description="Daftar berkas citra medis (multi-upload)"),
    disease_type: DiseaseType = Form(..., description="pneumonia | bone_cancer | brain_tumor"),
    modality: Optional[str] = Form(
        None,
        description="Opsional: deklarasi modalitas citra (chest_xray | bone_xray | brain_mri)",
    ),
    medical_record_no: str = Form("-", description="ID Rekam Medis pasien"),
    patient_name: str = Form("-", description="Nama pasien"),
    birth_date: str = Form("2000-01-01", description="Tanggal lahir YYYY-MM-DD"),
    gender: str = Form("Laki-Laki", description="Laki-Laki | Perempuan"),
    symptoms: str = Form("-", description="Gejala klinis pasien"),
    draft_id: Optional[int] = Form(None, description="ID draft yang dilanjutkan (akan dihapus setelah upload)"),
    existing_paths_json: Optional[str] = Form(
        None,
        description="JSON array path berkas yang sudah tersimpan di draft",
    ),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """
    Mengunggah citra medis dan data pasien oleh pihak Faskes.
    Menjalankan Stage 1 (Input Validation) dan Stage 2 (Gate 1: IQA) secara otomatis.
    - Jika Stage 1 gagal (corrupted, format tidak didukung, DICOM, dimensi invalid, mismatch modalitas): HTTP 400.
    - Jika Stage 2 IQA gagal (blur, gelap, overexposed, resolusi rendah, non-radiologi):
      record dibuat berstatus 'retake_required' agar Faskes dapat langsung mengunggah citra pengganti.
    - Jika Stage 2 IQA lolos: record dibuat berstatus 'uploaded', siap analisis AI.
    """
    incoming: List[UploadFile] = []
    if image is not None and image.filename:
        incoming.append(image)
    if files:
        incoming.extend([f for f in files if f is not None and f.filename])

    # Kumpulkan kandidat citra diagnostik vs lampiran pendukung
    primary_upload: Optional[UploadFile] = None
    auxiliary_uploads: List[UploadFile] = []

    for item in incoming:
        ext = os.path.splitext(item.filename or "")[1].lower()
        if primary_upload is None and ext not in AUXILIARY_ATTACHMENT_EXTENSIONS:
            primary_upload = item
        elif primary_upload is None:
            # Jika file pertama adalah lampiran, simpan sementara; cek apakah ada citra di item berikutnya
            auxiliary_uploads.append(item)
        else:
            auxiliary_uploads.append(item)

    # Jika tidak ada berkas baru, cek apakah ada citra dari draft (existing_paths_json)
    primary_raw_bytes: Optional[bytes] = None
    primary_filename: str = ""
    primary_content_type: Optional[str] = None
    saved_paths: List[str] = []

    if primary_upload is not None:
        primary_upload.file.seek(0)
        primary_raw_bytes = primary_upload.file.read()
        primary_filename = primary_upload.filename or "upload.jpg"
        primary_content_type = primary_upload.content_type
    elif existing_paths_json:
        try:
            parsed = json.loads(existing_paths_json)
            if isinstance(parsed, list):
                for p in parsed:
                    if isinstance(p, str):
                        safe_path = resolve_safe_upload_path(p)
                        if safe_path is not None:
                            saved_paths.append(p)
                            if primary_raw_bytes is None and is_image_path(p):
                                primary_raw_bytes = safe_path.read_bytes()
                                primary_filename = safe_path.name
        except Exception:
            pass

    # Jika user hanya mengunggah file non-citra (mis. .pdf/.txt), kirimkan ke Stage 1 agar ditolak dengan UNSUPPORTED_FORMAT
    if primary_raw_bytes is None and auxiliary_uploads:
        first_aux = auxiliary_uploads[0]
        first_aux.file.seek(0)
        primary_raw_bytes = first_aux.file.read()
        primary_filename = first_aux.filename or "upload"
        primary_content_type = first_aux.content_type

    if primary_raw_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "MISSING_IMAGE",
                "message": "Minimal 1 berkas citra medis wajib diunggah.",
            },
        )

    # STAGE 1: Input Validation & Image Acquisition
    validation = validate_uploaded_image(
        raw_bytes=primary_raw_bytes,
        filename=primary_filename,
        disease_type=disease_type,
        declared_content_type=primary_content_type,
        declared_modality=modality,
    )
    if not validation.valid:
        record_audit_event(
            db=db,
            action="IMAGE_VALIDATION_FAILED",
            examination_id=None,
            actor=current_user,
            details={
                "disease_type": disease_type.value,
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

    # Simpan berkas citra utama yang lolos Stage 1 ke penyimpanan aman
    if primary_upload is not None:
        saved_primary = save_image_bytes(
            data=primary_raw_bytes,
            original_filename=validation.original_filename,
            extension=validation.extension,
            disease_type=disease_type.value,
        )
        primary_rel_path = saved_primary["path"]
        saved_paths.insert(0, primary_rel_path)
    else:
        primary_rel_path = next((p for p in saved_paths if is_image_path(p)), saved_paths[0])

    # Simpan berkas tambahan (bila ada)
    for aux in auxiliary_uploads:
        aux.file.seek(0)
        saved_aux = save_uploaded_file(aux, os.path.join("images", disease_type.value))
        saved_paths.append(saved_aux["path"])

    # STAGE 2 (GATE 1): Deterministic Image Quality Assessment
    iqa = assess_image_quality(
        image_input=primary_raw_bytes,
        disease_type=disease_type,
        declared_modality=modality,
    )

    expected_mod = get_expected_modality(disease_type)
    initial_status = (
        ExaminationStatus.uploaded if iqa.allow_inference else ExaminationStatus.retake_required
    )
    initial_pred_status = (
        PredictionStatus.PENDING if iqa.allow_inference else PredictionStatus.RETAKE_REQUIRED
    )

    new_exam = Examination(
        uploaded_by=current_user.id,
        disease_type=disease_type,
        expected_modality=expected_mod,
        medical_record_no=medical_record_no.strip() or "-",
        patient_name=patient_name.strip() or "-",
        birth_date=birth_date.strip() or "2000-01-01",
        gender=gender.strip() or "Laki-Laki",
        symptoms=symptoms.strip() or "-",
        image_path=primary_rel_path,
        image_paths=saved_paths,
        status=initial_status,
        image_quality_status=iqa.quality_status,
        prediction_status=initial_pred_status,
        failure_reason=iqa.failure_reason.value if iqa.failure_reason else None,
    )
    db.add(new_exam)
    db.flush()

    exam_image = ExaminationImage(
        examination_id=new_exam.id,
        attempt_number=1,
        original_filename=validation.original_filename,
        image_path=primary_rel_path,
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
    db.add(exam_image)

    if draft_id is not None:
        draft = (
            db.query(Draft)
            .filter(Draft.id == draft_id, Draft.created_by == current_user.id)
            .first()
        )
        if draft:
            db.delete(draft)

    record_audit_event(
        db=db,
        action="EXAMINATION_UPLOADED",
        examination_id=new_exam.id,
        actor=current_user,
        previous_status=None,
        new_status=initial_status.value,
        details={
            "disease_type": disease_type.value,
            "expected_modality": expected_mod.value,
            "quality_status": iqa.quality_status.value,
            "quality_score": iqa.quality_score,
            "failure_reason": iqa.failure_reason.value if iqa.failure_reason else None,
            "attempt_number": 1,
        },
    )

    db.commit()
    loaded = _exam_base_query(db).filter(Examination.id == new_exam.id).first()
    return serialize_examination(loaded)


@router.post("/{examination_id}/analyze", response_model=ExaminationDetailOut)
def analyze_examination(
    examination_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """
    Menjalankan pipeline Safety-by-Design (Gate 1 IQA -> Gate 2 Preprocessing ->
    Gate 3 Inference & Uncertainty -> Gate 4 Tri-State Selective Prediction).
    """
    exam = get_authorized_examination(
        db=db,
        examination_id=examination_id,
        current_user=current_user,
        require_owner_faskes=True,
    )
    updated = execute_examination_analysis(exam=exam, db=db, actor=current_user)
    return serialize_examination(updated)


@router.post("/{examination_id}/assign", response_model=ExaminationDetailOut)
def assign_examination_endpoint(
    examination_id: int,
    req: ExaminationAssignRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """
    Menugaskan pemeriksaan ke dokter radiologi:
    - mode: 'automatic' (least-queue load balancing)
    - mode: 'manual' (dengan radiologist_id)
    Mendukung kasus PREDICT maupun ABSTAIN; menolak kasus RETAKE_REQUIRED.
    """
    exam = get_authorized_examination(
        db=db,
        examination_id=examination_id,
        current_user=current_user,
        require_owner_faskes=True,
    )
    assign_examination(
        examination=exam,
        mode=req.mode,
        radiologist_id=req.radiologist_id,
        db=db,
        actor=current_user,
    )
    loaded = _exam_base_query(db).filter(Examination.id == exam.id).first()
    return serialize_examination(loaded)


@router.post("/{examination_id}/finalize", response_model=ExaminationDetailOut)
def finalize_examination(
    examination_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """
    Faskes menyetujui hasil verifikasi dokter dan menandai status 'finalized'.
    Tidak boleh melewati tahap verifikasi dokter radiologi.
    """
    exam = get_authorized_examination(
        db=db,
        examination_id=examination_id,
        current_user=current_user,
        require_owner_faskes=True,
    )

    if exam.status != ExaminationStatus.verified or exam.verification is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "VERIFICATION_REQUIRED_BEFORE_FINALIZE",
                "current_status": exam.status.value,
                "message": (
                    f"Pemeriksaan harus berstatus 'verified' oleh dokter radiologi sebelum "
                    f"di-finalize (Status saat ini: {exam.status.value})."
                ),
            },
        )

    previous_status = exam.status.value
    assert_valid_transition(exam.status, ExaminationStatus.finalized, context="finalisasi pemeriksaan")
    exam.status = ExaminationStatus.finalized

    record_audit_event(
        db=db,
        action="EXAMINATION_FINALIZED",
        examination_id=exam.id,
        actor=current_user,
        previous_status=previous_status,
        new_status=exam.status.value,
        details={
            "final_result": exam.verification.final_result.value,
            "decision": exam.verification.decision.value,
            "ai_prediction_status": exam.prediction_status.value,
        },
    )

    db.commit()
    loaded = _exam_base_query(db).filter(Examination.id == exam.id).first()
    return serialize_examination(loaded)


@router.get("/", response_model=List[ExaminationListItem])
def list_examinations(
    status_filter: Optional[ExaminationStatus] = None,
    disease_filter: Optional[DiseaseType] = None,
    prediction_status_filter: Optional[PredictionStatus] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Tampilan tabel/list riwayat pemeriksaan medis dengan isolasi RBAC.
    """
    query = _exam_base_query(db)

    if current_user.role == UserRole.faskes:
        query = query.filter(Examination.uploaded_by == current_user.id)
    else:
        query = query.filter(Examination.assigned_radiologist_id == current_user.id)

    if status_filter:
        query = query.filter(Examination.status == status_filter)
    if disease_filter:
        query = query.filter(Examination.disease_type == disease_filter)
    if prediction_status_filter:
        query = query.filter(Examination.prediction_status == prediction_status_filter)

    exams = query.order_by(Examination.created_at.desc()).all()
    return [serialize_examination_list_item(e) for e in exams]


@router.get("/{examination_id}", response_model=ExaminationDetailOut)
def get_examination_detail(
    examination_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Mengambil detail satu pemeriksaan medis."""
    exam = get_authorized_examination(db=db, examination_id=examination_id, current_user=current_user)
    return serialize_examination(exam)


@router.get("/{examination_id}/status", response_model=ExaminationStatusOut)
def get_examination_status(
    examination_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Endpoint ringkas status pemeriksaan, kualitas citra (IQA), hasil selective prediction,
    dan status penugasan dokter radiologi.
    """
    exam = get_authorized_examination(db=db, examination_id=examination_id, current_user=current_user)
    if exam.status == ExaminationStatus.finalized:
        verif_status = "FINALIZED"
    elif exam.status == ExaminationStatus.verified:
        verif_status = "VERIFIED"
    else:
        verif_status = "NOT_VERIFIED"

    return ExaminationStatusOut(
        examination_id=exam.id,
        status=exam.status,
        disease_type=exam.disease_type,
        expected_modality=exam.expected_modality or get_expected_modality(exam.disease_type),
        image_quality=build_image_quality_summary(exam),
        ai_result=build_selective_prediction_summary(exam),
        assignment=build_assignment_summary(exam),
        verification_status=verif_status,
        retake_allowed=(exam.status in RETAKE_ALLOWED_STATUSES),
    )


@router.get("/{examination_id}/result", response_model=FinalResultOut)
def get_examination_final_result(
    examination_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Mengambil hasil akhir pemeriksaan secara terpisah antara output AI awal
    dan keputusan verifikasi dokter radiologi.
    """
    exam = get_authorized_examination(db=db, examination_id=examination_id, current_user=current_user)
    verif_out = None
    if exam.verification:
        verif_out = VerificationOut(
            id=exam.verification.id,
            examination_id=exam.verification.examination_id,
            radiologist_id=exam.verification.radiologist_id,
            decision=exam.verification.decision,
            final_result=exam.verification.final_result,
            notes=exam.verification.notes,
            verified_at=exam.verification.verified_at,
            radiologist_name=(
                exam.verification.radiologist.name if exam.verification.radiologist else None
            ),
        )

    return FinalResultOut(
        examination_id=exam.id,
        status=exam.status,
        disease_type=exam.disease_type,
        expected_modality=exam.expected_modality or get_expected_modality(exam.disease_type),
        is_finalized=(exam.status == ExaminationStatus.finalized),
        ai_result=build_selective_prediction_summary(exam),
        verification=verif_out,
        final_clinical_result=exam.verification.final_result if exam.verification else None,
        radiologist_decision=exam.verification.decision if exam.verification else None,
        radiologist_notes=exam.verification.notes if exam.verification else None,
        verified_at=exam.verification.verified_at if exam.verification else None,
    )


@router.get("/{examination_id}/audit-logs", response_model=List[AuditLogOut])
def get_examination_audit_logs(
    examination_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Mengambil jejak audit (tanpa kredensial/PII sensitif) untuk suatu pemeriksaan."""
    exam = get_authorized_examination(db=db, examination_id=examination_id, current_user=current_user)
    logs = (
        db.query(AuditLog)
        .filter(AuditLog.examination_id == exam.id)
        .order_by(AuditLog.created_at.asc(), AuditLog.id.asc())
        .all()
    )
    return logs
