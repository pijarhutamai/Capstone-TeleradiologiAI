"""
Orchestration facade for the multi-stage Safety-by-Design AI pipeline:
  Gate 1 (IQA) -> Gate 2 (Model Preprocessing) -> Gate 3 (Inference & Uncertainty)
  -> Gate 4 (Tri-State Selective Prediction: PREDICT | RETAKE_REQUIRED | ABSTAIN).

Replaces the legacy silent random-mock fallback with deterministic, auditable
safety gates and controlled error handling.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.core.safety_config import (
    ModalityIQAConfig,
    SelectivePredictionConfig,
)
from app.models.examination import Examination
from app.services.ai_inference_service import (
    InferenceExecutionError,
    execute_model_inference,
)
from app.services.image_quality_service import IQAResult, assess_image_quality
from app.services.preprocessing_service import (
    PreprocessingError,
    preprocess_for_model,
)
from app.services.selective_prediction_service import (
    SelectivePredictionDecision,
    build_ai_failed_decision,
    build_retake_decision,
    decide_selective_prediction,
)
from app.services.storage import resolve_safe_upload_path
from app.services.uncertainty_service import assess_uncertainty


@dataclass
class SafetyPipelineResult:
    iqa: IQAResult
    decision: SelectivePredictionDecision
    preprocessing_summary: Optional[dict] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None


def _resolve_active_image_path(examination: Examination) -> Optional[Path]:
    active_img = examination.active_image
    rel_path = active_img.image_path if active_img is not None else examination.image_path
    return resolve_safe_upload_path(rel_path)


def run_safety_ai_pipeline(
    examination: Examination,
    declared_modality: Optional[str] = None,
    iqa_config_override: Optional[ModalityIQAConfig] = None,
    selective_config_override: Optional[SelectivePredictionConfig] = None,
    enable_tta_consistency: Optional[bool] = None,
) -> SafetyPipelineResult:
    """
    Execute the complete Gate 1 -> Gate 2 -> Gate 3 -> Gate 4 safety pipeline
    on the examination's active image.
    """
    image_file = _resolve_active_image_path(examination)
    if image_file is None:
        # Missing/unreadable image triggers Gate 1 CORRUPTED_IMAGE -> RETAKE_REQUIRED
        iqa = assess_image_quality(
            image_input=b"",
            disease_type=examination.disease_type,
            declared_modality=declared_modality,
            config_override=iqa_config_override,
        )
        return SafetyPipelineResult(
            iqa=iqa,
            decision=build_retake_decision(iqa),
            error_code="IMAGE_NOT_FOUND",
            error_message="Berkas citra aktif tidak ditemukan di penyimpanan aman.",
        )

    # GATE 1: Deterministic Image Quality Assessment
    active_img = examination.active_image
    effective_declared_modality = declared_modality or (
        active_img.declared_modality if active_img is not None else None
    )
    iqa = assess_image_quality(
        image_input=image_file,
        disease_type=examination.disease_type,
        declared_modality=effective_declared_modality,
        config_override=iqa_config_override,
    )
    if not iqa.allow_inference:
        return SafetyPipelineResult(
            iqa=iqa,
            decision=build_retake_decision(iqa),
        )

    # GATE 2: Model-Specific Preprocessing & Tensor Validation
    try:
        preprocessed = preprocess_for_model(
            image_input=image_file,
            disease_type=examination.disease_type,
        )
    except PreprocessingError as exc:
        return SafetyPipelineResult(
            iqa=iqa,
            decision=build_ai_failed_decision(exc.code, exc.message),
            error_code=exc.code,
            error_message=exc.message,
        )

    # GATE 3a: Model Execution
    try:
        raw_output = execute_model_inference(
            preprocessed=preprocessed,
            enable_tta_consistency=enable_tta_consistency,
        )
    except InferenceExecutionError as exc:
        return SafetyPipelineResult(
            iqa=iqa,
            decision=build_ai_failed_decision(exc.code, exc.message),
            preprocessing_summary=preprocessed.validation_summary,
            error_code=exc.code,
            error_message=exc.message,
        )

    # GATE 3b: Output Validity & Uncertainty Assessment
    uncertainty = assess_uncertainty(
        raw_output=raw_output,
        config_override=selective_config_override,
    )

    # GATE 4: Tri-State Selective Prediction
    decision = decide_selective_prediction(
        iqa_result=iqa,
        raw_output=raw_output,
        uncertainty=uncertainty,
    )

    return SafetyPipelineResult(
        iqa=iqa,
        decision=decision,
        preprocessing_summary=preprocessed.validation_summary,
    )


def run_ai_prediction(examination: Examination) -> dict:
    """
    Backwards-compatible wrapper around run_safety_ai_pipeline returning a summary dict.
    """
    result = run_safety_ai_pipeline(examination)
    return {
        "iqa": result.iqa,
        "decision": result.decision,
        "prediction_status": result.decision.prediction_status,
        "model_version": result.decision.model_version,
        "predicted_result": result.decision.predicted_result,
        "probability": result.decision.probability,
        "raw_probability": result.decision.raw_probability,
        "uncertainty_score": result.decision.uncertainty_score,
        "uncertainty_details": result.decision.uncertainty_details,
        "abstain_reason": result.decision.abstain_reason,
        "inference_ms": result.decision.inference_ms,
        "requires_radiologist_review": result.decision.requires_radiologist_review,
        "error_code": result.error_code,
        "error_message": result.error_message,
    }
