"""
Stage 5 — Gate 4: Tri-State Selective Prediction Decision Service.

Produces strictly one of three primary clinical-safety outcomes (plus controlled AI_FAILED
for unexpected runtime/preprocessing faults):

A. PREDICT
   - Image passed Gate 1 (IQA).
   - Preprocessing & tensor checks passed Gate 2.
   - Model inference & uncertainty/consistency criteria passed Gate 3.
   - Output is decision support only; radiologist verification is ALWAYS required.

B. RETAKE_REQUIRED
   - Image failed mandatory Stage 1/2 technical quality checks.
   - AI diagnostic inference is NEVER executed.
   - predicted_result = None, probability = None, requires_radiologist_review = False.

C. ABSTAIN
   - Image passed IQA and model inference executed, BUT confidence, entropy,
     consistency, or output validity failed configured acceptance criteria.
   - predicted_result = None (NEVER interpreted as NEGATIVE!), probability = None.
   - requires_radiologist_review = True (eligible for radiologist assignment & manual review).
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

from app.models.enums import (
    AbstainReason,
    PredictionResult,
    PredictionStatus,
    QualityFailureReason,
)
from app.services.ai_inference_service import RawInferenceOutput
from app.services.image_quality_service import FAILURE_TO_RETAKE_ACTION, IQAResult
from app.services.uncertainty_service import UncertaintyAssessment


@dataclass
class SelectivePredictionDecision:
    prediction_status: PredictionStatus
    predicted_result: Optional[PredictionResult]
    probability: Optional[float]
    raw_probability: Optional[float]
    model_version: Optional[str]
    inference_ms: Optional[int]
    requires_radiologist_review: bool
    failure_reason: Optional[str] = None
    recommended_action: Optional[str] = None
    abstain_reason: Optional[AbstainReason] = None
    uncertainty_score: Optional[float] = None
    uncertainty_details: Optional[Dict[str, Any]] = None
    decision_notice: str = ""

    def to_client_dict(self) -> Dict[str, Any]:
        """Frontend-friendly structured representation matching Stage 5 specification."""
        if self.prediction_status == PredictionStatus.PREDICT:
            return {
                "prediction_status": PredictionStatus.PREDICT.value,
                "predicted_result": self.predicted_result.value if self.predicted_result else None,
                "probability": self.probability,
                "model_version": self.model_version,
                "inference_ms": self.inference_ms,
                "uncertainty_score": self.uncertainty_score,
                "abstain_reason": None,
                "failure_reason": None,
                "recommended_action": None,
                "requires_radiologist_review": True,
                "decision_notice": self.decision_notice,
            }

        if self.prediction_status == PredictionStatus.RETAKE_REQUIRED:
            return {
                "prediction_status": PredictionStatus.RETAKE_REQUIRED.value,
                "predicted_result": None,
                "probability": None,
                "model_version": None,
                "inference_ms": None,
                "uncertainty_score": None,
                "abstain_reason": None,
                "failure_reason": self.failure_reason,
                "recommended_action": self.recommended_action or "UPLOAD_CLEARER_IMAGE",
                "requires_radiologist_review": False,
                "decision_notice": self.decision_notice,
            }

        if self.prediction_status == PredictionStatus.ABSTAIN:
            return {
                "prediction_status": PredictionStatus.ABSTAIN.value,
                "predicted_result": None,
                "probability": None,
                "model_version": self.model_version,
                "inference_ms": self.inference_ms,
                "uncertainty_score": self.uncertainty_score,
                "abstain_reason": self.abstain_reason.value if self.abstain_reason else None,
                "failure_reason": None,
                "recommended_action": "REFER_TO_RADIOLOGIST",
                "requires_radiologist_review": True,
                "decision_notice": self.decision_notice,
            }

        # AI_FAILED / PENDING
        return {
            "prediction_status": self.prediction_status.value,
            "predicted_result": None,
            "probability": None,
            "model_version": self.model_version,
            "inference_ms": self.inference_ms,
            "uncertainty_score": None,
            "abstain_reason": None,
            "failure_reason": self.failure_reason,
            "recommended_action": self.recommended_action or "RETRY_OR_REUPLOAD",
            "requires_radiologist_review": False,
            "decision_notice": self.decision_notice,
        }


def build_retake_decision(iqa_result: IQAResult) -> SelectivePredictionDecision:
    reason = iqa_result.failure_reason or QualityFailureReason.IMAGE_TOO_BLURRY
    action = iqa_result.retake_instruction or FAILURE_TO_RETAKE_ACTION.get(
        reason, "UPLOAD_CLEARER_IMAGE"
    )
    return SelectivePredictionDecision(
        prediction_status=PredictionStatus.RETAKE_REQUIRED,
        predicted_result=None,
        probability=None,
        raw_probability=None,
        model_version=None,
        inference_ms=None,
        requires_radiologist_review=False,
        failure_reason=reason.value,
        recommended_action=action,
        abstain_reason=None,
        uncertainty_score=None,
        uncertainty_details=None,
        decision_notice=(
            "Citra tidak memenuhi standar kualitas teknis (Gate 1 IQA). "
            "Inferensi AI dibatalkan; Faskes wajib mengunggah citra pengganti yang lebih baik."
        ),
    )


def build_ai_failed_decision(error_code: str, message: str) -> SelectivePredictionDecision:
    return SelectivePredictionDecision(
        prediction_status=PredictionStatus.AI_FAILED,
        predicted_result=None,
        probability=None,
        raw_probability=None,
        model_version=None,
        inference_ms=None,
        requires_radiologist_review=False,
        failure_reason=error_code,
        recommended_action="RETRY_ANALYSIS",
        abstain_reason=None,
        uncertainty_score=None,
        uncertainty_details={"error_code": error_code},
        decision_notice=message,
    )


def decide_selective_prediction(
    iqa_result: IQAResult,
    raw_output: RawInferenceOutput,
    uncertainty: UncertaintyAssessment,
) -> SelectivePredictionDecision:
    """
    Evaluate Gate 4 tri-state selective prediction from Gate 1 + Gate 3 outputs.
    """
    # Defense-in-depth: never issue a prediction if IQA did not pass
    if not iqa_result.allow_inference:
        return build_retake_decision(iqa_result)

    # ABSTAIN: invalid output, low confidence, high entropy, or TTA inconsistency
    if not uncertainty.output_valid or not uncertainty.is_reliable:
        reason = uncertainty.abstain_reason or AbstainReason.LOW_CONFIDENCE
        return SelectivePredictionDecision(
            prediction_status=PredictionStatus.ABSTAIN,
            predicted_result=None,  # NEVER interpret ABSTAIN as negative
            probability=None,       # Do not display unreliable probability as diagnostic result
            raw_probability=uncertainty.confidence_score,
            model_version=raw_output.model_version,
            inference_ms=raw_output.inference_ms,
            requires_radiologist_review=True,
            failure_reason=None,
            recommended_action="REFER_TO_RADIOLOGIST",
            abstain_reason=reason,
            uncertainty_score=uncertainty.uncertainty_score,
            uncertainty_details=uncertainty.to_details_dict(),
            decision_notice=(
                "Citra lolos evaluasi kualitas teknis, tetapi model AI tidak dapat memberikan "
                "prediksi yang cukup andal (ABSTAIN / INCONCLUSIVE). Kasus ini BUKAN hasil "
                "negatif dan wajib dirujuk untuk telaah mandiri dokter radiologi."
            ),
        )

    # PREDICT: passed all safety gates
    return SelectivePredictionDecision(
        prediction_status=PredictionStatus.PREDICT,
        predicted_result=uncertainty.predicted_result,
        probability=uncertainty.confidence_score,
        raw_probability=uncertainty.confidence_score,
        model_version=raw_output.model_version,
        inference_ms=raw_output.inference_ms,
        requires_radiologist_review=True,
        failure_reason=None,
        recommended_action=None,
        abstain_reason=None,
        uncertainty_score=uncertainty.uncertainty_score,
        uncertainty_details=uncertainty.to_details_dict(),
        decision_notice=(
            "Hasil AI merupakan dukungan keputusan skrining (decision support), "
            "BUKAN diagnosis medis final, dan tetap wajib diverifikasi oleh dokter radiologi."
        ),
    )
