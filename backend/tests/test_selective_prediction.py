"""
Automated tests for Stage 4 (AI Inference & Uncertainty Assessment) and
Stage 5 (Tri-State Selective Prediction: PREDICT, RETAKE_REQUIRED, ABSTAIN)
plus controlled AI_FAILED and idempotency protections.

NOTE: Uses mocked deterministic model outputs to test backend safety gates
reliably. Does NOT represent clinical validation of model accuracy.
"""

from unittest.mock import patch

from app.models.enums import (
    AbstainReason,
    DiseaseType,
    ExaminationStatus,
    PredictionResult,
    PredictionStatus,
)
from app.services.ai_inference_service import InferenceExecutionError
from app.services.image_quality_service import assess_image_quality
from app.services.selective_prediction_service import decide_selective_prediction
from app.services.uncertainty_service import assess_uncertainty
from tests.conftest import login_headers
from tests.helpers import (
    make_clear_radiograph_bytes,
    make_mock_raw_output,
)


# ---------------------------------------------------------------------------
# UNIT TESTS: UNCERTAINTY & TRI-STATE SELECTIVE PREDICTION
# ---------------------------------------------------------------------------

def test_high_confidence_valid_prediction_returns_predict():
    iqa = assess_image_quality(make_clear_radiograph_bytes(), DiseaseType.pneumonia)
    raw = make_mock_raw_output(
        DiseaseType.pneumonia,
        logits=[-1.6, 2.2],  # P(PNEUMONIA) ~= 0.978
        tta_flip_logits=[-1.5, 2.1],
    )
    unc = assess_uncertainty(raw)
    decision = decide_selective_prediction(iqa, raw, unc)

    assert unc.output_valid is True
    assert unc.is_reliable is True
    assert decision.prediction_status == PredictionStatus.PREDICT
    assert decision.predicted_result == PredictionResult.positive
    assert decision.probability is not None and decision.probability > 0.90
    assert decision.requires_radiologist_review is True
    assert decision.abstain_reason is None
    assert decision.uncertainty_score is not None and decision.uncertainty_score < 0.30


def test_low_confidence_returns_abstain_never_negative():
    iqa = assess_image_quality(make_clear_radiograph_bytes(), DiseaseType.pneumonia)
    # Borderline logits -> P(PNEUMONIA) ~= 0.56, P(NORMAL) ~= 0.44 (< 0.70 threshold)
    raw = make_mock_raw_output(
        DiseaseType.pneumonia,
        logits=[0.0, 0.24],
        tta_flip_logits=[0.0, 0.22],
    )
    unc = assess_uncertainty(raw)
    decision = decide_selective_prediction(iqa, raw, unc)

    assert decision.prediction_status == PredictionStatus.ABSTAIN
    assert decision.predicted_result is None  # ABSTAIN must NEVER be interpreted as negative!
    assert decision.probability is None
    assert decision.abstain_reason == AbstainReason.LOW_CONFIDENCE
    assert decision.requires_radiologist_review is True


def test_brain_mri_high_multiclass_entropy_triggers_abstain():
    """
    Even if binary P(tumor) = 1 - P(notumor) = 0.85 looks confident,
    uniform confusion across glioma/meningioma/pituitary yields high multiclass entropy
    and must trigger ABSTAIN (HIGH_UNCERTAINTY).
    """
    iqa = assess_image_quality(
        make_clear_radiograph_bytes(modality_style="brain_mri"),
        DiseaseType.brain_tumor,
    )
    # Softmax([0.70, 0.65, 0.0, 0.62]) -> p_notumor ~= 0.149, p_tumor ~= 0.851, H_multi ~= 0.975
    raw = make_mock_raw_output(
        DiseaseType.brain_tumor,
        logits=[0.70, 0.65, 0.0, 0.62],
        tta_flip_logits=[0.68, 0.64, 0.0, 0.61],
    )
    unc = assess_uncertainty(raw)
    decision = decide_selective_prediction(iqa, raw, unc)

    assert unc.p_positive is not None and unc.p_positive > 0.80
    assert unc.multiclass_entropy is not None and unc.multiclass_entropy > 0.90
    assert decision.prediction_status == PredictionStatus.ABSTAIN
    assert decision.abstain_reason == AbstainReason.HIGH_UNCERTAINTY
    assert decision.predicted_result is None
    assert decision.requires_radiologist_review is True


def test_tta_horizontal_flip_disagreement_triggers_abstain():
    iqa = assess_image_quality(make_clear_radiograph_bytes(), DiseaseType.bone_cancer)
    # Original confident positive, horizontally flipped flips to negative!
    raw = make_mock_raw_output(
        DiseaseType.bone_cancer,
        logits=[1.8, -0.5],
        tta_flip_logits=[-1.2, 1.4],
    )
    unc = assess_uncertainty(raw)
    decision = decide_selective_prediction(iqa, raw, unc)

    assert unc.tta_checked is True
    assert unc.tta_consistent is False
    assert unc.tta_label_agreement is False
    assert decision.prediction_status == PredictionStatus.ABSTAIN
    assert decision.abstain_reason == AbstainReason.HIGH_UNCERTAINTY
    assert decision.predicted_result is None
    assert decision.requires_radiologist_review is True


def test_invalid_model_output_nan_or_wrong_class_count_triggers_abstain():
    iqa = assess_image_quality(make_clear_radiograph_bytes(), DiseaseType.pneumonia)

    raw_nan = make_mock_raw_output(DiseaseType.pneumonia, logits=[float("nan"), 1.0])
    dec_nan = decide_selective_prediction(iqa, raw_nan, assess_uncertainty(raw_nan))
    assert dec_nan.prediction_status == PredictionStatus.ABSTAIN
    assert dec_nan.abstain_reason == AbstainReason.INVALID_MODEL_OUTPUT
    assert dec_nan.predicted_result is None
    assert dec_nan.requires_radiologist_review is True

    raw_wrong_len = make_mock_raw_output(DiseaseType.pneumonia, logits=[0.5])
    dec_len = decide_selective_prediction(iqa, raw_wrong_len, assess_uncertainty(raw_wrong_len))
    assert dec_len.prediction_status == PredictionStatus.ABSTAIN
    assert dec_len.abstain_reason == AbstainReason.INVALID_MODEL_OUTPUT


# ---------------------------------------------------------------------------
# API INTEGRATION TESTS: PREDICT, ABSTAIN, AI_FAILED, IDEMPOTENCY
# ---------------------------------------------------------------------------

def _upload_clear_exam(api_client, headers, disease_type="pneumonia"):
    style = "brain_mri" if disease_type == "brain_tumor" else "chest"
    res = api_client.post(
        "/api/v1/examinations/upload",
        headers=headers,
        data={"disease_type": disease_type, "patient_name": "Test Patient"},
        files={"image": ("scan.jpg", make_clear_radiograph_bytes(modality_style=style), "image/jpeg")},
    )
    assert res.status_code == 201
    return res.json()["id"]


def test_api_predict_and_idempotent_analyze(api_client):
    headers = login_headers(api_client, "faskes@puskesmas.id")
    exam_id = _upload_clear_exam(api_client, headers, "pneumonia")

    mock_out = make_mock_raw_output(DiseaseType.pneumonia, logits=[-1.4, 2.2])
    with patch("app.services.ai_engine.execute_model_inference", return_value=mock_out) as mock_exec:
        r1 = api_client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=headers)
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["status"] == ExaminationStatus.analyzed.value
        assert d1["prediction_status"] == PredictionStatus.PREDICT.value
        assert d1["ai_result"]["prediction_status"] == "PREDICT"
        assert d1["ai_result"]["predicted_result"] == "positive"
        assert d1["ai_result"]["probability"] > 0.90
        assert d1["ai_result"]["requires_radiologist_review"] is True
        assert mock_exec.call_count == 1

        # Second call to /analyze must be idempotent (does NOT re-run inference)
        r2 = api_client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=headers)
        assert r2.status_code == 200
        assert mock_exec.call_count == 1

    # Dedicated /prediction and /status endpoints match
    pred_res = api_client.get(f"/api/v1/examinations/{exam_id}/prediction", headers=headers)
    assert pred_res.status_code == 200
    assert pred_res.json()["prediction_status"] == "PREDICT"

    status_res = api_client.get(f"/api/v1/examinations/{exam_id}/status", headers=headers)
    assert status_res.status_code == 200
    st = status_res.json()
    assert st["status"] == "analyzed"
    assert st["image_quality"]["status"] == "PASS"
    assert st["ai_result"]["prediction_status"] == "PREDICT"
    assert st["assignment"]["status"] == "ASSIGNMENT_PENDING"


def test_api_abstain_keeps_exam_analyzed_and_eligible_for_review(api_client):
    headers = login_headers(api_client, "faskes@puskesmas.id")
    exam_id = _upload_clear_exam(api_client, headers, "bone_cancer")

    low_conf = make_mock_raw_output(DiseaseType.bone_cancer, logits=[0.15, 0.0])
    with patch("app.services.ai_engine.execute_model_inference", return_value=low_conf):
        res = api_client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=headers)

    assert res.status_code == 200
    body = res.json()
    # Exam status is ANALYZED while prediction_status is ABSTAIN (separate concerns!)
    assert body["status"] == "analyzed"
    assert body["prediction_status"] == "ABSTAIN"
    assert body["ai_result"]["prediction_status"] == "ABSTAIN"
    assert body["ai_result"]["predicted_result"] is None
    assert body["ai_result"]["probability"] is None
    assert body["ai_result"]["abstain_reason"] == "LOW_CONFIDENCE"
    assert body["ai_result"]["requires_radiologist_review"] is True
    assert body["ai_prediction"]["predicted_result"] is None
    assert body["ai_prediction"]["probability"] is None


def test_api_inference_failure_transitions_to_ai_failed_and_limits_retries(api_client):
    headers = login_headers(api_client, "faskes@puskesmas.id")
    exam_id = _upload_clear_exam(api_client, headers, "pneumonia")

    err = InferenceExecutionError("INFERENCE_RUNTIME_ERROR", "Simulated ONNX failure")
    with patch("app.services.ai_engine.execute_model_inference", side_effect=err):
        for _ in range(3):
            res = api_client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=headers)
            assert res.status_code == 200
            body = res.json()
            assert body["status"] == "ai_failed"
            assert body["prediction_status"] == "AI_FAILED"
            assert body["ai_prediction"] is None

        # 4th attempt exceeds MAX_INFERENCE_RETRIES (3)
        res_4th = api_client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=headers)
        assert res_4th.status_code == 429
        assert res_4th.json()["detail"]["error_code"] == "MAX_INFERENCE_RETRIES_EXCEEDED"
