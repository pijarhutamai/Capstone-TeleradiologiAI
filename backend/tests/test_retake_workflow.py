"""
Automated tests for the RETAKE_REQUIRED workflow:
- Failed IQA -> RETAKE_REQUIRED (no AI inference run, no diagnostic prediction saved)
- Assignment blocked while RETAKE_REQUIRED
- Replacement image preserves previous upload records for audit on the SAME examination
- Second bad retake stays RETAKE_REQUIRED
- Clear replacement image resets to uploaded and allows inference to succeed
"""

from unittest.mock import patch

from app.models.enums import DiseaseType, ExaminationStatus, ImageQualityStatus, PredictionStatus
from tests.conftest import login_headers
from tests.helpers import (
    make_blurry_image_bytes,
    make_clear_radiograph_bytes,
    make_dark_image_bytes,
    make_mock_raw_output,
)


def test_failed_iqa_blocks_inference_and_assignment_until_successful_retake(api_client):
    faskes_headers = login_headers(api_client, "faskes@puskesmas.id")

    # 1. Upload blurry image -> immediately flagged RETAKE_REQUIRED
    upload_res = api_client.post(
        "/api/v1/examinations/upload",
        headers=faskes_headers,
        data={
            "disease_type": DiseaseType.pneumonia.value,
            "medical_record_no": "RM-RETAKE-01",
            "patient_name": "Pasien Retake",
        },
        files={"image": ("blurry_cxr.jpg", make_blurry_image_bytes(), "image/jpeg")},
    )
    assert upload_res.status_code == 201
    created = upload_res.json()
    exam_id = created["id"]
    assert created["status"] == ExaminationStatus.retake_required.value
    assert created["image_quality_status"] == ImageQualityStatus.FAIL.value
    assert created["prediction_status"] == PredictionStatus.RETAKE_REQUIRED.value
    assert created["image_quality"]["allow_inference"] is False
    assert created["image_quality"]["failure_reason"] == "IMAGE_TOO_BLURRY"
    assert created["ai_result"]["prediction_status"] == "RETAKE_REQUIRED"
    assert created["ai_result"]["predicted_result"] is None
    assert created["ai_result"]["probability"] is None
    assert created["ai_result"]["requires_radiologist_review"] is False
    assert created["ai_prediction"] is None
    assert created["retake_allowed"] is True

    # 2. Calling /analyze MUST NOT invoke AI inference and must stay RETAKE_REQUIRED
    with patch("app.services.ai_engine.execute_model_inference") as spy_infer:
        analyze_blocked = api_client.post(
            f"/api/v1/examinations/{exam_id}/analyze",
            headers=faskes_headers,
        )
        assert analyze_blocked.status_code == 200
        blocked_body = analyze_blocked.json()
        assert blocked_body["status"] == "retake_required"
        assert blocked_body["prediction_status"] == "RETAKE_REQUIRED"
        assert blocked_body["ai_prediction"] is None
        assert spy_infer.call_count == 0

    # 3. Attempting radiologist assignment while RETAKE_REQUIRED must be rejected
    assign_blocked = api_client.post(
        f"/api/v1/examinations/{exam_id}/assign",
        headers=faskes_headers,
        json={"mode": "automatic"},
    )
    assert assign_blocked.status_code == 400
    assert assign_blocked.json()["detail"]["error_code"] == "RETAKE_REQUIRED_BEFORE_ASSIGNMENT"

    # 4. Upload a second bad image (too dark) -> stays RETAKE_REQUIRED, same exam_id, attempt #2
    retake_dark = api_client.post(
        f"/api/v1/examinations/{exam_id}/retake",
        headers=faskes_headers,
        files={"image": ("dark_cxr.jpg", make_dark_image_bytes(), "image/jpeg")},
    )
    assert retake_dark.status_code == 200
    dark_body = retake_dark.json()
    assert dark_body["id"] == exam_id
    assert dark_body["status"] == "retake_required"
    assert dark_body["image_quality"]["failure_reason"] == "IMAGE_TOO_DARK"
    assert dark_body["image_attempts_count"] == 2

    # 5. Corrupted upload on /retake -> HTTP 400, does not break exam
    retake_bad = api_client.post(
        f"/api/v1/examinations/{exam_id}/retake",
        headers=faskes_headers,
        files={"image": ("corrupt.jpg", b"not-a-jpeg", "image/jpeg")},
    )
    assert retake_bad.status_code == 400
    assert retake_bad.json()["detail"]["failure_reason"] == "CORRUPTED_IMAGE"

    # 6. Upload a clear replacement image -> transitions retake_required -> uploaded
    retake_ok = api_client.post(
        f"/api/v1/examinations/{exam_id}/retake",
        headers=faskes_headers,
        files={"image": ("clear_cxr.jpg", make_clear_radiograph_bytes(), "image/jpeg")},
    )
    assert retake_ok.status_code == 200
    ok_body = retake_ok.json()
    assert ok_body["id"] == exam_id
    assert ok_body["status"] == "uploaded"
    assert ok_body["image_quality_status"] == "PASS"
    assert ok_body["prediction_status"] == "PENDING"
    assert ok_body["image_attempts_count"] == 3

    # 7. Verify all 3 upload attempts are preserved for audit, with only attempt #3 active
    hist_res = api_client.get(f"/api/v1/examinations/{exam_id}/images", headers=faskes_headers)
    assert hist_res.status_code == 200
    images = hist_res.json()
    assert len(images) == 3
    assert [img["attempt_number"] for img in images] == [1, 2, 3]
    assert [img["is_active"] for img in images] == [False, False, True]
    assert [img["quality_status"] for img in images] == ["FAIL", "FAIL", "PASS"]
    assert images[0]["failure_reason"] == "IMAGE_TOO_BLURRY"
    assert images[1]["failure_reason"] == "IMAGE_TOO_DARK"
    assert images[2]["failure_reason"] is None

    # Verify /quality and /quality-check endpoints on the active image
    q_get = api_client.get(f"/api/v1/examinations/{exam_id}/quality", headers=faskes_headers)
    assert q_get.status_code == 200
    assert q_get.json()["quality_status"] == "PASS"

    q_post = api_client.post(f"/api/v1/examinations/{exam_id}/quality-check", headers=faskes_headers)
    assert q_post.status_code == 200
    assert q_post.json()["quality_status"] == "PASS"
    assert q_post.json()["allow_inference"] is True

    # 8. Now /analyze runs cleanly on attempt #3 and links AIPrediction to active image id
    mock_out = make_mock_raw_output(DiseaseType.pneumonia, logits=[-1.5, 2.3])
    with patch("app.services.ai_engine.execute_model_inference", return_value=mock_out):
        analyzed_res = api_client.post(
            f"/api/v1/examinations/{exam_id}/analyze",
            headers=faskes_headers,
        )
    assert analyzed_res.status_code == 200
    analyzed = analyzed_res.json()
    assert analyzed["status"] == "analyzed"
    assert analyzed["prediction_status"] == "PREDICT"
    assert analyzed["ai_prediction"]["examination_image_id"] == images[2]["id"]
    assert analyzed["retake_allowed"] is False


def test_retake_with_auto_analyze_executes_pipeline_immediately(api_client):
    faskes_headers = login_headers(api_client, "faskes@puskesmas.id")

    up = api_client.post(
        "/api/v1/examinations/upload",
        headers=faskes_headers,
        data={"disease_type": DiseaseType.bone_cancer.value},
        files={"image": ("blur_bone.jpg", make_blurry_image_bytes(), "image/jpeg")},
    )
    assert up.status_code == 201
    exam_id = up.json()["id"]
    assert up.json()["status"] == "retake_required"

    mock_out = make_mock_raw_output(DiseaseType.bone_cancer, logits=[2.1, -1.2])
    with patch("app.services.ai_engine.execute_model_inference", return_value=mock_out):
        retake_res = api_client.post(
            f"/api/v1/examinations/{exam_id}/retake",
            headers=faskes_headers,
            data={"auto_analyze": "true"},
            files={"image": ("clear_bone.jpg", make_clear_radiograph_bytes(), "image/jpeg")},
        )

    assert retake_res.status_code == 200
    body = retake_res.json()
    assert body["status"] == "analyzed"
    assert body["prediction_status"] == "PREDICT"
    assert body["ai_result"]["predicted_result"] == "positive"
