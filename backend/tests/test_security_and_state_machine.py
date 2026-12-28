"""
Automated tests for Security, RBAC isolation, Authenticated Image Delivery,
State Machine Transition Enforcement, and Sanitized Audit Logging.
"""

from unittest.mock import patch
import pytest
from fastapi import HTTPException

from app.models.enums import DiseaseType, ExaminationStatus, PredictionResult, VerificationDecision
from app.services.state_machine import assert_valid_transition, can_transition
from tests.conftest import login_headers
from tests.helpers import make_blurry_image_bytes, make_clear_radiograph_bytes, make_mock_raw_output


# ---------------------------------------------------------------------------
# STATE MACHINE TRANSITION TESTS
# ---------------------------------------------------------------------------

def test_state_machine_permits_valid_transitions_and_blocks_invalid_ones():
    # Valid transitions
    assert can_transition(ExaminationStatus.uploaded, ExaminationStatus.processing) is True
    assert can_transition(ExaminationStatus.retake_required, ExaminationStatus.uploaded) is True
    assert can_transition(ExaminationStatus.processing, ExaminationStatus.analyzed) is True
    assert can_transition(ExaminationStatus.processing, ExaminationStatus.retake_required) is True
    assert can_transition(ExaminationStatus.processing, ExaminationStatus.ai_failed) is True
    assert can_transition(ExaminationStatus.analyzed, ExaminationStatus.verified) is True
    assert can_transition(ExaminationStatus.verified, ExaminationStatus.finalized) is True

    # Invalid transitions that violate safety-by-design
    invalid_pairs = [
        (ExaminationStatus.retake_required, ExaminationStatus.analyzed),
        (ExaminationStatus.retake_required, ExaminationStatus.verified),
        (ExaminationStatus.retake_required, ExaminationStatus.finalized),
        (ExaminationStatus.uploaded, ExaminationStatus.verified),
        (ExaminationStatus.uploaded, ExaminationStatus.finalized),
        (ExaminationStatus.analyzed, ExaminationStatus.finalized),
        (ExaminationStatus.ai_failed, ExaminationStatus.verified),
        (ExaminationStatus.ai_failed, ExaminationStatus.finalized),
        (ExaminationStatus.finalized, ExaminationStatus.uploaded),
        (ExaminationStatus.finalized, ExaminationStatus.verified),
        (ExaminationStatus.finalized, ExaminationStatus.retake_required),
    ]
    for src, dst in invalid_pairs:
        assert can_transition(src, dst) is False
        with pytest.raises(HTTPException) as exc_info:
            assert_valid_transition(src, dst)
        assert exc_info.value.status_code == 409


# ---------------------------------------------------------------------------
# SECURITY, RBAC, IMAGE ACCESS & SANITIZED AUDIT LOG TESTS
# ---------------------------------------------------------------------------

def test_medical_images_are_not_public_and_enforce_rbac(api_client):
    faskes1_h = login_headers(api_client, "faskes@puskesmas.id")

    # Register a second Faskes account to verify cross-tenant isolation
    api_client.post(
        "/api/v1/auth/register",
        json={
            "name": "Puskesmas Lain",
            "email": "faskes_other@puskesmas.id",
            "role": "faskes",
            "password": "password123",
        },
    )
    faskes2_h = login_headers(api_client, "faskes_other@puskesmas.id")
    andi_h = login_headers(api_client, "andi@radiologi.id")
    budi_h = login_headers(api_client, "budi@radiologi.id")

    # Upload an examination by Faskes 1
    up = api_client.post(
        "/api/v1/examinations/upload",
        headers=faskes1_h,
        data={
            "disease_type": DiseaseType.pneumonia.value,
            "medical_record_no": "RM-SECRET-99",
            "patient_name": "Pasien Rahasia",
            "birth_date": "1990-01-01",
        },
        files={"image": ("secret_cxr.jpg", make_clear_radiograph_bytes(), "image/jpeg")},
    )
    assert up.status_code == 201
    exam = up.json()
    exam_id = exam["id"]

    # Ensure raw filesystem path is NOT exposed in API payload
    serialized_str = str(exam)
    assert "/Users/" not in serialized_str
    assert "uploads/images/" not in serialized_str
    assert exam["image_path"].startswith(f"/api/v1/examinations/{exam_id}/images/")

    # Public /uploads mount MUST NOT be exposed by default
    pub_res = api_client.get("/uploads/images/pneumonia/chest_sample.jpg")
    assert pub_res.status_code == 404

    # Unauthenticated image fetch -> 401
    unauth = api_client.get(f"/api/v1/examinations/{exam_id}/images/active/content")
    assert unauth.status_code == 401

    # Owning Faskes -> 200
    owner_img = api_client.get(
        f"/api/v1/examinations/{exam_id}/images/active/content",
        headers=faskes1_h,
    )
    assert owner_img.status_code == 200
    assert owner_img.headers["content-type"] == "image/jpeg"

    # Another Faskes -> 403 on image, detail, analyze, retake, status, audit logs
    assert (
        api_client.get(f"/api/v1/examinations/{exam_id}/images/active/content", headers=faskes2_h).status_code
        == 403
    )
    assert api_client.get(f"/api/v1/examinations/{exam_id}", headers=faskes2_h).status_code == 403
    assert api_client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=faskes2_h).status_code == 403
    assert api_client.get(f"/api/v1/examinations/{exam_id}/status", headers=faskes2_h).status_code == 403

    # Unassigned radiologist -> 403
    assert (
        api_client.get(f"/api/v1/examinations/{exam_id}/images/active/content", headers=andi_h).status_code
        == 403
    )

    # Analyze & assign to dr. Andi -> dr. Andi gets 200, dr. Budi still gets 403
    mock_out = make_mock_raw_output(DiseaseType.pneumonia, logits=[-1.5, 2.3])
    with patch("app.services.ai_engine.execute_model_inference", return_value=mock_out):
        api_client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=faskes1_h)

    docs = api_client.get("/api/v1/auth/radiologists", headers=faskes1_h).json()
    andi_id = next(d["id"] for d in docs if d["email"] == "andi@radiologi.id")
    api_client.post(
        f"/api/v1/examinations/{exam_id}/assign",
        headers=faskes1_h,
        json={"mode": "manual", "radiologist_id": andi_id},
    )

    assert (
        api_client.get(f"/api/v1/examinations/{exam_id}/images/active/content", headers=andi_h).status_code
        == 200
    )
    assert (
        api_client.get(f"/api/v1/examinations/{exam_id}/images/active/content", headers=budi_h).status_code
        == 403
    )


def test_audit_trail_captures_full_lifecycle_without_pii_or_secrets(api_client):
    faskes_h = login_headers(api_client, "faskes@puskesmas.id")
    citra_h = login_headers(api_client, "citra@radiologi.id")
    docs = api_client.get("/api/v1/auth/radiologists", headers=faskes_h).json()
    citra_id = next(d["id"] for d in docs if d["email"] == "citra@radiologi.id")

    # Upload blurry -> retake clear -> analyze -> assign -> verify -> finalize
    up = api_client.post(
        "/api/v1/examinations/upload",
        headers=faskes_h,
        data={
            "disease_type": DiseaseType.pneumonia.value,
            "medical_record_no": "RM-AUDIT-PII-888",
            "patient_name": "SENSITIVE_PATIENT_NAME",
        },
        files={"image": ("blur.jpg", make_blurry_image_bytes(), "image/jpeg")},
    )
    exam_id = up.json()["id"]

    api_client.post(
        f"/api/v1/examinations/{exam_id}/retake",
        headers=faskes_h,
        files={"image": ("clear.jpg", make_clear_radiograph_bytes(), "image/jpeg")},
    )

    mock_out = make_mock_raw_output(DiseaseType.pneumonia, logits=[-1.5, 2.2])
    with patch("app.services.ai_engine.execute_model_inference", return_value=mock_out):
        api_client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=faskes_h)

    api_client.post(
        f"/api/v1/examinations/{exam_id}/assign",
        headers=faskes_h,
        json={"mode": "manual", "radiologist_id": citra_id},
    )
    api_client.post(
        f"/api/v1/radiologist/examinations/{exam_id}/verify",
        headers=citra_h,
        json={
            "decision": VerificationDecision.accept.value,
            "final_result": PredictionResult.positive.value,
            "notes": "Terkonfirmasi pneumonia.",
        },
    )
    api_client.post(f"/api/v1/examinations/{exam_id}/finalize", headers=faskes_h)

    # Re-analyzing a finalized exam MUST be rejected (409)
    reanalyze = api_client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=faskes_h)
    assert reanalyze.status_code == 409

    # Inspect audit trail
    logs_res = api_client.get(f"/api/v1/examinations/{exam_id}/audit-logs", headers=faskes_h)
    assert logs_res.status_code == 200
    logs = logs_res.json()
    actions = [entry["action"] for entry in logs]
    assert "EXAMINATION_UPLOADED" in actions
    assert "IMAGE_REPLACED" in actions
    assert "AI_INFERENCE_PREDICT" in actions
    assert "RADIOLOGIST_ASSIGNED" in actions
    assert "VERIFICATION_SUBMITTED" in actions
    assert "EXAMINATION_FINALIZED" in actions

    # Verify NO sensitive PII or credentials leaked into audit logs
    logs_blob = str(logs)
    assert "SENSITIVE_PATIENT_NAME" not in logs_blob
    assert "RM-AUDIT-PII-888" not in logs_blob
    assert "password123" not in logs_blob
