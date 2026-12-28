"""
Automated tests for Radiologist Assignment (Manual & Automatic Least Queue),
Verification (ACCEPT, MODIFY, REJECT) on both PREDICT and ABSTAIN cases,
historical AI output preservation, and Faskes finalization & final result retrieval.
"""

from unittest.mock import patch

from app.models.enums import (
    DiseaseType,
    ExaminationStatus,
    PredictionResult,
    PredictionStatus,
    VerificationDecision,
)
from tests.conftest import login_headers
from tests.helpers import make_clear_radiograph_bytes, make_mock_raw_output


def _create_and_analyze_exam(api_client, faskes_headers, disease_type: DiseaseType, logits, tta_logits=None):
    style = "brain_mri" if disease_type == DiseaseType.brain_tumor else "chest"
    up = api_client.post(
        "/api/v1/examinations/upload",
        headers=faskes_headers,
        data={"disease_type": disease_type.value, "patient_name": "Pasien Verifikasi"},
        files={"image": ("scan.jpg", make_clear_radiograph_bytes(modality_style=style), "image/jpeg")},
    )
    assert up.status_code == 201
    exam_id = up.json()["id"]

    mock_out = make_mock_raw_output(
        disease_type,
        logits=logits,
        tta_flip_logits=tta_logits if tta_logits is not None else logits,
    )
    with patch("app.services.ai_engine.execute_model_inference", return_value=mock_out):
        an = api_client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=faskes_headers)
    assert an.status_code == 200
    return exam_id, an.json()


def _get_radiologist_id_by_email(api_client, faskes_headers, email: str) -> int:
    docs = api_client.get("/api/v1/auth/radiologists", headers=faskes_headers).json()
    return next(d["id"] for d in docs if d["email"] == email)


def test_predict_accept_and_finalize_flow(api_client):
    faskes_h = login_headers(api_client, "faskes@puskesmas.id")
    citra_h = login_headers(api_client, "citra@radiologi.id")
    citra_id = _get_radiologist_id_by_email(api_client, faskes_h, "citra@radiologi.id")

    exam_id, analyzed = _create_and_analyze_exam(
        api_client, faskes_h, DiseaseType.pneumonia, logits=[-1.8, 2.4]
    )
    assert analyzed["prediction_status"] == PredictionStatus.PREDICT.value
    assert analyzed["ai_result"]["predicted_result"] == "positive"

    # Cannot finalize before radiologist verification
    premature = api_client.post(f"/api/v1/examinations/{exam_id}/finalize", headers=faskes_h)
    assert premature.status_code == 400

    # Assign manually to dr. Citra
    assign_res = api_client.post(
        f"/api/v1/examinations/{exam_id}/assign",
        headers=faskes_h,
        json={"mode": "manual", "radiologist_id": citra_id},
    )
    assert assign_res.status_code == 200
    assert assign_res.json()["assignment"]["status"] == "ASSIGNED"
    assert assign_res.json()["assignment"]["method"] == "MANUAL"

    # Radiologist ACCEPT
    ver_res = api_client.post(
        f"/api/v1/radiologist/examinations/{exam_id}/verify",
        headers=citra_h,
        json={
            "decision": VerificationDecision.accept.value,
            "final_result": PredictionResult.positive.value,
            "notes": "Infiltrat paru basal kanan jelas, sejalan dengan skrining AI.",
        },
    )
    assert ver_res.status_code == 200
    assert ver_res.json()["status"] == ExaminationStatus.verified.value

    # Faskes FINALIZE
    fin_res = api_client.post(f"/api/v1/examinations/{exam_id}/finalize", headers=faskes_h)
    assert fin_res.status_code == 200
    assert fin_res.json()["status"] == ExaminationStatus.finalized.value

    # Authorized Faskes retrieves final result
    final_result_res = api_client.get(f"/api/v1/examinations/{exam_id}/result", headers=faskes_h)
    assert final_result_res.status_code == 200
    fr = final_result_res.json()
    assert fr["is_finalized"] is True
    assert fr["final_clinical_result"] == "positive"
    assert fr["radiologist_decision"] == "accept"
    assert fr["ai_result"]["prediction_status"] == "PREDICT"


def test_predict_modify_preserves_original_ai_prediction(api_client):
    faskes_h = login_headers(api_client, "faskes@puskesmas.id")
    budi_h = login_headers(api_client, "budi@radiologi.id")
    budi_id = _get_radiologist_id_by_email(api_client, faskes_h, "budi@radiologi.id")

    exam_id, analyzed = _create_and_analyze_exam(
        api_client, faskes_h, DiseaseType.bone_cancer, logits=[2.2, -1.5]
    )
    orig_prob = analyzed["ai_prediction"]["probability"]
    assert analyzed["ai_prediction"]["predicted_result"] == "positive"

    api_client.post(
        f"/api/v1/examinations/{exam_id}/assign",
        headers=faskes_h,
        json={"mode": "manual", "radiologist_id": budi_id},
    )

    # Modify without notes -> rejected
    empty_notes = api_client.post(
        f"/api/v1/radiologist/examinations/{exam_id}/verify",
        headers=budi_h,
        json={
            "decision": VerificationDecision.modify.value,
            "final_result": PredictionResult.negative.value,
            "notes": "   ",
        },
    )
    assert empty_notes.status_code == 400

    # Radiologist MODIFY to negative -> original AI positive output MUST stay untouched!
    mod_res = api_client.post(
        f"/api/v1/radiologist/examinations/{exam_id}/verify",
        headers=budi_h,
        json={
            "decision": VerificationDecision.modify.value,
            "final_result": PredictionResult.negative.value,
            "notes": "Kalus fraktur lama menyerupai lesi; bukan keganasan tulang.",
        },
    )
    assert mod_res.status_code == 200
    body = mod_res.json()
    assert body["verification"]["decision"] == "modify"
    assert body["verification"]["final_result"] == "negative"
    # Historical AI output untouched!
    assert body["ai_prediction"]["predicted_result"] == "positive"
    assert body["ai_prediction"]["probability"] == orig_prob


def test_predict_reject_saves_rejection_reason_and_preserves_ai(api_client):
    faskes_h = login_headers(api_client, "faskes@puskesmas.id")
    andi_h = login_headers(api_client, "andi@radiologi.id")
    andi_id = _get_radiologist_id_by_email(api_client, faskes_h, "andi@radiologi.id")

    exam_id, _ = _create_and_analyze_exam(
        api_client, faskes_h, DiseaseType.pneumonia, logits=[-1.6, 2.1]
    )
    api_client.post(
        f"/api/v1/examinations/{exam_id}/assign",
        headers=faskes_h,
        json={"mode": "manual", "radiologist_id": andi_id},
    )

    # Empty rejection reason must fail
    bad_rej = api_client.post(
        f"/api/v1/radiologist/examinations/{exam_id}/verify",
        headers=andi_h,
        json={
            "decision": VerificationDecision.reject.value,
            "final_result": PredictionResult.negative.value,
            "notes": "",
        },
    )
    assert bad_rej.status_code == 400

    rej_res = api_client.post(
        f"/api/v1/radiologist/examinations/{exam_id}/verify",
        headers=andi_h,
        json={
            "decision": VerificationDecision.reject.value,
            "final_result": PredictionResult.negative.value,
            "notes": "Menolak saran AI: bayangan artefak pakaian bukan infiltrat pneumonia.",
        },
    )
    assert rej_res.status_code == 200
    body = rej_res.json()
    assert body["verification"]["decision"] == "reject"
    assert "artefak" in body["verification"]["notes"]
    assert body["ai_prediction"]["predicted_result"] == "positive"


def test_abstain_case_assigns_automatically_and_supports_manual_radiologist_review(api_client):
    faskes_h = login_headers(api_client, "faskes@puskesmas.id")

    # Borderline logits on Brain MRI -> ABSTAIN (LOW_CONFIDENCE)
    exam_id, analyzed = _create_and_analyze_exam(
        api_client,
        faskes_h,
        DiseaseType.brain_tumor,
        logits=[0.1, 0.0, 0.25, 0.05],
    )
    assert analyzed["status"] == "analyzed"
    assert analyzed["prediction_status"] == "ABSTAIN"
    assert analyzed["ai_result"]["predicted_result"] is None
    assert analyzed["ai_result"]["probability"] is None

    # Automatic assignment (Least Queue) MUST succeed for ABSTAIN cases
    assign_res = api_client.post(
        f"/api/v1/examinations/{exam_id}/assign",
        headers=faskes_h,
        json={"mode": "automatic"},
    )
    assert assign_res.status_code == 200
    assigned = assign_res.json()
    assert assigned["assignment"]["status"] == "ASSIGNED"
    assert assigned["assignment"]["method"] == "AUTOMATIC"
    assigned_id = assigned["assigned_radiologist_id"]

    # Login as the assigned radiologist
    docs = api_client.get("/api/v1/auth/radiologists", headers=faskes_h).json()
    rad_email = next(d["email"] for d in docs if d["id"] == assigned_id)
    rad_h = login_headers(api_client, rad_email)

    # Appears in radiologist worklist with prediction_status=ABSTAIN and predicted_result=None
    wl = api_client.get(
        "/api/v1/radiologist/worklist?prediction_status_filter=ABSTAIN",
        headers=rad_h,
    )
    assert wl.status_code == 200
    wl_match = next(item for item in wl.json() if item["id"] == exam_id)
    assert wl_match["prediction_status"] == "ABSTAIN"
    assert wl_match["predicted_result"] is None
    assert wl_match["requires_radiologist_review"] is True

    # Radiologist can fetch original image securely to inspect manually
    img_res = api_client.get(
        f"/api/v1/examinations/{exam_id}/images/active/content",
        headers=rad_h,
    )
    assert img_res.status_code == 200
    assert img_res.headers["content-type"] == "image/jpeg"

    # Radiologist completes independent manual clinical determination
    ver_res = api_client.post(
        f"/api/v1/radiologist/examinations/{exam_id}/verify",
        headers=rad_h,
        json={
            "decision": VerificationDecision.modify.value,
            "final_result": PredictionResult.positive.value,
            "notes": "Telaah mandiri radiolog atas kasus ABSTAIN: tampak massa intraaksial mencurigakan.",
        },
    )
    assert ver_res.status_code == 200
    verified = ver_res.json()
    assert verified["status"] == "verified"
    assert verified["ai_prediction"]["prediction_status"] == "ABSTAIN"
    assert verified["ai_prediction"]["predicted_result"] is None
    assert verified["verification"]["final_result"] == "positive"

    # Faskes finalizes & reads final result
    fin = api_client.post(f"/api/v1/examinations/{exam_id}/finalize", headers=faskes_h)
    assert fin.status_code == 200
    res_out = api_client.get(f"/api/v1/examinations/{exam_id}/result", headers=faskes_h).json()
    assert res_out["is_finalized"] is True
    assert res_out["ai_result"]["prediction_status"] == "ABSTAIN"
    assert res_out["ai_result"]["predicted_result"] is None
    assert res_out["final_clinical_result"] == "positive"
