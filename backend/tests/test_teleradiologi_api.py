import importlib.util
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.main import app
from app.models.enums import (
    DiseaseType,
    ExaminationStatus,
    PredictionResult,
    PredictionStatus,
    UserRole,
    VerificationDecision,
)
from tests.helpers import make_clear_radiograph_bytes, mock_high_confidence_inference

client = TestClient(app)
HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None


def _maybe_mock_inference():
    """
    Gunakan ONNX Runtime nyata bila terpasang di environment; jika tidak tersedia
    (mis. environment lokal ringan), gunakan output inferensi deterministik termocking.
    """
    if HAS_ONNXRUNTIME:
        from contextlib import nullcontext
        return nullcontext()
    return patch(
        "app.services.ai_engine.execute_model_inference",
        side_effect=mock_high_confidence_inference,
    )


def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "examinations" in data["endpoints"]
    assert data["safety_pipeline"]["enabled"] is True


def test_auth_login_faskes_success():
    response = client.post("/api/v1/auth/login", json={
        "email": "faskes@puskesmas.id",
        "password": "password123",
    })
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["role"] == UserRole.faskes.value
    assert data["email"] == "faskes@puskesmas.id"


def test_auth_login_invalid():
    response = client.post("/api/v1/auth/login", json={
        "email": "faskes@puskesmas.id",
        "password": "wrongpassword",
    })
    assert response.status_code == 401


def test_auth_register_and_login():
    reg_res = client.post("/api/v1/auth/register", json={
        "name": "Klinik Baru",
        "email": "klinikbaru",
        "role": "faskes",
        "password": "secret123",
    })
    assert reg_res.status_code == 201
    assert reg_res.json()["email"] == "klinikbaru"

    login_res = client.post("/api/v1/auth/login", json={
        "email": "klinikbaru",
        "password": "secret123",
    })
    assert login_res.status_code == 200
    assert login_res.json()["name"] == "Klinik Baru"


def test_list_radiologists():
    login_res = client.post("/api/v1/auth/login", json={
        "email": "faskes@puskesmas.id",
        "password": "password123",
    })
    token = login_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    response = client.get("/api/v1/auth/radiologists", headers=headers)
    assert response.status_code == 200
    docs = response.json()
    assert len(docs) == 3
    doc_emails = [d["email"] for d in docs]
    assert "andi@radiologi.id" in doc_emails
    assert "budi@radiologi.id" in doc_emails
    assert "citra@radiologi.id" in doc_emails
    assert all("experience_years" in d and "pending_queue_count" in d for d in docs)


def test_drafts_lifecycle():
    login_res = client.post("/api/v1/auth/login", json={
        "email": "faskes@puskesmas.id",
        "password": "password123",
    })
    headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

    create_res = client.post(
        "/api/v1/drafts/",
        headers=headers,
        data={
            "disease_type": DiseaseType.pneumonia.value,
            "medical_record_no": "RM-99901",
            "patient_name": "Pasien Draft",
            "birth_day": "01",
            "birth_month": "05",
            "birth_year": "2000",
            "gender": "Perempuan",
            "symptoms": "Batuk 3 hari",
        },
    )
    assert create_res.status_code == 201
    draft_id = create_res.json()["id"]

    list_res = client.get("/api/v1/drafts/?disease_type=pneumonia", headers=headers)
    assert list_res.status_code == 200
    assert any(d["id"] == draft_id and d["patient_name"] == "Pasien Draft" for d in list_res.json())

    del_res = client.delete(f"/api/v1/drafts/{draft_id}", headers=headers)
    assert del_res.status_code == 204


def test_end_to_end_flow_examination():
    """
    PENGUJIAN ALUR LENGKAP END-TO-END:
    1. Faskes upload citra layak & disease_type -> status: uploaded (IQA PASS)
    2. AI Trigger Analysis -> status: analyzed, tersimpan di ai_predictions
    3. Automatic Assignment -> Otomatis diarahkan ke dokter dengan antrean tersedikit
    4. Dokter tertugas login & cek worklist
    5. Dokter verifikasi (decision: accept, final_result: positive) -> status: verified
    6. Faskes finalize -> status: finalized
    """
    faskes_login = client.post("/api/v1/auth/login", json={
        "email": "faskes@puskesmas.id",
        "password": "password123",
    })
    faskes_headers = {"Authorization": f"Bearer {faskes_login.json()['access_token']}"}

    # Citra radiografi grayscale sintetis terstruktur (lolos Gate 1 IQA)
    img_bytes = make_clear_radiograph_bytes(size=(384, 384), modality_style="bone")

    # 1. UPLOAD PEMERIKSAAN
    upload_res = client.post(
        "/api/v1/examinations/upload",
        headers=faskes_headers,
        data={"disease_type": DiseaseType.bone_cancer.value},
        files={"image": ("sample_bone.jpg", img_bytes, "image/jpeg")},
    )
    assert upload_res.status_code == 201
    exam_data = upload_res.json()
    exam_id = exam_data["id"]
    assert exam_data["status"] == ExaminationStatus.uploaded.value
    assert exam_data["image_quality"]["quality_status"] == "PASS"

    # 2. TRIGGER AI ANALYSIS (deterministik melalui safety gates)
    with patch(
        "app.services.ai_engine.execute_model_inference",
        side_effect=mock_high_confidence_inference,
    ):
        analyze_res = client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=faskes_headers)
    assert analyze_res.status_code == 200
    analyzed_data = analyze_res.json()
    assert analyzed_data["status"] == ExaminationStatus.analyzed.value
    assert analyzed_data["prediction_status"] == PredictionStatus.PREDICT.value
    assert analyzed_data["ai_prediction"] is not None
    assert analyzed_data["ai_prediction"]["probability"] > 0
    assert analyzed_data["ai_prediction"]["inference_ms"] < 10000

    # 3. AUTOMATIC LOAD BALANCING ASSIGNMENT
    assign_res = client.post(
        f"/api/v1/examinations/{exam_id}/assign",
        headers=faskes_headers,
        json={"mode": "automatic"},
    )
    assert assign_res.status_code == 200
    assigned_data = assign_res.json()
    assert assigned_data["assigned_radiologist_id"] is not None
    assert assigned_data["assigned_at"] is not None

    docs = client.get("/api/v1/auth/radiologists", headers=faskes_headers).json()
    rad_email = next(d["email"] for d in docs if d["id"] == assigned_data["assigned_radiologist_id"])

    # 4. Dokter LOGIN & CEK WORKLIST
    rad_login = client.post("/api/v1/auth/login", json={
        "email": rad_email,
        "password": "password123",
    })
    rad_headers = {"Authorization": f"Bearer {rad_login.json()['access_token']}"}

    worklist_res = client.get("/api/v1/radiologist/worklist", headers=rad_headers)
    assert worklist_res.status_code == 200
    worklist_ids = [w["id"] for w in worklist_res.json()]
    assert exam_id in worklist_ids

    # 5. Dokter VERIFIKASI
    verify_res = client.post(
        f"/api/v1/radiologist/examinations/{exam_id}/verify",
        headers=rad_headers,
        json={
            "decision": VerificationDecision.accept.value,
            "final_result": PredictionResult.positive.value,
            "notes": "Lesi litik terkonfirmasi pada korteks tulang.",
        },
    )
    assert verify_res.status_code == 200
    verified_data = verify_res.json()
    assert verified_data["status"] == ExaminationStatus.verified.value
    assert verified_data["verification"]["decision"] == VerificationDecision.accept.value
    assert verified_data["verification"]["final_result"] == PredictionResult.positive.value

    # 6. Faskes FINALIZE
    finalize_res = client.post(f"/api/v1/examinations/{exam_id}/finalize", headers=faskes_headers)
    assert finalize_res.status_code == 200
    final_data = finalize_res.json()
    assert final_data["status"] == ExaminationStatus.finalized.value


def test_dashboard_stats():
    faskes_login = client.post("/api/v1/auth/login", json={
        "email": "faskes@puskesmas.id",
        "password": "password123",
    })
    headers = {"Authorization": f"Bearer {faskes_login.json()['access_token']}"}

    res = client.get("/api/v1/dashboard/stats", headers=headers)
    assert res.status_code == 200
    stats = res.json()
    assert stats["total_examinations"] >= 5
    assert stats["active_radiologists_count"] == 3
    assert len(stats["doctor_workloads"]) == 3
    assert "bone_cancer" in stats["examinations_by_disease"]
    assert "total_retake_required" in stats
    assert "total_abstained" in stats


def test_brain_tumor_pipeline_inference():
    """Menguji endpoint upload + analyze pada brain_tumor melalui safety pipeline."""
    faskes_login = client.post("/api/v1/auth/login", json={
        "email": "faskes@puskesmas.id",
        "password": "password123",
    })
    headers = {"Authorization": f"Bearer {faskes_login.json()['access_token']}"}

    img_bytes = make_clear_radiograph_bytes(size=(256, 256), modality_style="brain_mri")
    upload_res = client.post(
        "/api/v1/examinations/upload",
        headers=headers,
        data={
            "disease_type": DiseaseType.brain_tumor.value,
            "medical_record_no": "RM-BT-01",
            "patient_name": "Pasien MRI Otak",
        },
        files=[("files", ("mri_test.jpg", img_bytes, "image/jpeg"))],
    )
    assert upload_res.status_code == 201
    exam_id = upload_res.json()["id"]

    with _maybe_mock_inference():
        analyze_res = client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=headers)
    assert analyze_res.status_code == 200
    ai_pred = analyze_res.json()["ai_prediction"]
    assert ai_pred is not None
    assert ai_pred["model_version"] == "resnet18-v1.0.0"
    assert ai_pred["inference_ms"] < 10000


def test_bone_cancer_pipeline_inference():
    """Menguji endpoint upload + analyze pada bone_cancer melalui safety pipeline."""
    faskes_login = client.post("/api/v1/auth/login", json={
        "email": "faskes@puskesmas.id",
        "password": "password123",
    })
    headers = {"Authorization": f"Bearer {faskes_login.json()['access_token']}"}

    img_bytes = make_clear_radiograph_bytes(size=(256, 256), modality_style="bone")
    upload_res = client.post(
        "/api/v1/examinations/upload",
        headers=headers,
        data={
            "disease_type": DiseaseType.bone_cancer.value,
            "medical_record_no": "RM-BC-01",
            "patient_name": "Pasien X-Ray Tulang",
        },
        files=[("files", ("xray_bone_test.jpg", img_bytes, "image/jpeg"))],
    )
    assert upload_res.status_code == 201
    exam_id = upload_res.json()["id"]

    with _maybe_mock_inference():
        analyze_res = client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=headers)
    assert analyze_res.status_code == 200
    ai_pred = analyze_res.json()["ai_prediction"]
    assert ai_pred is not None
    assert ai_pred["model_version"] == "efficientnet_b0-v1.0.0"
    assert ai_pred["inference_ms"] < 10000


def test_pneumonia_pipeline_inference():
    """Menguji endpoint upload + analyze pada pneumonia melalui safety pipeline."""
    faskes_login = client.post("/api/v1/auth/login", json={
        "email": "faskes@puskesmas.id",
        "password": "password123",
    })
    headers = {"Authorization": f"Bearer {faskes_login.json()['access_token']}"}

    img_bytes = make_clear_radiograph_bytes(size=(256, 256), modality_style="chest")
    upload_res = client.post(
        "/api/v1/examinations/upload",
        headers=headers,
        data={
            "disease_type": DiseaseType.pneumonia.value,
            "medical_record_no": "RM-PN-01",
            "patient_name": "Pasien Chest X-Ray",
        },
        files=[("files", ("chest_test.jpg", img_bytes, "image/jpeg"))],
    )
    assert upload_res.status_code == 201
    exam_id = upload_res.json()["id"]

    with _maybe_mock_inference():
        analyze_res = client.post(f"/api/v1/examinations/{exam_id}/analyze", headers=headers)
    assert analyze_res.status_code == 200
    ai_pred = analyze_res.json()["ai_prediction"]
    assert ai_pred is not None
    assert ai_pred["model_version"] == "resnet50-v1.0.0"
    assert ai_pred["inference_ms"] < 10000
