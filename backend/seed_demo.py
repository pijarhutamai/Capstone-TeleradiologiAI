import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from PIL import Image, ImageDraw

from app.core.database import SessionLocal, Base, engine
from app.core.safety_config import get_expected_modality
from app.core.security import hash_password
from app.core.config import settings
from app.models.user import User
from app.models.examination import Examination
from app.models.examination_image import ExaminationImage
from app.models.ai_prediction import AIPrediction
from app.models.verification import Verification
from app.models.draft import Draft
from app.models.audit_log import AuditLog  # noqa: F401
from app.models.enums import (
    UserRole,
    DiseaseType,
    ExaminationStatus,
    ImageQualityStatus,
    PredictionResult,
    PredictionStatus,
    VerificationDecision,
)
from app.services.image_quality_service import assess_image_quality
from app.services.storage import compute_sha256


def create_sample_image(folder_name: str, file_name: str, label_text: str) -> str:
    """Membuat citra radiografi grayscale dummy yang terstruktur untuk demo."""
    target_dir = os.path.join(settings.UPLOAD_DIR, "images", folder_name)
    os.makedirs(target_dir, exist_ok=True)
    file_path = os.path.join(target_dir, file_name)

    img = Image.new("RGB", (400, 400), color=(30, 30, 30))
    d = ImageDraw.Draw(img)
    # Pola anatomis sintetis bernuansa grayscale agar memiliki kontras & ketajaman realistis
    d.rectangle([30, 30, 370, 370], fill=(80, 80, 80), outline=(180, 180, 180), width=4)
    for step in range(50, 350, 20):
        d.line([(45, step), (355, step)], fill=(125, 125, 125), width=2)
        d.line([(step, 45), (step, 355)], fill=(105, 105, 105), width=1)
    d.ellipse([105, 105, 295, 295], fill=(145, 145, 145), outline=(220, 220, 220), width=4)
    d.ellipse([155, 155, 245, 245], fill=(60, 60, 60), outline=(200, 200, 200), width=3)
    d.text((80, 12), f"CITRA: {label_text.upper()}", fill=(235, 235, 235))
    img.save(file_path, "JPEG", quality=92)

    return f"images/{folder_name}/{file_name}"


def _attach_seeded_image(
    db,
    exam: Examination,
    rel_path: str,
    uploader_id: int,
    uploaded_at: datetime,
) -> ExaminationImage:
    full_path = Path(settings.UPLOAD_DIR) / rel_path
    raw_bytes = full_path.read_bytes()
    iqa = assess_image_quality(raw_bytes, exam.disease_type)
    img_row = ExaminationImage(
        examination_id=exam.id,
        attempt_number=1,
        original_filename=full_path.name,
        image_path=rel_path,
        mime_type="image/jpeg",
        file_size=len(raw_bytes),
        sha256_hash=compute_sha256(raw_bytes),
        image_width=iqa.width or 400,
        image_height=iqa.height or 400,
        expected_modality=get_expected_modality(exam.disease_type).value,
        declared_modality=get_expected_modality(exam.disease_type).value,
        quality_status=ImageQualityStatus.PASS,
        quality_score=iqa.quality_score,
        failure_reason=None,
        quality_details=iqa.to_dict(),
        inference_attempts=1,
        is_active=True,
        uploaded_by=uploader_id,
        uploaded_at=uploaded_at,
    )
    db.add(img_row)
    db.flush()
    return img_row


def seed():
    print("--- [SEEDING DATABASE TELERADIOLOGI AI (SAFETY-BY-DESIGN SCHEMA)] ---")
    if settings.ENVIRONMENT != "development":
        raise RuntimeError("Seeder hanya boleh dijalankan saat ENVIRONMENT=development")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    default_pw_hash = hash_password("password123")

    # 1. SEED TABEL USERS (faskes & radiologist)
    faskes = User(
        name="Puskesmas Daerah 3T",
        email="faskes@puskesmas.id",
        password_hash=default_pw_hash,
        role=UserRole.faskes,
        experience_years=0,
    )

    dr_andi = User(
        name="dr. Andi Pratama, Sp.Rad",
        email="andi@radiologi.id",
        password_hash=default_pw_hash,
        role=UserRole.radiologist,
        experience_years=8,
    )
    dr_budi = User(
        name="dr. Budi Santoso, Sp.Rad",
        email="budi@radiologi.id",
        password_hash=default_pw_hash,
        role=UserRole.radiologist,
        experience_years=5,
    )
    dr_citra = User(
        name="dr. Citra Lestari, Sp.Rad",
        email="citra@radiologi.id",
        password_hash=default_pw_hash,
        role=UserRole.radiologist,
        experience_years=3,
    )

    db.add_all([faskes, dr_andi, dr_budi, dr_citra])
    db.commit()
    db.refresh(faskes)
    db.refresh(dr_andi)
    db.refresh(dr_budi)
    db.refresh(dr_citra)

    # 2. SEED CITRA MEDIS
    img_bone = create_sample_image("bone_cancer", "bone_sample.jpg", "Bone X-Ray")
    img_lung = create_sample_image("pneumonia", "chest_sample.jpg", "Chest X-Ray")
    img_brain = create_sample_image("brain_tumor", "brain_sample.jpg", "Brain MRI")

    now = datetime.now(timezone.utc)

    # 3. SEED TABEL EXAMINATIONS, EXAMINATION_IMAGES, AI_PREDICTIONS, & VERIFICATIONS
    # Kasus 1: Bone Cancer -> Ditugaskan manual ke dr_andi (status: analyzed / antrean)
    e1 = Examination(
        uploaded_by=faskes.id,
        assigned_radiologist_id=dr_andi.id,
        disease_type=DiseaseType.bone_cancer,
        expected_modality=get_expected_modality(DiseaseType.bone_cancer),
        medical_record_no="RM-10101",
        patient_name="Raka Pratama",
        birth_date="1998-04-12",
        gender="Laki-Laki",
        symptoms="Nyeri tulang femur kanan menetap sejak 3 minggu terakhir disertai pembengkakan lokal.",
        assignment_mode="manual",
        image_path=img_bone,
        image_paths=[img_bone],
        status=ExaminationStatus.analyzed,
        image_quality_status=ImageQualityStatus.PASS,
        prediction_status=PredictionStatus.PREDICT,
        created_at=now - timedelta(days=2),
        assigned_at=now - timedelta(days=2),
    )
    db.add(e1)
    db.flush()
    im1 = _attach_seeded_image(db, e1, img_bone, faskes.id, now - timedelta(days=2))
    db.add(
        AIPrediction(
            examination_id=e1.id,
            examination_image_id=im1.id,
            model_version="efficientnet_b0-v1.0.0",
            prediction_status=PredictionStatus.PREDICT,
            predicted_result=PredictionResult.positive,
            probability=0.9234,
            raw_probability=0.9234,
            uncertainty_score=0.3895,
            requires_radiologist_review=True,
            inference_ms=640,
        )
    )

    # Kasus 2: Pneumonia -> Ditugaskan otomatis ke dr_andi (status: analyzed / antrean ke-2)
    e2 = Examination(
        uploaded_by=faskes.id,
        assigned_radiologist_id=dr_andi.id,
        disease_type=DiseaseType.pneumonia,
        expected_modality=get_expected_modality(DiseaseType.pneumonia),
        medical_record_no="RM-10102",
        patient_name="Siti Aminah",
        birth_date="1985-08-21",
        gender="Perempuan",
        symptoms="Sesak napas sejak 4 hari, batuk berdahak purulen, demam 38.6C, SpO2 94%.",
        assignment_mode="automatic",
        image_path=img_lung,
        image_paths=[img_lung],
        status=ExaminationStatus.analyzed,
        image_quality_status=ImageQualityStatus.PASS,
        prediction_status=PredictionStatus.PREDICT,
        created_at=now - timedelta(days=1),
        assigned_at=now - timedelta(days=1),
    )
    db.add(e2)
    db.flush()
    im2 = _attach_seeded_image(db, e2, img_lung, faskes.id, now - timedelta(days=1))
    db.add(
        AIPrediction(
            examination_id=e2.id,
            examination_image_id=im2.id,
            model_version="resnet50-v1.0.0",
            prediction_status=PredictionStatus.PREDICT,
            predicted_result=PredictionResult.positive,
            probability=0.8872,
            raw_probability=0.8872,
            uncertainty_score=0.5083,
            requires_radiologist_review=True,
            inference_ms=510,
        )
    )

    # Kasus 3: Brain Tumor -> Ditugaskan ke dr_budi (status: analyzed / antrean)
    e3 = Examination(
        uploaded_by=faskes.id,
        assigned_radiologist_id=dr_budi.id,
        disease_type=DiseaseType.brain_tumor,
        expected_modality=get_expected_modality(DiseaseType.brain_tumor),
        medical_record_no="RM-10103",
        patient_name="Budi Santoso",
        birth_date="1974-11-03",
        gender="Laki-Laki",
        symptoms="Sakit kepala kronis memberat di pagi hari disertai mual muntah proyektil.",
        assignment_mode="manual",
        image_path=img_brain,
        image_paths=[img_brain],
        status=ExaminationStatus.analyzed,
        image_quality_status=ImageQualityStatus.PASS,
        prediction_status=PredictionStatus.PREDICT,
        created_at=now - timedelta(days=1),
        assigned_at=now - timedelta(days=1),
    )
    db.add(e3)
    db.flush()
    im3 = _attach_seeded_image(db, e3, img_brain, faskes.id, now - timedelta(days=1))
    db.add(
        AIPrediction(
            examination_id=e3.id,
            examination_image_id=im3.id,
            model_version="resnet18-v1.0.0",
            prediction_status=PredictionStatus.PREDICT,
            predicted_result=PredictionResult.positive,
            probability=0.9415,
            raw_probability=0.9415,
            uncertainty_score=0.3214,
            requires_radiologist_review=True,
            inference_ms=780,
        )
    )

    # Kasus 4: Bone Cancer -> Sudah diverifikasi oleh dr_budi (status: verified)
    e4 = Examination(
        uploaded_by=faskes.id,
        assigned_radiologist_id=dr_budi.id,
        disease_type=DiseaseType.bone_cancer,
        expected_modality=get_expected_modality(DiseaseType.bone_cancer),
        medical_record_no="RM-10104",
        patient_name="Nabila Putri",
        birth_date="2002-02-14",
        gender="Perempuan",
        symptoms="Benjolan keras pada lutut kiri setelah cedera ringan, nyeri malam hari.",
        assignment_mode="manual",
        image_path=img_bone,
        image_paths=[img_bone],
        status=ExaminationStatus.verified,
        image_quality_status=ImageQualityStatus.PASS,
        prediction_status=PredictionStatus.PREDICT,
        created_at=now - timedelta(days=3),
        assigned_at=now - timedelta(days=3),
    )
    db.add(e4)
    db.flush()
    im4 = _attach_seeded_image(db, e4, img_bone, faskes.id, now - timedelta(days=3))
    db.add(
        AIPrediction(
            examination_id=e4.id,
            examination_image_id=im4.id,
            model_version="efficientnet_b0-v1.0.0",
            prediction_status=PredictionStatus.PREDICT,
            predicted_result=PredictionResult.positive,
            probability=0.9150,
            raw_probability=0.9150,
            uncertainty_score=0.4196,
            requires_radiologist_review=True,
            inference_ms=590,
        )
    )
    db.add(
        Verification(
            examination_id=e4.id,
            radiologist_id=dr_budi.id,
            decision=VerificationDecision.accept,
            final_result=PredictionResult.positive,
            notes="Gambaran osteolitik agresif pada metafisis distal femur. Setuju dengan prediksi AI.",
            verified_at=now - timedelta(days=2),
        )
    )

    # Kasus 5: Pneumonia -> Sudah di-finalize oleh Faskes (status: finalized, dr_citra)
    e5 = Examination(
        uploaded_by=faskes.id,
        assigned_radiologist_id=dr_citra.id,
        disease_type=DiseaseType.pneumonia,
        expected_modality=get_expected_modality(DiseaseType.pneumonia),
        medical_record_no="RM-10105",
        patient_name="Agus Setiawan",
        birth_date="1968-07-09",
        gender="Laki-Laki",
        symptoms="Demam tinggi 5 hari, ronkhi basah kasar di kedua basal paru.",
        assignment_mode="automatic",
        image_path=img_lung,
        image_paths=[img_lung],
        status=ExaminationStatus.finalized,
        image_quality_status=ImageQualityStatus.PASS,
        prediction_status=PredictionStatus.PREDICT,
        created_at=now,
        assigned_at=now,
    )
    db.add(e5)
    db.flush()
    im5 = _attach_seeded_image(db, e5, img_lung, faskes.id, now)
    db.add(
        AIPrediction(
            examination_id=e5.id,
            examination_image_id=im5.id,
            model_version="resnet50-v1.0.0",
            prediction_status=PredictionStatus.PREDICT,
            predicted_result=PredictionResult.positive,
            probability=0.9610,
            raw_probability=0.9610,
            uncertainty_score=0.2377,
            requires_radiologist_review=True,
            inference_ms=490,
        )
    )
    db.add(
        Verification(
            examination_id=e5.id,
            radiologist_id=dr_citra.id,
            decision=VerificationDecision.accept,
            final_result=PredictionResult.positive,
            notes="Infiltrat paru bilateral sesuai pneumonia lobaris aktif.",
            verified_at=now,
        )
    )

    # Kasus 6: Pneumonia -> Baru selesai AI, belum di-assign
    e6 = Examination(
        uploaded_by=faskes.id,
        assigned_radiologist_id=None,
        disease_type=DiseaseType.pneumonia,
        expected_modality=get_expected_modality(DiseaseType.pneumonia),
        medical_record_no="RM-10106",
        patient_name="Dewi Lestari",
        birth_date="1995-09-30",
        gender="Perempuan",
        symptoms="Batuk kering 1 minggu disertai nyeri dada pleuritik ringan.",
        assignment_mode=None,
        image_path=img_lung,
        image_paths=[img_lung],
        status=ExaminationStatus.analyzed,
        image_quality_status=ImageQualityStatus.PASS,
        prediction_status=PredictionStatus.PREDICT,
        created_at=now,
        assigned_at=None,
    )
    db.add(e6)
    db.flush()
    im6 = _attach_seeded_image(db, e6, img_lung, faskes.id, now)
    db.add(
        AIPrediction(
            examination_id=e6.id,
            examination_image_id=im6.id,
            model_version="resnet50-v1.0.0",
            prediction_status=PredictionStatus.PREDICT,
            predicted_result=PredictionResult.negative,
            probability=0.8920,
            raw_probability=0.8920,
            uncertainty_score=0.4939,
            requires_radiologist_review=True,
            inference_ms=460,
        )
    )

    # 4. SEED TABEL DRAFTS
    db.add(
        Draft(
            created_by=faskes.id,
            disease_type=DiseaseType.pneumonia,
            medical_record_no="RM-10199",
            patient_name="Fajar Nugroho",
            birth_day="15",
            birth_month="06",
            birth_year="1992",
            gender="Laki-Laki",
            symptoms="Demam ringan 2 hari, menunggu foto thoraks PA ulang.",
            files_meta=[],
            saved_at=now - timedelta(hours=3),
        )
    )

    db.commit()
    db.close()
    print("--- [SEEDING BERHASIL SELESAI!] ---")


if __name__ == "__main__":
    seed()
