from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, JSON, Enum as SQLEnum
from sqlalchemy.orm import relationship

from app.core.database import Base
from app.models.enums import (
    DiseaseType,
    ExaminationStatus,
    ImageQualityStatus,
    ModalityType,
    PredictionStatus,
)


class Examination(Base):
    __tablename__ = "examinations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    uploaded_by = Column(Integer, ForeignKey("users.id"), nullable=False)
    assigned_radiologist_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    disease_type = Column(SQLEnum(DiseaseType), nullable=False)
    expected_modality = Column(SQLEnum(ModalityType), nullable=True)
    medical_record_no = Column(String(50), nullable=False, default="-")
    patient_name = Column(String(120), nullable=False, default="-")
    birth_date = Column(String(10), nullable=False, default="2000-01-01")
    gender = Column(String(20), nullable=False, default="Laki-Laki")
    symptoms = Column(Text, nullable=False, default="-")
    assignment_mode = Column(String(20), nullable=True)  # "manual" | "automatic"
    image_path = Column(String(500), nullable=False)
    image_paths = Column(JSON, nullable=True)  # daftar path relatif semua berkas/citra yang diunggah
    status = Column(
        SQLEnum(ExaminationStatus),
        nullable=False,
        default=ExaminationStatus.uploaded,
        index=True,
    )
    image_quality_status = Column(
        SQLEnum(ImageQualityStatus),
        nullable=False,
        default=ImageQualityStatus.PENDING,
        index=True,
    )
    prediction_status = Column(
        SQLEnum(PredictionStatus),
        nullable=False,
        default=PredictionStatus.PENDING,
        index=True,
    )
    failure_reason = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    assigned_at = Column(DateTime(timezone=True), nullable=True)

    # Relasi
    uploader = relationship("User", foreign_keys=[uploaded_by], back_populates="uploaded_examinations")
    assigned_radiologist = relationship(
        "User",
        foreign_keys=[assigned_radiologist_id],
        back_populates="assigned_examinations",
    )

    examination_images = relationship(
        "ExaminationImage",
        back_populates="examination",
        order_by="ExaminationImage.attempt_number.asc()",
        cascade="all, delete-orphan",
    )
    ai_prediction = relationship(
        "AIPrediction",
        back_populates="examination",
        uselist=False,
        cascade="all, delete-orphan",
    )
    verification = relationship(
        "Verification",
        back_populates="examination",
        uselist=False,
        cascade="all, delete-orphan",
    )
    audit_logs = relationship(
        "AuditLog",
        back_populates="examination",
        order_by="AuditLog.created_at.asc()",
        cascade="all, delete-orphan",
    )

    @property
    def active_image(self):
        if not self.examination_images:
            return None
        for img in reversed(self.examination_images):
            if img.is_active:
                return img
        return self.examination_images[-1]
