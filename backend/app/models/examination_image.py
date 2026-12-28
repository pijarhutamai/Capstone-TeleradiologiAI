from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum as SQLEnum,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
)
from sqlalchemy.orm import relationship

from app.core.database import Base
from app.models.enums import ImageQualityStatus


class ExaminationImage(Base):
    """
    Menyimpan riwayat berkas citra medis dan hasil Image Quality Assessment (IQA)
    untuk sebuah pemeriksaan. Citra sebelumnya dipertahankan (is_active=False) untuk
    jejak audit saat Faskes melakukan penggantian / retake citra.
    """

    __tablename__ = "examination_images"

    id = Column(Integer, primary_key=True, autoincrement=True)
    examination_id = Column(
        Integer,
        ForeignKey("examinations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    attempt_number = Column(Integer, nullable=False, default=1)
    original_filename = Column(String(255), nullable=False)
    image_path = Column(String(500), nullable=False)
    mime_type = Column(String(100), nullable=False)
    file_size = Column(Integer, nullable=False)
    sha256_hash = Column(String(64), nullable=True)
    image_width = Column(Integer, nullable=True)
    image_height = Column(Integer, nullable=True)
    expected_modality = Column(String(32), nullable=True)
    declared_modality = Column(String(32), nullable=True)
    quality_status = Column(
        SQLEnum(ImageQualityStatus),
        nullable=False,
        default=ImageQualityStatus.PENDING,
        index=True,
    )
    quality_score = Column(Float, nullable=True)
    failure_reason = Column(String(64), nullable=True)
    quality_details = Column(JSON, nullable=True)
    inference_attempts = Column(Integer, nullable=False, default=0)
    is_active = Column(Boolean, nullable=False, default=True, index=True)
    uploaded_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    uploaded_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # Relasi
    examination = relationship("Examination", back_populates="examination_images")
    uploader = relationship("User", foreign_keys=[uploaded_by])
    ai_predictions = relationship("AIPrediction", back_populates="examination_image")
