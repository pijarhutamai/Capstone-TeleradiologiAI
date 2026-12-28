from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, ForeignKey, Integer, JSON, String
from sqlalchemy.orm import relationship

from app.core.database import Base


class AuditLog(Base):
    """
    Audit trail untuk kejadian kritis pipeline Safety-by-Design:
    upload, validasi citra, IQA, penggantian/retake citra, inferensi AI,
    penugasan dokter radiologi, verifikasi, dan finalisasi.

    PENTING: Jangan pernah menyimpan password, token JWT, atau PII pasien
    yang tidak diperlukan di kolom details.
    """

    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    examination_id = Column(
        Integer,
        ForeignKey("examinations.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    actor_user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    actor_role = Column(String(32), nullable=True)
    action = Column(String(64), nullable=False, index=True)
    previous_status = Column(String(32), nullable=True)
    new_status = Column(String(32), nullable=True)
    details = Column(JSON, nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    examination = relationship("Examination", back_populates="audit_logs")
    actor = relationship("User", foreign_keys=[actor_user_id])
