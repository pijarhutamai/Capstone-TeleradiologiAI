"""
Audit Logging Service for Safety-by-Design events.

Records image uploads, validation failures, IQA assessments, image replacements
(retakes), AI inference outcomes (PREDICT, ABSTAIN, RETAKE_REQUIRED, AI_FAILED,
idempotent hits), radiologist assignments, verifications, and finalizations.

PRIVACY & SECURITY RULE:
Never logs passwords, JWT tokens, authorization headers, or unnecessary patient-identifying
information (PII such as patient_name, birth_date, medical_record_no).
"""

import logging
from typing import Any, Dict, Optional
from sqlalchemy.orm import Session

from app.models.audit_log import AuditLog
from app.models.user import User

logger = logging.getLogger("teleradiologi.audit")

_FORBIDDEN_LOG_KEYS = {
    "password",
    "password_hash",
    "token",
    "access_token",
    "authorization",
    "secret",
    "secret_key",
    "patient_name",
    "birth_date",
    "medical_record_no",
    "symptoms",
    "email",
}


def _sanitize_details(details: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not details:
        return None
    sanitized: Dict[str, Any] = {}
    for k, v in details.items():
        if str(k).lower() in _FORBIDDEN_LOG_KEYS:
            continue
        if isinstance(v, dict):
            sanitized[k] = _sanitize_details(v)
        else:
            sanitized[k] = v
    return sanitized


def record_audit_event(
    db: Session,
    action: str,
    examination_id: Optional[int] = None,
    actor: Optional[User] = None,
    previous_status: Optional[str] = None,
    new_status: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    commit: bool = False,
) -> AuditLog:
    """Persist a sanitized audit event to audit_logs and emit a structured log line."""
    clean_details = _sanitize_details(details)
    entry = AuditLog(
        examination_id=examination_id,
        actor_user_id=actor.id if actor else None,
        actor_role=actor.role.value if actor else None,
        action=action,
        previous_status=previous_status,
        new_status=new_status,
        details=clean_details,
    )
    db.add(entry)
    if commit:
        db.commit()
        db.refresh(entry)

    logger.info(
        "audit action=%s exam_id=%s actor_id=%s role=%s %s->%s",
        action,
        examination_id,
        actor.id if actor else None,
        actor.role.value if actor else None,
        previous_status,
        new_status,
    )
    return entry
