"""
Examination lifecycle state machine for the Safety-by-Design Teleradiology workflow.

Preserves the main 4-stage lifecycle:
    uploaded -> analyzed -> verified -> finalized

While cleanly governing internal safety processing states:
    processing, retake_required, ai_failed, assignment_pending

Every transition is explicitly enumerated below; invalid transitions are rejected.
"""

from typing import Dict, Set
from fastapi import HTTPException, status

from app.models.enums import ExaminationStatus

PERMITTED_TRANSITIONS: Dict[ExaminationStatus, Set[ExaminationStatus]] = {
    ExaminationStatus.uploaded: {
        ExaminationStatus.uploaded,        # image replacement prior to analysis
        ExaminationStatus.processing,      # AI safety pipeline starts
        ExaminationStatus.retake_required, # Gate 1 IQA fails
    },
    ExaminationStatus.retake_required: {
        ExaminationStatus.uploaded,        # Faskes uploads replacement image that passes IQA
        ExaminationStatus.retake_required, # replacement image also fails IQA
    },
    ExaminationStatus.processing: {
        ExaminationStatus.analyzed,        # PREDICT or ABSTAIN completed
        ExaminationStatus.retake_required, # Gate 1 IQA fails during pipeline
        ExaminationStatus.ai_failed,       # Gate 2 preprocessing or Gate 3 runtime failure
    },
    ExaminationStatus.ai_failed: {
        ExaminationStatus.processing,      # controlled retry of AI analysis
        ExaminationStatus.uploaded,        # Faskes replaces image (passing IQA)
        ExaminationStatus.retake_required, # replacement image fails IQA
    },
    ExaminationStatus.analyzed: {
        ExaminationStatus.assignment_pending, # explicitly queued when awaiting radiologist
        ExaminationStatus.verified,           # assigned radiologist submits verification
    },
    ExaminationStatus.assignment_pending: {
        ExaminationStatus.analyzed,        # radiologist assigned (manual or automatic)
    },
    ExaminationStatus.verified: {
        ExaminationStatus.verified,        # radiologist amends verification prior to finalization
        ExaminationStatus.finalized,       # Faskes finalizes verified examination
    },
    ExaminationStatus.finalized: set(),    # terminal immutable state
}


def can_transition(current: ExaminationStatus, target: ExaminationStatus) -> bool:
    return target in PERMITTED_TRANSITIONS.get(current, set())


def assert_valid_transition(
    current: ExaminationStatus,
    target: ExaminationStatus,
    context: str = "",
) -> None:
    """Validate an examination status transition or raise HTTP 409 Conflict."""
    if not can_transition(current, target):
        suffix = f" ({context})" if context else ""
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "INVALID_STATE_TRANSITION",
                "current_status": current.value,
                "target_status": target.value,
                "message": (
                    f"Transisi status pemeriksaan dari '{current.value}' ke '{target.value}' "
                    f"tidak diizinkan{suffix}."
                ),
            },
        )
