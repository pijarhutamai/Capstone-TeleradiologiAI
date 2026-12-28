import enum


class UserRole(str, enum.Enum):
    faskes = "faskes"
    radiologist = "radiologist"


class DiseaseType(str, enum.Enum):
    pneumonia = "pneumonia"
    bone_cancer = "bone_cancer"
    brain_tumor = "brain_tumor"


class ModalityType(str, enum.Enum):
    chest_xray = "chest_xray"
    bone_xray = "bone_xray"
    brain_mri = "brain_mri"


class ExaminationStatus(str, enum.Enum):
    uploaded = "uploaded"
    processing = "processing"
    retake_required = "retake_required"
    ai_failed = "ai_failed"
    analyzed = "analyzed"
    assignment_pending = "assignment_pending"
    verified = "verified"
    finalized = "finalized"


class ImageQualityStatus(str, enum.Enum):
    PENDING = "PENDING"
    PASS = "PASS"
    FAIL = "FAIL"


class PredictionStatus(str, enum.Enum):
    PENDING = "PENDING"
    PREDICT = "PREDICT"
    RETAKE_REQUIRED = "RETAKE_REQUIRED"
    ABSTAIN = "ABSTAIN"
    AI_FAILED = "AI_FAILED"


class QualityFailureReason(str, enum.Enum):
    IMAGE_TOO_BLURRY = "IMAGE_TOO_BLURRY"
    IMAGE_TOO_DARK = "IMAGE_TOO_DARK"
    IMAGE_OVEREXPOSED = "IMAGE_OVEREXPOSED"
    INSUFFICIENT_RESOLUTION = "INSUFFICIENT_RESOLUTION"
    CORRUPTED_IMAGE = "CORRUPTED_IMAGE"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    INVALID_IMAGE_DIMENSIONS = "INVALID_IMAGE_DIMENSIONS"
    MODALITY_MISMATCH = "MODALITY_MISMATCH"
    LOW_CONTRAST = "LOW_CONTRAST"
    SEVERE_ARTIFACTS = "SEVERE_ARTIFACTS"


class AbstainReason(str, enum.Enum):
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    HIGH_UNCERTAINTY = "HIGH_UNCERTAINTY"
    INVALID_MODEL_OUTPUT = "INVALID_MODEL_OUTPUT"


class PredictionResult(str, enum.Enum):
    positive = "positive"
    negative = "negative"


class VerificationDecision(str, enum.Enum):
    accept = "accept"
    reject = "reject"
    modify = "modify"
