"""
Stage 1 — Input Validation & Image Acquisition Service.

Validates uploaded medical images immediately upon upload before storage or IQA:
1. File presence, non-empty check, and size limit.
2. File extension and actual MIME type inferred from file magic bytes (never trusting client headers).
3. Explicit rejection of unsupported formats including DICOM (which is NOT currently supported).
4. File integrity and full pixel decoding readability via Pillow (with decompression-bomb protection).
5. Image dimensions and aspect-ratio sanity checks.
6. Disease type -> expected modality mapping and explicit declared modality mismatch prevention.
7. Target AI model input compatibility verification.
"""

from dataclasses import dataclass, field
import io
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageFile, UnidentifiedImageError

from app.core.safety_config import (
    MODEL_PREPROCESSING_PROFILES,
    get_expected_modality,
    get_iqa_config,
    parse_modality_alias,
)
from app.models.enums import DiseaseType, ModalityType, QualityFailureReason
from app.services.storage import IMAGE_EXTENSIONS, MAX_FILE_SIZE_BYTES, compute_sha256

# Prevent decompression bomb DoS while accommodating high-resolution radiographs (~40MP)
Image.MAX_IMAGE_PIXELS = 40_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = False

DICOM_EXTENSIONS = {".dcm", ".dicom"}

EXTENSION_TO_MIME: Dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
}

PIL_FORMAT_TO_MIME: Dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "BMP": "image/bmp",
}


@dataclass
class ValidationIssue:
    code: str
    field: str
    message: str
    severity: str = "ERROR"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "field": self.field,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass
class ImageValidationResult:
    valid: bool
    original_filename: str
    extension: str
    detected_mime_type: Optional[str]
    file_size: int
    sha256_hash: Optional[str]
    width: Optional[int]
    height: Optional[int]
    color_mode: Optional[str]
    disease_type: DiseaseType
    expected_modality: ModalityType
    declared_modality: Optional[ModalityType]
    failure_reason: Optional[QualityFailureReason] = None
    issues: List[ValidationIssue] = field(default_factory=list)
    message: str = "OK"

    def to_error_payload(self) -> Dict[str, Any]:
        reason_value = self.failure_reason.value if self.failure_reason else "INVALID_INPUT"
        return {
            "error_code": reason_value,
            "quality_status": "FAIL",
            "prediction_status": "RETAKE_REQUIRED",
            "failure_reason": reason_value,
            "recommended_action": "RETAKE",
            "allow_inference": False,
            "expected_modality": self.expected_modality.value,
            "declared_modality": self.declared_modality.value if self.declared_modality else None,
            "message": self.message,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def detect_mime_from_magic_bytes(raw_bytes: bytes) -> Optional[str]:
    """Inspect file header magic bytes to determine actual file MIME type."""
    if len(raw_bytes) >= 3 and raw_bytes[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(raw_bytes) >= 8 and raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if len(raw_bytes) >= 2 and raw_bytes[:2] == b"BM":
        return "image/bmp"
    # Detect DICOM Part 10 preamble explicitly so we report an honest unsupported-format message
    if len(raw_bytes) >= 132 and raw_bytes[128:132] == b"DICM":
        return "application/dicom"
    if len(raw_bytes) >= 4 and raw_bytes[:4] == b"%PDF":
        return "application/pdf"
    if len(raw_bytes) >= 6 and raw_bytes[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if len(raw_bytes) >= 4 and raw_bytes[:4] == b"PK\x03\x04":
        return "application/zip"
    if len(raw_bytes) >= 4 and raw_bytes[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    return None


def validate_modality_mapping(
    disease_type: DiseaseType,
    declared_modality_raw: Optional[str],
) -> tuple[bool, ModalityType, Optional[ModalityType], Optional[ValidationIssue]]:
    """
    Ensure that the selected disease type maps to its expected imaging modality
    and reject any explicit declared-modality mismatch.
    """
    expected = get_expected_modality(disease_type)
    if declared_modality_raw is None or not declared_modality_raw.strip():
        return True, expected, None, None

    parsed = parse_modality_alias(declared_modality_raw)
    if parsed is None:
        return (
            False,
            expected,
            None,
            ValidationIssue(
                code=QualityFailureReason.MODALITY_MISMATCH.value,
                field="modality",
                message=(
                    f"Modalitas '{declared_modality_raw}' tidak dikenali. "
                    f"Pemeriksaan '{disease_type.value}' memerlukan modalitas '{expected.value}'."
                ),
            ),
        )

    if parsed != expected:
        return (
            False,
            expected,
            parsed,
            ValidationIssue(
                code=QualityFailureReason.MODALITY_MISMATCH.value,
                field="modality",
                message=(
                    f"Ketidaksesuaian modalitas: pemeriksaan '{disease_type.value}' memerlukan "
                    f"'{expected.value}', tetapi citra yang dideklarasikan adalah '{parsed.value}'."
                ),
            ),
        )

    return True, expected, parsed, None


def validate_uploaded_image(
    raw_bytes: bytes,
    filename: str,
    disease_type: DiseaseType,
    declared_content_type: Optional[str] = None,
    declared_modality: Optional[str] = None,
) -> ImageValidationResult:
    """
    Execute Stage 1 input validation on raw uploaded image bytes.
    Does not assume a valid JPG/PNG header guarantees a readable or compatible medical image.
    """
    clean_name = Path(filename or "upload").name
    ext = Path(clean_name).suffix.lower()
    expected_modality = get_expected_modality(disease_type)
    file_size = len(raw_bytes)
    sha256 = compute_sha256(raw_bytes) if file_size > 0 else None

    # 1. Explicit modality mapping check
    mod_ok, expected_modality, parsed_modality, mod_issue = validate_modality_mapping(
        disease_type, declared_modality
    )
    if not mod_ok and mod_issue is not None:
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=None,
            file_size=file_size,
            sha256_hash=sha256,
            width=None,
            height=None,
            color_mode=None,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.MODALITY_MISMATCH,
            issues=[mod_issue],
            message=mod_issue.message,
        )

    # 2. Check model registration compatibility
    if disease_type not in MODEL_PREPROCESSING_PROFILES:
        issue = ValidationIssue(
            code="UNSUPPORTED_DISEASE_TYPE",
            field="disease_type",
            message=f"Model AI untuk jenis pemeriksaan '{disease_type.value}' tidak terdaftar.",
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=None,
            file_size=file_size,
            sha256_hash=sha256,
            width=None,
            height=None,
            color_mode=None,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.UNSUPPORTED_FORMAT,
            issues=[issue],
            message=issue.message,
        )

    # 3. Empty file check
    if file_size == 0:
        issue = ValidationIssue(
            code=QualityFailureReason.CORRUPTED_IMAGE.value,
            field="image",
            message="Berkas citra kosong (0 byte) atau tidak terbaca.",
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=None,
            file_size=0,
            sha256_hash=None,
            width=None,
            height=None,
            color_mode=None,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.CORRUPTED_IMAGE,
            issues=[issue],
            message=issue.message,
        )

    # 4. File size bound
    if file_size > MAX_FILE_SIZE_BYTES:
        issue = ValidationIssue(
            code="FILE_TOO_LARGE",
            field="image",
            message="Ukuran berkas citra melebihi batas maksimal 50 MB.",
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=None,
            file_size=file_size,
            sha256_hash=sha256,
            width=None,
            height=None,
            color_mode=None,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.UNSUPPORTED_FORMAT,
            issues=[issue],
            message=issue.message,
        )

    # 5. Detect actual MIME via magic bytes
    detected_mime = detect_mime_from_magic_bytes(raw_bytes)

    # Explicit honest handling for DICOM (not currently supported)
    if ext in DICOM_EXTENSIONS or detected_mime == "application/dicom":
        issue = ValidationIssue(
            code=QualityFailureReason.UNSUPPORTED_FORMAT.value,
            field="image",
            message=(
                "Format DICOM (.dcm/.dicom) belum didukung oleh backend saat ini "
                "(validasi dan parsing metadata DICOM tidak tersedia). "
                "Konversikan citra ke JPG, JPEG, PNG, atau BMP."
            ),
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type="application/dicom",
            file_size=file_size,
            sha256_hash=sha256,
            width=None,
            height=None,
            color_mode=None,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.UNSUPPORTED_FORMAT,
            issues=[issue],
            message=issue.message,
        )

    # 6. Extension check
    if ext not in IMAGE_EXTENSIONS:
        issue = ValidationIssue(
            code=QualityFailureReason.UNSUPPORTED_FORMAT.value,
            field="image",
            message=(
                f"Ekstensi berkas '{ext or '(tanpa ekstensi)'}' tidak didukung untuk citra medis. "
                f"Format citra yang didukung: {', '.join(sorted(IMAGE_EXTENSIONS))}."
            ),
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=detected_mime,
            file_size=file_size,
            sha256_hash=sha256,
            width=None,
            height=None,
            color_mode=None,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.UNSUPPORTED_FORMAT,
            issues=[issue],
            message=issue.message,
        )

    # 7. Magic-byte MIME verification vs extension
    expected_mime_for_ext = EXTENSION_TO_MIME[ext]
    if detected_mime is None:
        # Could be truncated/corrupted binary masquerading as .jpg/.png/.bmp, or plain text
        issue = ValidationIssue(
            code=QualityFailureReason.CORRUPTED_IMAGE.value,
            field="image",
            message=(
                f"Berkas '{clean_name}' tidak memiliki signature citra yang valid atau rusak (corrupted)."
            ),
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=None,
            file_size=file_size,
            sha256_hash=sha256,
            width=None,
            height=None,
            color_mode=None,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.CORRUPTED_IMAGE,
            issues=[issue],
            message=issue.message,
        )

    if detected_mime not in PIL_FORMAT_TO_MIME.values():
        issue = ValidationIssue(
            code=QualityFailureReason.UNSUPPORTED_FORMAT.value,
            field="image",
            message=(
                f"Tipe MIME aktual berkas adalah '{detected_mime}', bukan format citra medis yang didukung "
                "(image/jpeg, image/png, image/bmp)."
            ),
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=detected_mime,
            file_size=file_size,
            sha256_hash=sha256,
            width=None,
            height=None,
            color_mode=None,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.UNSUPPORTED_FORMAT,
            issues=[issue],
            message=issue.message,
        )

    if detected_mime != expected_mime_for_ext:
        issue = ValidationIssue(
            code=QualityFailureReason.UNSUPPORTED_FORMAT.value,
            field="image",
            message=(
                f"Ekstensi berkas '{ext}' (diharapkan {expected_mime_for_ext}) tidak cocok dengan "
                f"isi MIME aktual '{detected_mime}'."
            ),
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=detected_mime,
            file_size=file_size,
            sha256_hash=sha256,
            width=None,
            height=None,
            color_mode=None,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.UNSUPPORTED_FORMAT,
            issues=[issue],
            message=issue.message,
        )

    # 8. Structural verification & full pixel decode via Pillow
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_verify:
            pil_format = (img_verify.format or "").upper()
            img_verify.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img_decode:
            img_decode.load()
            width, height = img_decode.size
            color_mode = img_decode.mode
            # Verify model-compatible RGB conversion actually succeeds on all pixels
            rgb = img_decode.convert("RGB")
            rgb.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError):
        issue = ValidationIssue(
            code=QualityFailureReason.CORRUPTED_IMAGE.value,
            field="image",
            message="Berkas citra rusak, terpotong, atau tidak dapat didekode secara utuh.",
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=detected_mime,
            file_size=file_size,
            sha256_hash=sha256,
            width=None,
            height=None,
            color_mode=None,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.CORRUPTED_IMAGE,
            issues=[issue],
            message=issue.message,
        )

    if pil_format not in PIL_FORMAT_TO_MIME:
        issue = ValidationIssue(
            code=QualityFailureReason.UNSUPPORTED_FORMAT.value,
            field="image",
            message=f"Format dekode citra '{pil_format}' tidak didukung.",
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=detected_mime,
            file_size=file_size,
            sha256_hash=sha256,
            width=width,
            height=height,
            color_mode=color_mode,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.UNSUPPORTED_FORMAT,
            issues=[issue],
            message=issue.message,
        )

    # 9. Dimension sanity & extreme aspect ratio check
    iqa_cfg = get_iqa_config(disease_type)
    if width <= 0 or height <= 0:
        issue = ValidationIssue(
            code=QualityFailureReason.INVALID_IMAGE_DIMENSIONS.value,
            field="image",
            message="Dimensi citra tidak valid (lebar atau tinggi <= 0).",
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=detected_mime,
            file_size=file_size,
            sha256_hash=sha256,
            width=width,
            height=height,
            color_mode=color_mode,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.INVALID_IMAGE_DIMENSIONS,
            issues=[issue],
            message=issue.message,
        )

    aspect_ratio = max(width / height, height / width)
    if aspect_ratio > iqa_cfg.max_aspect_ratio:
        issue = ValidationIssue(
            code=QualityFailureReason.INVALID_IMAGE_DIMENSIONS.value,
            field="image",
            message=(
                f"Rasio aspek citra ({aspect_ratio:.2f}:1, {width}x{height}px) melampaui batas wajar "
                f"untuk {iqa_cfg.display_name} (maksimal {iqa_cfg.max_aspect_ratio:.1f}:1)."
            ),
        )
        return ImageValidationResult(
            valid=False,
            original_filename=clean_name,
            extension=ext,
            detected_mime_type=detected_mime,
            file_size=file_size,
            sha256_hash=sha256,
            width=width,
            height=height,
            color_mode=color_mode,
            disease_type=disease_type,
            expected_modality=expected_modality,
            declared_modality=parsed_modality,
            failure_reason=QualityFailureReason.INVALID_IMAGE_DIMENSIONS,
            issues=[issue],
            message=issue.message,
        )

    # Check declared Content-Type header only as an advisory note (never trust it over magic bytes)
    issues: List[ValidationIssue] = []
    if declared_content_type and declared_content_type.lower() not in (
        detected_mime,
        "application/octet-stream",
        "",
    ):
        issues.append(
            ValidationIssue(
                code="CONTENT_TYPE_HEADER_DIFFERS",
                field="content_type",
                severity="INFO",
                message=(
                    f"Header Content-Type klien ('{declared_content_type}') berbeda dari MIME aktual "
                    f"('{detected_mime}'); backend menggunakan MIME aktual hasil verifikasi berkas."
                ),
            )
        )

    return ImageValidationResult(
        valid=True,
        original_filename=clean_name,
        extension=ext,
        detected_mime_type=detected_mime,
        file_size=file_size,
        sha256_hash=sha256,
        width=width,
        height=height,
        color_mode=color_mode,
        disease_type=disease_type,
        expected_modality=expected_modality,
        declared_modality=parsed_modality,
        failure_reason=None,
        issues=issues,
        message="Validasi input citra berhasil.",
    )
