"""
Automated tests for Stage 1 (Input Validation), Stage 2 (Gate 1: IQA),
and Stage 3 (Gate 2: Model-Specific Preprocessing & Tensor Validation).
"""

import io
import numpy as np
import pytest
from PIL import Image

from app.core.safety_config import get_iqa_config
from app.models.enums import DiseaseType, ImageQualityStatus, QualityFailureReason
from app.services.image_quality_service import assess_image_quality
from app.services.image_validation_service import validate_uploaded_image
from app.services.preprocessing_service import (
    PreprocessingError,
    load_model_spec,
    preprocess_for_model,
    validate_input_tensor,
)
from tests.conftest import login_headers
from tests.helpers import (
    make_blurry_image_bytes,
    make_clear_radiograph_bytes,
    make_colorful_non_radiology_bytes,
    make_dark_image_bytes,
    make_low_res_image_bytes,
    make_overexposed_image_bytes,
)


# ---------------------------------------------------------------------------
# STAGE 1 — INPUT VALIDATION TESTS
# ---------------------------------------------------------------------------

def test_validation_accepts_clear_jpeg_and_png():
    jpg_bytes = make_clear_radiograph_bytes(fmt="JPEG")
    res_jpg = validate_uploaded_image(
        raw_bytes=jpg_bytes,
        filename="chest_pa.jpg",
        disease_type=DiseaseType.pneumonia,
        declared_modality="chest_xray",
    )
    assert res_jpg.valid is True
    assert res_jpg.detected_mime_type == "image/jpeg"
    assert res_jpg.width == 384 and res_jpg.height == 384
    assert res_jpg.sha256_hash is not None

    png_bytes = make_clear_radiograph_bytes(fmt="PNG")
    res_png = validate_uploaded_image(
        raw_bytes=png_bytes,
        filename="bone_femur.png",
        disease_type=DiseaseType.bone_cancer,
        declared_modality="Bone X-Ray",
    )
    assert res_png.valid is True
    assert res_png.detected_mime_type == "image/png"


def test_validation_rejects_empty_and_corrupted_images():
    res_empty = validate_uploaded_image(
        raw_bytes=b"",
        filename="empty.jpg",
        disease_type=DiseaseType.pneumonia,
    )
    assert res_empty.valid is False
    assert res_empty.failure_reason == QualityFailureReason.CORRUPTED_IMAGE

    # Truncated JPEG bytes (valid magic prefix, broken body)
    valid_jpg = make_clear_radiograph_bytes()
    truncated = valid_jpg[:48]
    res_trunc = validate_uploaded_image(
        raw_bytes=truncated,
        filename="broken.jpg",
        disease_type=DiseaseType.pneumonia,
    )
    assert res_trunc.valid is False
    assert res_trunc.failure_reason == QualityFailureReason.CORRUPTED_IMAGE

    # Random garbage pretending to be .jpg
    res_garbage = validate_uploaded_image(
        raw_bytes=b"not an actual image payload at all 1234567890",
        filename="fake.jpg",
        disease_type=DiseaseType.bone_cancer,
    )
    assert res_garbage.valid is False
    assert res_garbage.failure_reason == QualityFailureReason.CORRUPTED_IMAGE


def test_validation_rejects_unsupported_formats_and_dicom_honestly():
    # Plain text file
    res_txt = validate_uploaded_image(
        raw_bytes=b"hello patient report",
        filename="report.txt",
        disease_type=DiseaseType.pneumonia,
    )
    assert res_txt.valid is False
    assert res_txt.failure_reason == QualityFailureReason.UNSUPPORTED_FORMAT

    # DICOM file (.dcm + DICM preamble): explicitly unsupported
    dicom_bytes = b"\x00" * 128 + b"DICM" + b"\x00" * 64
    res_dcm = validate_uploaded_image(
        raw_bytes=dicom_bytes,
        filename="scan.dcm",
        disease_type=DiseaseType.brain_tumor,
    )
    assert res_dcm.valid is False
    assert res_dcm.failure_reason == QualityFailureReason.UNSUPPORTED_FORMAT
    assert "DICOM" in res_dcm.message

    # Extension vs actual MIME mismatch (PNG content renamed as .jpg)
    png_bytes = make_clear_radiograph_bytes(fmt="PNG")
    res_spoof = validate_uploaded_image(
        raw_bytes=png_bytes,
        filename="spoofed.jpg",
        disease_type=DiseaseType.pneumonia,
    )
    assert res_spoof.valid is False
    assert res_spoof.failure_reason == QualityFailureReason.UNSUPPORTED_FORMAT


def test_validation_rejects_extreme_aspect_ratio_dimensions():
    wide_img = Image.new("RGB", (600, 100), color=(120, 120, 120))
    buf = io.BytesIO()
    wide_img.save(buf, format="JPEG")
    res = validate_uploaded_image(
        raw_bytes=buf.getvalue(),
        filename="banner.jpg",
        disease_type=DiseaseType.pneumonia,
    )
    assert res.valid is False
    assert res.failure_reason == QualityFailureReason.INVALID_IMAGE_DIMENSIONS


def test_validation_rejects_explicit_modality_mismatch():
    jpg = make_clear_radiograph_bytes()
    res = validate_uploaded_image(
        raw_bytes=jpg,
        filename="mri_uploaded_as_pneumonia.jpg",
        disease_type=DiseaseType.pneumonia,
        declared_modality="brain_mri",
    )
    assert res.valid is False
    assert res.failure_reason == QualityFailureReason.MODALITY_MISMATCH


# ---------------------------------------------------------------------------
# STAGE 2 — GATE 1 IMAGE QUALITY ASSESSMENT (IQA) TESTS
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "disease_type,style",
    [
        (DiseaseType.pneumonia, "chest"),
        (DiseaseType.bone_cancer, "bone"),
        (DiseaseType.brain_tumor, "brain_mri"),
    ],
)
def test_iqa_passes_clear_image_for_all_three_modalities(disease_type, style):
    img_bytes = make_clear_radiograph_bytes(size=(384, 384), modality_style=style)
    res = assess_image_quality(img_bytes, disease_type=disease_type)
    assert res.quality_status == ImageQualityStatus.PASS
    assert res.allow_inference is True
    assert res.failure_reason is None
    assert res.quality_score > 0.5
    assert res.checks["blur"]["status"] == "PASS"
    assert res.checks["brightness"]["status"] == "PASS"
    assert res.checks["resolution"]["status"] == "PASS"
    assert res.checks["image_integrity"]["status"] == "PASS"


def test_iqa_fails_blurry_image():
    res = assess_image_quality(make_blurry_image_bytes(), disease_type=DiseaseType.pneumonia)
    assert res.quality_status == ImageQualityStatus.FAIL
    assert res.allow_inference is False
    assert res.failure_reason == QualityFailureReason.IMAGE_TOO_BLURRY
    assert res.recommended_action == "RETAKE"
    assert res.checks["blur"]["status"] == "FAIL"


def test_iqa_fails_dark_image():
    res = assess_image_quality(make_dark_image_bytes(), disease_type=DiseaseType.pneumonia)
    assert res.quality_status == ImageQualityStatus.FAIL
    assert res.allow_inference is False
    assert res.failure_reason == QualityFailureReason.IMAGE_TOO_DARK
    assert res.checks["brightness"]["status"] == "FAIL"


def test_iqa_fails_overexposed_image():
    res = assess_image_quality(make_overexposed_image_bytes(), disease_type=DiseaseType.bone_cancer)
    assert res.quality_status == ImageQualityStatus.FAIL
    assert res.allow_inference is False
    assert res.failure_reason == QualityFailureReason.IMAGE_OVEREXPOSED
    assert res.checks["brightness"]["status"] == "FAIL"


def test_iqa_fails_low_resolution_image():
    res = assess_image_quality(make_low_res_image_bytes((96, 96)), disease_type=DiseaseType.pneumonia)
    assert res.quality_status == ImageQualityStatus.FAIL
    assert res.allow_inference is False
    assert res.failure_reason == QualityFailureReason.INSUFFICIENT_RESOLUTION
    assert res.checks["resolution"]["status"] == "FAIL"


def test_iqa_fails_corrupted_image():
    res = assess_image_quality(b"corrupted-bytes", disease_type=DiseaseType.brain_tumor)
    assert res.quality_status == ImageQualityStatus.FAIL
    assert res.allow_inference is False
    assert res.failure_reason == QualityFailureReason.CORRUPTED_IMAGE
    assert res.checks["image_integrity"]["status"] == "FAIL"


def test_iqa_fails_modality_mismatch_on_colorful_non_radiological_image():
    res = assess_image_quality(
        make_colorful_non_radiology_bytes(),
        disease_type=DiseaseType.pneumonia,
    )
    assert res.quality_status == ImageQualityStatus.FAIL
    assert res.allow_inference is False
    assert res.failure_reason == QualityFailureReason.MODALITY_MISMATCH
    assert res.checks["modality_consistency"]["status"] == "FAIL"


def test_iqa_uses_separate_modality_thresholds():
    """
    Verify Brain MRI tolerates smaller 200x200 native slices and darker air margins
    that Chest X-Ray rejects.
    """
    cxr_cfg = get_iqa_config(DiseaseType.pneumonia)
    mri_cfg = get_iqa_config(DiseaseType.brain_tumor)
    bone_cfg = get_iqa_config(DiseaseType.bone_cancer)

    assert cxr_cfg.min_mean_brightness > mri_cfg.min_mean_brightness
    assert bone_cfg.min_laplacian_variance > mri_cfg.min_laplacian_variance
    assert cxr_cfg.min_width > mri_cfg.min_width

    mri_200 = make_clear_radiograph_bytes(size=(200, 200), modality_style="brain_mri")
    mri_res = assess_image_quality(mri_200, disease_type=DiseaseType.brain_tumor)
    cxr_res = assess_image_quality(mri_200, disease_type=DiseaseType.pneumonia)

    assert mri_res.quality_status == ImageQualityStatus.PASS
    assert cxr_res.quality_status == ImageQualityStatus.FAIL
    assert cxr_res.failure_reason == QualityFailureReason.INSUFFICIENT_RESOLUTION


# ---------------------------------------------------------------------------
# STAGE 3 — GATE 2 MODEL PREPROCESSING & TENSOR VALIDATION TESTS
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "disease_type,expected_model_prefix",
    [
        (DiseaseType.pneumonia, "resnet50-v"),
        (DiseaseType.bone_cancer, "efficientnet_b0-v"),
        (DiseaseType.brain_tumor, "resnet18-v"),
    ],
)
def test_preprocessing_produces_valid_model_specific_tensor(disease_type, expected_model_prefix):
    img_bytes = make_clear_radiograph_bytes()
    prep = preprocess_for_model(img_bytes, disease_type=disease_type)
    assert prep.spec.model_version.startswith(expected_model_prefix)
    assert prep.tensor.shape == (1, 3, 224, 224)
    assert prep.tensor.dtype == np.float32
    assert np.isfinite(prep.tensor).all()
    assert prep.validation_summary["valid"] is True


def test_tensor_validator_rejects_invalid_shape_dtype_nan_and_constant():
    spec = load_model_spec(DiseaseType.pneumonia)

    with pytest.raises(PreprocessingError) as exc_shape:
        validate_input_tensor(np.zeros((1, 1, 224, 224), dtype=np.float32), spec)
    assert exc_shape.value.code == "INVALID_TENSOR_SHAPE"

    with pytest.raises(PreprocessingError) as exc_dtype:
        validate_input_tensor(np.ones((1, 3, 224, 224), dtype=np.float64), spec)
    assert exc_dtype.value.code == "INVALID_TENSOR_DTYPE"

    nan_tensor = np.random.default_rng(0).normal(size=(1, 3, 224, 224)).astype(np.float32)
    nan_tensor[0, 0, 0, 0] = np.nan
    with pytest.raises(PreprocessingError) as exc_nan:
        validate_input_tensor(nan_tensor, spec)
    assert exc_nan.value.code == "NON_FINITE_TENSOR"

    with pytest.raises(PreprocessingError) as exc_const:
        validate_input_tensor(np.full((1, 3, 224, 224), 0.5, dtype=np.float32), spec)
    assert exc_const.value.code == "DEGENERATE_TENSOR"


# ---------------------------------------------------------------------------
# API PRE-CHECK ENDPOINT TEST
# ---------------------------------------------------------------------------

def test_validate_image_api_endpoint(api_client):
    headers = login_headers(api_client, "faskes@puskesmas.id")

    # Clear image -> allow_inference=True
    ok_res = api_client.post(
        "/api/v1/examinations/validate-image",
        headers=headers,
        data={"disease_type": "pneumonia", "modality": "chest_xray"},
        files={"image": ("cxr.jpg", make_clear_radiograph_bytes(), "image/jpeg")},
    )
    assert ok_res.status_code == 200
    ok_body = ok_res.json()
    assert ok_body["valid_input"] is True
    assert ok_body["allow_inference"] is True
    assert ok_body["image_quality"]["quality_status"] == "PASS"

    # Blurry image -> allow_inference=False, IMAGE_TOO_BLURRY
    blur_res = api_client.post(
        "/api/v1/examinations/validate-image",
        headers=headers,
        data={"disease_type": "pneumonia"},
        files={"image": ("blur.jpg", make_blurry_image_bytes(), "image/jpeg")},
    )
    assert blur_res.status_code == 200
    blur_body = blur_res.json()
    assert blur_body["valid_input"] is True
    assert blur_body["allow_inference"] is False
    assert blur_body["failure_reason"] == "IMAGE_TOO_BLURRY"

    # Unsupported file on /upload -> HTTP 400 structured error
    bad_upload = api_client.post(
        "/api/v1/examinations/upload",
        headers=headers,
        data={"disease_type": "pneumonia"},
        files={"image": ("notes.txt", b"plain text not an image", "text/plain")},
    )
    assert bad_upload.status_code == 400
    assert bad_upload.json()["detail"]["failure_reason"] == "UNSUPPORTED_FORMAT"
