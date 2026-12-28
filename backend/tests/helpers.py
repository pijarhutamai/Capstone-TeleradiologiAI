"""
Deterministic synthetic image generators and mocked model-output builders for tests.

NOTE: Synthetic images and mocked logits test backend safety gates, IQA mechanics,
and workflow transitions deterministically. They do NOT represent clinical validation
or measure medical model diagnostic accuracy.
"""

import io
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.models.enums import DiseaseType
from app.services.ai_inference_service import RawInferenceOutput
from app.services.preprocessing_service import PreprocessedTensor, load_model_spec


def make_clear_radiograph_bytes(
    size: Tuple[int, int] = (384, 384),
    fmt: str = "JPEG",
    modality_style: str = "chest",
) -> bytes:
    """
    Generate a clean, structured, crisp grayscale synthetic image that satisfies
    technical IQA checks (resolution, sharpness, balanced exposure, contrast, achromatic).
    """
    w, h = size
    if modality_style == "brain_mri":
        # Dark background around bright structured cranium (mimics MRI intensity distribution)
        bg = 6
        img = Image.new("RGB", (w, h), color=(bg, bg, bg))
        d = ImageDraw.Draw(img)
        pad_x, pad_y = int(w * 0.16), int(h * 0.12)
        d.ellipse([pad_x, pad_y, w - pad_x, h - pad_y], fill=(115, 115, 115), outline=(215, 215, 215), width=4)
        for i in range(1, 7):
            rx = int(w * (0.20 + i * 0.04))
            ry = int(h * (0.18 + i * 0.04))
            if rx < w - rx and ry < h - ry:
                val = 70 + (i % 2) * 85
                d.ellipse([rx, ry, w - rx, h - ry], outline=(val, val, val), width=3)
        d.line([(w // 2, pad_y), (w // 2, h - pad_y)], fill=(40, 40, 40), width=3)
    else:
        img = Image.new("RGB", (w, h), color=(45, 45, 45))
        d = ImageDraw.Draw(img)
        margin = max(12, w // 14)
        d.rectangle(
            [margin, margin, w - margin, h - margin],
            fill=(105, 105, 105),
            outline=(210, 210, 210),
            width=4,
        )
        # Rib-like / cortical high-frequency edges + multi-level grayscale structure
        step = max(14, h // 18)
        for y in range(margin + step, h - margin, step):
            d.line([(margin + 8, y), (w - margin - 8, y)], fill=(175, 175, 175), width=3)
            d.line([(margin + 8, y + 4), (w - margin - 8, y + 4)], fill=(65, 65, 65), width=2)
        for x in range(margin + step, w - margin, step * 2):
            d.line([(x, margin + 8), (x, h - margin - 8)], fill=(135, 135, 135), width=2)
        d.ellipse(
            [w // 4, h // 4, 3 * w // 4, 3 * h // 4],
            fill=(130, 130, 130),
            outline=(225, 225, 225),
            width=4,
        )
        d.ellipse(
            [w // 3, h // 3, 2 * w // 3, 2 * h // 3],
            fill=(75, 75, 75),
            outline=(195, 195, 195),
            width=3,
        )

    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.save(buf, format="JPEG", quality=92)
    else:
        img.save(buf, format=fmt.upper())
    return buf.getvalue()


def make_blurry_image_bytes(size: Tuple[int, int] = (384, 384)) -> bytes:
    clear = Image.open(io.BytesIO(make_clear_radiograph_bytes(size=size)))
    blurred = clear.filter(ImageFilter.GaussianBlur(radius=14))
    buf = io.BytesIO()
    blurred.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def make_dark_image_bytes(size: Tuple[int, int] = (384, 384)) -> bytes:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    # Subtle structure in very dark range [0..14]
    arr[::8, :, :] = 10
    arr[:, ::8, :] = 14
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def make_overexposed_image_bytes(size: Tuple[int, int] = (384, 384)) -> bytes:
    arr = np.full((size[1], size[0], 3), 252, dtype=np.uint8)
    arr[100:260, 100:260, :] = 235
    arr[::10, :, :] = 240
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def make_low_res_image_bytes(size: Tuple[int, int] = (96, 96)) -> bytes:
    return make_clear_radiograph_bytes(size=size)


def make_colorful_non_radiology_bytes(size: Tuple[int, int] = (384, 384)) -> bytes:
    """Vivid RGB non-medical image to trigger chromaticity modality mismatch."""
    w, h = size
    img = Image.new("RGB", (w, h), color=(30, 180, 50))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, w - 20, h // 2], fill=(20, 110, 240), outline=(255, 220, 0), width=5)
    d.ellipse([w // 4, h // 4, 3 * w // 4, 3 * h // 4], fill=(235, 45, 45), outline=(255, 255, 255), width=4)
    for y in range(40, h - 40, 20):
        d.line([(30, y), (w - 30, y)], fill=(250, 180, 20), width=2)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def make_mock_raw_output(
    disease_type: DiseaseType,
    logits: List[float],
    tta_flip_logits: Optional[List[float]] = None,
    inference_ms: int = 45,
) -> RawInferenceOutput:
    spec = load_model_spec(disease_type)
    return RawInferenceOutput(
        disease_type=disease_type,
        model_version=spec.model_version,
        classes=spec.classes,
        positive_mapping=spec.positive_mapping,
        screening_threshold=spec.screening_threshold,
        logits=logits,
        inference_ms=inference_ms,
        tta_flip_logits=tta_flip_logits if tta_flip_logits is not None else list(logits),
        tensor_shape=[1, spec.channels, spec.height, spec.width],
    )


def mock_high_confidence_inference(
    preprocessed: PreprocessedTensor,
    enable_tta_consistency: Optional[bool] = None,
) -> RawInferenceOutput:
    """Deterministic high-confidence positive mock output for workflow tests."""
    dt = preprocessed.spec.disease_type
    if dt == DiseaseType.pneumonia:
        logits = [-1.5, 2.5]  # NORMAL vs PNEUMONIA -> P(PNEUMONIA) ~= 0.982
    elif dt == DiseaseType.bone_cancer:
        logits = [2.4, -1.3]  # Cancer vs Normal -> P(Cancer) ~= 0.976
    else:
        logits = [3.0, -1.0, -2.0, -1.0]  # glioma, meningioma, notumor, pituitary -> P(tumor) ~= 0.993
    return make_mock_raw_output(dt, logits=logits, tta_flip_logits=logits, inference_ms=42)
