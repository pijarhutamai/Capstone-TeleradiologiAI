"""
Stage 2 — Gate 1: Deterministic Image Quality Assessment (IQA) Service.

Evaluates technical suitability of an uploaded medical image BEFORE AI inference
using deterministic NumPy + Pillow image-processing metrics with separate
configurable profiles for:
  - Chest X-Ray (pneumonia)
  - Bone X-Ray (bone_cancer)
  - Brain MRI (brain_tumor)

IMPORTANT LIMITATIONS:
- These checks measure technical image quality (sharpness, exposure, contrast,
  resolution, readability, basic artifact/chromaticity heuristics).
- They are NOT clinically validated diagnostic quality scores and cannot verify
  clinical positioning, inspiration depth, MRI pulse sequence, or anatomical view.
"""

from dataclasses import dataclass, field
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError

from app.core.safety_config import (
    ModalityIQAConfig,
    get_expected_modality,
    get_iqa_config,
    parse_modality_alias,
)
from app.models.enums import (
    DiseaseType,
    ImageQualityStatus,
    ModalityType,
    QualityFailureReason,
)

Image.MAX_IMAGE_PIXELS = 40_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = False

# Working cap for spatial-frequency / blur evaluation so Laplacian variance is consistent
# across high-megapixel scans vs 256-512px images without upscaling small images.
IQA_EVAL_MAX_SIDE = 512

FAILURE_TO_RETAKE_ACTION: Dict[QualityFailureReason, str] = {
    QualityFailureReason.IMAGE_TOO_BLURRY: "UPLOAD_CLEARER_IMAGE",
    QualityFailureReason.IMAGE_TOO_DARK: "UPLOAD_BETTER_EXPOSED_IMAGE",
    QualityFailureReason.IMAGE_OVEREXPOSED: "UPLOAD_LESS_EXPOSED_IMAGE",
    QualityFailureReason.INSUFFICIENT_RESOLUTION: "UPLOAD_HIGHER_RESOLUTION_IMAGE",
    QualityFailureReason.INVALID_IMAGE_DIMENSIONS: "UPLOAD_VALID_DIMENSIONS_IMAGE",
    QualityFailureReason.CORRUPTED_IMAGE: "REUPLOAD_UNCORRUPTED_IMAGE",
    QualityFailureReason.UNSUPPORTED_FORMAT: "UPLOAD_SUPPORTED_IMAGE_FORMAT",
    QualityFailureReason.MODALITY_MISMATCH: "UPLOAD_MATCHING_MODALITY_IMAGE",
    QualityFailureReason.LOW_CONTRAST: "UPLOAD_HIGHER_CONTRAST_IMAGE",
    QualityFailureReason.SEVERE_ARTIFACTS: "RETAKE_WITHOUT_ARTIFACTS",
}

IQA_LIMITATIONS_NOTE = (
    "Image Quality Assessment uses deterministic technical metrics (Laplacian variance, "
    "luminance exposure/contrast statistics, resolution, artifact heuristics, and grayscale "
    "chromaticity screening). Thresholds are configurable engineering safeguards and are NOT "
    "clinically validated diagnostic quality standards."
)


@dataclass
class IQAResult:
    quality_status: ImageQualityStatus
    quality_score: float
    modality: ModalityType
    checks: Dict[str, Dict[str, Any]]
    issues: List[Dict[str, Any]] = field(default_factory=list)
    failure_reason: Optional[QualityFailureReason] = None
    recommended_action: Optional[str] = None
    retake_instruction: Optional[str] = None
    allow_inference: bool = True
    width: Optional[int] = None
    height: Optional[int] = None
    limitations_note: str = IQA_LIMITATIONS_NOTE

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "status": self.quality_status.value,
            "quality_status": self.quality_status.value,
            "quality_score": round(self.quality_score, 4),
            "modality": self.modality.value,
            "checks": self.checks,
            "issues": self.issues,
            "failure_reason": self.failure_reason.value if self.failure_reason else None,
            "recommended_action": self.recommended_action,
            "retake_instruction": self.retake_instruction,
            "allow_inference": self.allow_inference,
            "dimensions": (
                {"width": self.width, "height": self.height}
                if self.width is not None and self.height is not None
                else None
            ),
            "limitations_note": self.limitations_note,
        }
        return payload


def _resize_for_eval(img: Image.Image) -> Image.Image:
    """Downscale large images to max side IQA_EVAL_MAX_SIDE; never upscale small images."""
    w, h = img.size
    longest = max(w, h)
    if longest <= IQA_EVAL_MAX_SIDE:
        return img
    scale = IQA_EVAL_MAX_SIDE / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.BILINEAR)


def _compute_laplacian_variance(gray: np.ndarray) -> tuple[float, float]:
    """
    Compute 4-neighbor discrete Laplacian variance on float32 grayscale [0..255].
    Returns (global_variance, foreground_variance).
    """
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0, 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    global_var = float(np.var(lap))
    fg_mask = gray[1:-1, 1:-1] > 10.0
    if int(np.sum(fg_mask)) >= 64:
        fg_var = float(np.var(lap[fg_mask]))
    else:
        fg_var = global_var
    return global_var, fg_var


def _compute_chromaticity(rgb_float: np.ndarray) -> tuple[float, float, float]:
    """
    Compute HSV saturation and inter-channel RGB divergence on [0..1] RGB image.
    Used as a non-radiological color-image screening heuristic.
    """
    cmax = rgb_float.max(axis=2)
    cmin = rgb_float.min(axis=2)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)

    # Evaluate saturation on non-black regions so dark MRI borders do not dilute color photos
    non_black = cmax > 0.08
    if np.any(non_black):
        mean_sat = float(np.mean(sat[non_black]))
        colored_ratio = float(np.mean(sat[non_black] > 0.30))
    else:
        mean_sat = 0.0
        colored_ratio = 0.0

    rgb_spread = float(
        np.mean(
            (
                np.abs(rgb_float[:, :, 0] - rgb_float[:, :, 1])
                + np.abs(rgb_float[:, :, 1] - rgb_float[:, :, 2])
                + np.abs(rgb_float[:, :, 0] - rgb_float[:, :, 2])
            )
            / 3.0
        )
    )
    return mean_sat, colored_ratio, rgb_spread


def _compute_artifact_metrics(gray: np.ndarray) -> Dict[str, float]:
    """
    Estimate severe deterministic degradation:
    - unique_levels: quantized / blank / flat signal detection
    - blockiness_ratio: 8x8 JPEG block boundary discontinuity vs interior differences
    - impulse_noise_ratio: fraction of extreme 0/255 pixels sharply isolated from neighbors
    """
    unique_levels = int(np.unique(np.clip(gray, 0, 255).astype(np.uint8)).size)

    # 8-pixel boundary blockiness estimate
    h, w = gray.shape
    blockiness_ratio = 1.0
    if h >= 32 and w >= 32:
        dh = np.abs(np.diff(gray, axis=1))
        dv = np.abs(np.diff(gray, axis=0))
        h_bound_idx = np.arange(7, w - 1, 8)
        v_bound_idx = np.arange(7, h - 1, 8)
        h_mask = np.zeros(w - 1, dtype=bool)
        h_mask[h_bound_idx] = True
        v_mask = np.zeros(h - 1, dtype=bool)
        v_mask[v_bound_idx] = True

        bound_diff = 0.5 * (
            float(np.mean(dh[:, h_mask])) + float(np.mean(dv[v_mask, :]))
        )
        inner_diff = 0.5 * (
            float(np.mean(dh[:, ~h_mask])) + float(np.mean(dv[~v_mask, :]))
        )
        if inner_diff >= 1.5:
            blockiness_ratio = bound_diff / inner_diff

    # Salt-and-pepper isolated extreme impulse noise estimate
    impulse_noise_ratio = 0.0
    if h >= 3 and w >= 3:
        center = gray[1:-1, 1:-1]
        neighbor_mean = 0.25 * (
            gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        )
        extreme = (center <= 2.0) | (center >= 253.0)
        spike = np.abs(center - neighbor_mean) > 85.0
        impulse_noise_ratio = float(np.mean(extreme & spike))

    return {
        "unique_intensity_levels": float(unique_levels),
        "blockiness_ratio": round(blockiness_ratio, 4),
        "impulse_noise_ratio": round(impulse_noise_ratio, 4),
    }


def _compute_quality_score(
    cfg: ModalityIQAConfig,
    width: int,
    height: int,
    lap_var: float,
    mean_brightness: float,
    contrast_std: float,
    overexposed_ratio: float,
    passed_all_mandatory: bool,
) -> float:
    """
    Deterministic technical image-readiness score in [0.0, 1.0].
    NOT a clinical diagnostic quality score.
    """
    # Sharpness subscore
    blur_score = min(1.0, max(0.0, lap_var / max(cfg.target_laplacian_variance, 1.0)))

    # Brightness centering subscore
    ideal_low, ideal_high = cfg.ideal_brightness_range
    if ideal_low <= mean_brightness <= ideal_high:
        bright_score = 1.0
    elif mean_brightness < ideal_low:
        denom = max(ideal_low - cfg.min_mean_brightness, 1.0)
        bright_score = max(0.0, 1.0 - (ideal_low - mean_brightness) / denom)
    else:
        denom = max(cfg.max_mean_brightness - ideal_high, 1.0)
        bright_score = max(0.0, 1.0 - (mean_brightness - ideal_high) / denom)
    bright_score *= max(0.0, 1.0 - overexposed_ratio)

    # Contrast subscore
    contrast_score = min(1.0, max(0.0, contrast_std / max(cfg.min_contrast_std * 2.5, 1.0)))

    # Resolution subscore
    min_dim = min(width, height)
    res_score = min(1.0, max(0.0, min_dim / max(float(cfg.recommended_min_dimension), 1.0)))

    raw_score = 0.35 * blur_score + 0.25 * bright_score + 0.25 * contrast_score + 0.15 * res_score
    if not passed_all_mandatory:
        raw_score = min(raw_score, 0.49)
    return round(float(np.clip(raw_score, 0.0, 1.0)), 4)


def assess_image_quality(
    image_input: Union[bytes, str, Path],
    disease_type: DiseaseType,
    declared_modality: Optional[str] = None,
    config_override: Optional[ModalityIQAConfig] = None,
) -> IQAResult:
    """
    Run Stage 2 (Gate 1) Image Quality Assessment for the specified disease/modality.
    """
    expected_modality = get_expected_modality(disease_type)
    cfg = config_override or get_iqa_config(disease_type)
    checks: Dict[str, Dict[str, Any]] = {}
    issues: List[Dict[str, Any]] = []
    mandatory_failures: List[QualityFailureReason] = []

    # 1. Image readability & integrity check
    try:
        if isinstance(image_input, (str, Path)):
            path_obj = Path(image_input)
            if not path_obj.is_file():
                raise FileNotFoundError("Image file not found")
            raw_bytes = path_obj.read_bytes()
        else:
            raw_bytes = image_input

        if not raw_bytes:
            raise ValueError("Empty image content")

        with Image.open(io.BytesIO(raw_bytes)) as img_v:
            img_v.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img_loaded:
            img_loaded.load()
            width, height = img_loaded.size
            rgb_img = img_loaded.convert("RGB")
            rgb_img.load()
    except (
        FileNotFoundError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
        ValueError,
    ):
        checks["image_integrity"] = {
            "status": "FAIL",
            "value": False,
            "message": "Citra rusak atau tidak dapat dibaca secara utuh.",
        }
        issues.append(
            {
                "code": QualityFailureReason.CORRUPTED_IMAGE.value,
                "check": "image_integrity",
                "severity": "ERROR",
                "message": "Berkas citra rusak atau tidak dapat didekode.",
            }
        )
        return IQAResult(
            quality_status=ImageQualityStatus.FAIL,
            quality_score=0.0,
            modality=expected_modality,
            checks=checks,
            issues=issues,
            failure_reason=QualityFailureReason.CORRUPTED_IMAGE,
            recommended_action="RETAKE",
            retake_instruction=FAILURE_TO_RETAKE_ACTION[QualityFailureReason.CORRUPTED_IMAGE],
            allow_inference=False,
        )

    checks["image_integrity"] = {
        "status": "PASS",
        "value": True,
        "message": "Citra berhasil diverifikasi dan didekode utuh.",
    }

    # 2. Resolution & Dimensions check
    if width <= 0 or height <= 0:
        checks["resolution"] = {
            "status": "FAIL",
            "value": {"width": width, "height": height},
            "threshold": {"min_width": cfg.min_width, "min_height": cfg.min_height},
        }
        mandatory_failures.append(QualityFailureReason.INVALID_IMAGE_DIMENSIONS)
        issues.append(
            {
                "code": QualityFailureReason.INVALID_IMAGE_DIMENSIONS.value,
                "check": "resolution",
                "severity": "ERROR",
                "message": "Dimensi citra tidak valid.",
            }
        )
    else:
        aspect_ratio = max(width / height, height / width)
        if aspect_ratio > cfg.max_aspect_ratio:
            checks["resolution"] = {
                "status": "FAIL",
                "value": {
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(aspect_ratio, 3),
                },
                "threshold": {
                    "min_width": cfg.min_width,
                    "min_height": cfg.min_height,
                    "max_aspect_ratio": cfg.max_aspect_ratio,
                },
            }
            mandatory_failures.append(QualityFailureReason.INVALID_IMAGE_DIMENSIONS)
            issues.append(
                {
                    "code": QualityFailureReason.INVALID_IMAGE_DIMENSIONS.value,
                    "check": "resolution",
                    "severity": "ERROR",
                    "message": (
                        f"Rasio aspek citra ({aspect_ratio:.2f}:1) tidak sesuai batas wajar "
                        f"{cfg.display_name} (maksimal {cfg.max_aspect_ratio:.1f}:1)."
                    ),
                }
            )
        elif width < cfg.min_width or height < cfg.min_height:
            checks["resolution"] = {
                "status": "FAIL",
                "value": {"width": width, "height": height},
                "threshold": {"min_width": cfg.min_width, "min_height": cfg.min_height},
            }
            mandatory_failures.append(QualityFailureReason.INSUFFICIENT_RESOLUTION)
            issues.append(
                {
                    "code": QualityFailureReason.INSUFFICIENT_RESOLUTION.value,
                    "check": "resolution",
                    "severity": "ERROR",
                    "message": (
                        f"Resolusi citra terlalu rendah ({width}x{height}px). "
                        f"Minimum untuk {cfg.display_name} adalah {cfg.min_width}x{cfg.min_height}px."
                    ),
                }
            )
        else:
            checks["resolution"] = {
                "status": "PASS",
                "value": {
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(aspect_ratio, 3),
                },
                "threshold": {
                    "min_width": cfg.min_width,
                    "min_height": cfg.min_height,
                    "recommended_min_dimension": cfg.recommended_min_dimension,
                },
            }
            if min(width, height) < cfg.recommended_min_dimension:
                issues.append(
                    {
                        "code": "BELOW_RECOMMENDED_RESOLUTION",
                        "check": "resolution",
                        "severity": "WARNING",
                        "message": (
                            f"Resolusi {width}x{height}px memenuhi batas minimum ({cfg.min_width}x{cfg.min_height}px) "
                            f"namun di bawah resolusi anjuran ({cfg.recommended_min_dimension}px)."
                        ),
                    }
                )

    # Prepare evaluation arrays (downscaled only if > 512px)
    rgb_eval = _resize_for_eval(rgb_img)
    rgb_float = np.asarray(rgb_eval, dtype=np.float32) / 255.0
    gray = np.asarray(rgb_eval.convert("L"), dtype=np.float32)

    if not np.isfinite(gray).all() or not np.isfinite(rgb_float).all():
        checks["image_integrity"]["status"] = "FAIL"
        mandatory_failures.append(QualityFailureReason.CORRUPTED_IMAGE)
        issues.append(
            {
                "code": QualityFailureReason.CORRUPTED_IMAGE.value,
                "check": "image_integrity",
                "severity": "ERROR",
                "message": "Nilai piksel citra mengandung angka non-finite.",
            }
        )

    # 3. Modality Consistency check (explicit metadata + grayscale chromaticity heuristic)
    mean_sat, colored_ratio, rgb_spread = _compute_chromaticity(rgb_float)
    modality_failed = False
    modality_msg = "Citra konsisten dengan profil radiologi grayscale."
    if declared_modality:
        parsed_mod = parse_modality_alias(declared_modality)
        if parsed_mod != expected_modality:
            modality_failed = True
            modality_msg = (
                f"Modalitas citra ('{declared_modality}') tidak cocok dengan pemeriksaan "
                f"'{disease_type.value}' (diharapkan '{expected_modality.value}')."
            )

    if not modality_failed and (
        mean_sat > cfg.max_mean_hsv_saturation and colored_ratio > cfg.max_colored_pixel_ratio
    ):
        modality_failed = True
        modality_msg = (
            f"Citra memiliki saturasi warna tinggi (mean_saturation={mean_sat:.3f}, "
            f"colored_ratio={colored_ratio:.3f}) yang tidak sesuai karakteristik citra "
            f"radiologi grayscale ({cfg.display_name})."
        )

    if modality_failed:
        checks["modality_consistency"] = {
            "status": "FAIL",
            "value": {
                "expected_modality": expected_modality.value,
                "declared_modality": declared_modality,
                "mean_hsv_saturation": round(mean_sat, 4),
                "colored_pixel_ratio": round(colored_ratio, 4),
                "rgb_channel_spread": round(rgb_spread, 4),
            },
            "threshold": {
                "max_mean_hsv_saturation": cfg.max_mean_hsv_saturation,
                "max_colored_pixel_ratio": cfg.max_colored_pixel_ratio,
            },
            "message": modality_msg,
        }
        mandatory_failures.append(QualityFailureReason.MODALITY_MISMATCH)
        issues.append(
            {
                "code": QualityFailureReason.MODALITY_MISMATCH.value,
                "check": "modality_consistency",
                "severity": "ERROR",
                "message": modality_msg,
            }
        )
    else:
        checks["modality_consistency"] = {
            "status": "PASS",
            "value": {
                "expected_modality": expected_modality.value,
                "declared_modality": declared_modality,
                "mean_hsv_saturation": round(mean_sat, 4),
                "colored_pixel_ratio": round(colored_ratio, 4),
                "rgb_channel_spread": round(rgb_spread, 4),
            },
            "threshold": {
                "max_mean_hsv_saturation": cfg.max_mean_hsv_saturation,
                "max_colored_pixel_ratio": cfg.max_colored_pixel_ratio,
            },
            "message": modality_msg,
        }

    # 4. Brightness & Exposure check
    mean_b = float(np.mean(gray))
    median_b = float(np.median(gray))
    underexposed_ratio = float(np.mean(gray <= 5.0))
    overexposed_ratio = float(np.mean(gray >= 250.0))

    brightness_status = "PASS"
    if mean_b < cfg.min_mean_brightness or underexposed_ratio > cfg.max_underexposed_ratio:
        brightness_status = "FAIL"
        mandatory_failures.append(QualityFailureReason.IMAGE_TOO_DARK)
        issues.append(
            {
                "code": QualityFailureReason.IMAGE_TOO_DARK.value,
                "check": "brightness",
                "severity": "ERROR",
                "message": (
                    f"Citra terlalu gelap (mean={mean_b:.1f}, min={cfg.min_mean_brightness:.1f}, "
                    f"underexposed_ratio={underexposed_ratio:.2%})."
                ),
            }
        )
    elif mean_b > cfg.max_mean_brightness or overexposed_ratio > cfg.max_overexposed_ratio:
        brightness_status = "FAIL"
        mandatory_failures.append(QualityFailureReason.IMAGE_OVEREXPOSED)
        issues.append(
            {
                "code": QualityFailureReason.IMAGE_OVEREXPOSED.value,
                "check": "brightness",
                "severity": "ERROR",
                "message": (
                    f"Citra terlalu terang / overexposed (mean={mean_b:.1f}, max={cfg.max_mean_brightness:.1f}, "
                    f"overexposed_ratio={overexposed_ratio:.2%})."
                ),
            }
        )

    checks["brightness"] = {
        "status": brightness_status,
        "value": round(mean_b, 2),
        "details": {
            "mean": round(mean_b, 2),
            "median": round(median_b, 2),
            "underexposed_ratio": round(underexposed_ratio, 4),
            "overexposed_ratio": round(overexposed_ratio, 4),
        },
        "threshold": {
            "min_mean": cfg.min_mean_brightness,
            "max_mean": cfg.max_mean_brightness,
            "max_underexposed_ratio": cfg.max_underexposed_ratio,
            "max_overexposed_ratio": cfg.max_overexposed_ratio,
        },
    }

    # 5. Blur / Sharpness check (Laplacian variance)
    lap_var, fg_lap_var = _compute_laplacian_variance(gray)
    blur_status = "PASS"
    if lap_var < cfg.min_laplacian_variance:
        blur_status = "FAIL"
        mandatory_failures.append(QualityFailureReason.IMAGE_TOO_BLURRY)
        issues.append(
            {
                "code": QualityFailureReason.IMAGE_TOO_BLURRY.value,
                "check": "blur",
                "severity": "ERROR",
                "message": (
                    f"Citra terlalu buram / kurang tajam (Laplacian variance={lap_var:.2f}, "
                    f"minimum {cfg.display_name}={cfg.min_laplacian_variance:.1f})."
                ),
            }
        )

    checks["blur"] = {
        "status": blur_status,
        "value": round(lap_var, 2),
        "details": {
            "laplacian_variance": round(lap_var, 2),
            "foreground_laplacian_variance": round(fg_lap_var, 2),
        },
        "threshold": {
            "min_laplacian_variance": cfg.min_laplacian_variance,
            "target_laplacian_variance": cfg.target_laplacian_variance,
        },
    }

    # 6. Contrast check
    contrast_std = float(np.std(gray))
    p05 = float(np.percentile(gray, 5))
    p95 = float(np.percentile(gray, 95))
    dynamic_range = p95 - p05
    contrast_status = "PASS"
    if contrast_std < cfg.min_contrast_std or dynamic_range < cfg.min_dynamic_range_p95_p05:
        contrast_status = "FAIL"
        mandatory_failures.append(QualityFailureReason.LOW_CONTRAST)
        issues.append(
            {
                "code": QualityFailureReason.LOW_CONTRAST.value,
                "check": "contrast",
                "severity": "ERROR",
                "message": (
                    f"Kontras citra terlalu rendah (std={contrast_std:.2f}, dynamic_range_p95_p05={dynamic_range:.1f})."
                ),
            }
        )

    checks["contrast"] = {
        "status": contrast_status,
        "value": round(contrast_std, 2),
        "details": {
            "std_intensity": round(contrast_std, 2),
            "p05": round(p05, 2),
            "p95": round(p95, 2),
            "dynamic_range_p95_p05": round(dynamic_range, 2),
        },
        "threshold": {
            "min_contrast_std": cfg.min_contrast_std,
            "min_dynamic_range_p95_p05": cfg.min_dynamic_range_p95_p05,
        },
    }

    # 7. Severe artifact / degradation check
    artifact_metrics = _compute_artifact_metrics(gray)
    artifact_status = "PASS"
    if (
        artifact_metrics["unique_intensity_levels"] < cfg.min_unique_intensity_levels
        or artifact_metrics["blockiness_ratio"] > cfg.max_blockiness_ratio
        or artifact_metrics["impulse_noise_ratio"] > cfg.max_impulse_noise_ratio
    ):
        artifact_status = "FAIL"
        mandatory_failures.append(QualityFailureReason.SEVERE_ARTIFACTS)
        issues.append(
            {
                "code": QualityFailureReason.SEVERE_ARTIFACTS.value,
                "check": "artifacts",
                "severity": "ERROR",
                "message": (
                    "Terdeteksi degradasi visual atau artefak berat pada citra "
                    f"(unique_levels={int(artifact_metrics['unique_intensity_levels'])}, "
                    f"blockiness={artifact_metrics['blockiness_ratio']:.2f}, "
                    f"impulse_noise={artifact_metrics['impulse_noise_ratio']:.2%})."
                ),
            }
        )

    checks["artifacts"] = {
        "status": artifact_status,
        "value": artifact_metrics,
        "threshold": {
            "min_unique_intensity_levels": cfg.min_unique_intensity_levels,
            "max_blockiness_ratio": cfg.max_blockiness_ratio,
            "max_impulse_noise_ratio": cfg.max_impulse_noise_ratio,
        },
    }

    # Deterministic priority order for primary failure reason
    priority_order = [
        QualityFailureReason.CORRUPTED_IMAGE,
        QualityFailureReason.UNSUPPORTED_FORMAT,
        QualityFailureReason.INVALID_IMAGE_DIMENSIONS,
        QualityFailureReason.INSUFFICIENT_RESOLUTION,
        QualityFailureReason.MODALITY_MISMATCH,
        QualityFailureReason.IMAGE_TOO_DARK,
        QualityFailureReason.IMAGE_OVEREXPOSED,
        QualityFailureReason.IMAGE_TOO_BLURRY,
        QualityFailureReason.LOW_CONTRAST,
        QualityFailureReason.SEVERE_ARTIFACTS,
    ]
    primary_failure: Optional[QualityFailureReason] = None
    for reason in priority_order:
        if reason in mandatory_failures:
            primary_failure = reason
            break

    passed = primary_failure is None
    quality_score = _compute_quality_score(
        cfg=cfg,
        width=width,
        height=height,
        lap_var=lap_var,
        mean_brightness=mean_b,
        contrast_std=contrast_std,
        overexposed_ratio=overexposed_ratio,
        passed_all_mandatory=passed,
    )

    return IQAResult(
        quality_status=ImageQualityStatus.PASS if passed else ImageQualityStatus.FAIL,
        quality_score=quality_score,
        modality=expected_modality,
        checks=checks,
        issues=issues,
        failure_reason=primary_failure,
        recommended_action=None if passed else "RETAKE",
        retake_instruction=(
            None if passed else FAILURE_TO_RETAKE_ACTION.get(primary_failure, "UPLOAD_CLEARER_IMAGE")
        ),
        allow_inference=passed,
        width=width,
        height=height,
    )
