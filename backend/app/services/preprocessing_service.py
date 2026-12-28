"""
Stage 3 — Gate 2: Model-Specific Input Validation & Preprocessing Service.

Each supported disease model uses its own documented preprocessing configuration
loaded from its respective metadata JSON file (Model/{disease}/*_metadata.json)
paired with its typed ModelPreprocessingProfile:
  - Pneumonia (Chest X-Ray): ResNet50, RGB, 224x224 BILINEAR, ImageNet mean/std, NCHW float32
  - Bone Cancer (Bone X-Ray): EfficientNet-B0, RGB, 224x224 BILINEAR, ImageNet mean/std, NCHW float32
  - Brain Tumor (Brain MRI): ResNet18, RGB, 224x224 BILINEAR, ImageNet mean/std, NCHW float32

Validates tensor rank, exact shape, channel count, dtype, finiteness, value bounds,
and non-degenerate variance before passing any input to the inference engine.
"""

from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.safety_config import (
    ModelPreprocessingProfile,
    get_preprocessing_profile,
)
from app.models.enums import DiseaseType


class PreprocessingError(Exception):
    """Controlled error raised when model preprocessing or tensor validation fails."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass
class ResolvedModelSpec:
    disease_type: DiseaseType
    model_name: str
    version: str
    model_version: str
    model_path: Path
    metadata_path: Path
    height: int
    width: int
    channels: int
    color_mode: str
    resampling: str
    mean: np.ndarray
    std: np.ndarray
    classes: List[str]
    positive_mapping: str
    screening_threshold: float
    normalized_value_bounds: Tuple[float, float]


@dataclass
class PreprocessedTensor:
    tensor: np.ndarray
    spec: ResolvedModelSpec
    source_width: int
    source_height: int
    source_mode: str
    validation_summary: Dict[str, Any]


RESAMPLING_MAP = {
    "BILINEAR": Image.BILINEAR,
    "BICUBIC": Image.BICUBIC,
    "LANCZOS": Image.LANCZOS,
    "NEAREST": Image.NEAREST,
}


def load_model_spec(disease_type: DiseaseType) -> ResolvedModelSpec:
    """Load model-specific preprocessing & metadata specification for the given disease."""
    profile: ModelPreprocessingProfile = get_preprocessing_profile(disease_type)
    model_path = profile.model_dir / profile.model_filename
    metadata_path = profile.model_dir / profile.metadata_filename

    metadata: Dict[str, Any] = {}
    if metadata_path.is_file():
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise PreprocessingError(
                code="INVALID_MODEL_METADATA",
                message=f"Metadata model untuk '{disease_type.value}' tidak dapat dibaca.",
                details={"disease_type": disease_type.value, "reason": type(exc).__name__},
            )

    model_name = str(metadata.get("model_name", profile.default_model_name))
    version = str(metadata.get("version", profile.default_version))
    input_size = metadata.get("input_size", list(profile.default_input_size))
    if not isinstance(input_size, list) or len(input_size) != 2:
        raise PreprocessingError(
            code="INVALID_MODEL_METADATA",
            message=f"Spesifikasi input_size model '{disease_type.value}' tidak valid.",
        )

    height = int(input_size[0])
    width = int(input_size[1])
    channels = int(metadata.get("channels", profile.default_channels))
    norm = metadata.get("normalization", {})
    mean_raw = norm.get("mean", list(profile.default_mean))
    std_raw = norm.get("std", list(profile.default_std))

    mean = np.array(mean_raw, dtype=np.float32)
    std = np.array(std_raw, dtype=np.float32)

    if mean.shape != (channels,) or std.shape != (channels,):
        raise PreprocessingError(
            code="INVALID_NORMALIZATION_CONFIG",
            message=f"Konfigurasi normalisasi mean/std tidak cocok dengan jumlah channel ({channels}).",
        )
    if np.any(std <= 0) or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise PreprocessingError(
            code="INVALID_NORMALIZATION_CONFIG",
            message="Parameter normalisasi model mengandung nilai tidak valid (std <= 0 atau non-finite).",
        )

    classes = list(metadata.get("classes", list(profile.default_classes)))
    threshold = float(metadata.get("screening_threshold", profile.default_screening_threshold))

    return ResolvedModelSpec(
        disease_type=disease_type,
        model_name=model_name,
        version=version,
        model_version=f"{model_name}-v{version}",
        model_path=model_path,
        metadata_path=metadata_path,
        height=height,
        width=width,
        channels=channels,
        color_mode=profile.color_mode,
        resampling=profile.resampling,
        mean=mean,
        std=std,
        classes=classes,
        positive_mapping=profile.positive_mapping,
        screening_threshold=threshold,
        normalized_value_bounds=profile.normalized_value_bounds,
    )


def validate_input_tensor(tensor: np.ndarray, spec: ResolvedModelSpec) -> Dict[str, Any]:
    """
    Strictly validate preprocessed tensor compatibility before inference.
    Raises PreprocessingError on any shape, dtype, channel, finiteness, or range violation.
    """
    expected_shape = (1, spec.channels, spec.height, spec.width)

    if not isinstance(tensor, np.ndarray):
        raise PreprocessingError(
            code="INVALID_TENSOR_TYPE",
            message="Output preprocessing bukan numpy ndarray.",
        )
    if tensor.ndim != 4:
        raise PreprocessingError(
            code="INVALID_TENSOR_RANK",
            message=f"Dimensi tensor tidak valid: rank={tensor.ndim}, diharapkan 4 (NCHW).",
            details={"actual_shape": list(tensor.shape), "expected_shape": list(expected_shape)},
        )
    if tuple(tensor.shape) != expected_shape:
        raise PreprocessingError(
            code="INVALID_TENSOR_SHAPE",
            message=f"Bentuk tensor {tuple(tensor.shape)} tidak cocok dengan model {expected_shape}.",
            details={"actual_shape": list(tensor.shape), "expected_shape": list(expected_shape)},
        )
    if tensor.dtype != np.float32:
        raise PreprocessingError(
            code="INVALID_TENSOR_DTYPE",
            message=f"Tipe data tensor '{tensor.dtype}' tidak valid; diharapkan float32.",
        )
    if not np.isfinite(tensor).all():
        raise PreprocessingError(
            code="NON_FINITE_TENSOR",
            message="Tensor hasil preprocessing mengandung nilai NaN atau Inf.",
        )

    min_val = float(np.min(tensor))
    max_val = float(np.max(tensor))
    std_val = float(np.std(tensor))
    low_bound, high_bound = spec.normalized_value_bounds
    if min_val < low_bound or max_val > high_bound:
        raise PreprocessingError(
            code="TENSOR_OUT_OF_BOUNDS",
            message=(
                f"Rentang nilai tensor ternormalisasi [{min_val:.3f}, {max_val:.3f}] "
                f"berada di luar batas aman [{low_bound}, {high_bound}]."
            ),
        )
    if std_val < 1e-6:
        raise PreprocessingError(
            code="DEGENERATE_TENSOR",
            message="Tensor hasil preprocessing bersifat konstan/degeneratif (varians ~ 0).",
        )

    return {
        "valid": True,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "channels": spec.channels,
        "min_value": round(min_val, 4),
        "max_value": round(max_val, 4),
        "mean_value": round(float(np.mean(tensor)), 4),
        "std_value": round(std_val, 4),
        "normalization_mean": [round(float(v), 4) for v in spec.mean.tolist()],
        "normalization_std": [round(float(v), 4) for v in spec.std.tolist()],
    }


def preprocess_for_model(
    image_input: Union[bytes, str, Path],
    disease_type: DiseaseType,
) -> PreprocessedTensor:
    """
    Execute Stage 3 (Gate 2) model-specific preprocessing and tensor validation.
    """
    spec = load_model_spec(disease_type)
    resampling_filter = RESAMPLING_MAP.get(spec.resampling.upper(), Image.BILINEAR)

    try:
        if isinstance(image_input, (str, Path)):
            path_obj = Path(image_input)
            if not path_obj.is_file():
                raise PreprocessingError(
                    code="IMAGE_NOT_FOUND",
                    message="Berkas citra tidak ditemukan untuk preprocessing.",
                )
            with Image.open(path_obj) as img:
                img.load()
                src_w, src_h = img.size
                src_mode = img.mode
                converted = img.convert(spec.color_mode)
                resized = converted.resize((spec.width, spec.height), resampling_filter)
        else:
            if not image_input:
                raise PreprocessingError(
                    code="EMPTY_IMAGE_BYTES",
                    message="Data citra kosong saat preprocessing.",
                )
            with Image.open(io.BytesIO(image_input)) as img:
                img.load()
                src_w, src_h = img.size
                src_mode = img.mode
                converted = img.convert(spec.color_mode)
                resized = converted.resize((spec.width, spec.height), resampling_filter)
    except PreprocessingError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise PreprocessingError(
            code="PREPROCESSING_DECODE_FAILED",
            message="Gagal mendekode atau mengubah ukuran citra pada tahap preprocessing.",
            details={"reason": type(exc).__name__},
        )

    arr = np.asarray(resized, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3 or arr.shape[2] != spec.channels:
        raise PreprocessingError(
            code="CHANNEL_MISMATCH",
            message=(
                f"Jumlah channel citra hasil konversi ({arr.shape}) tidak sesuai "
                f"kebutuhan model ({spec.channels} channel {spec.color_mode})."
            ),
        )

    # Scale to [0, 1] and apply per-model channel normalization
    arr = arr / 255.0
    arr = (arr - spec.mean) / spec.std
    tensor = np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...], dtype=np.float32)

    summary = validate_input_tensor(tensor, spec)
    return PreprocessedTensor(
        tensor=tensor,
        spec=spec,
        source_width=src_w,
        source_height=src_h,
        source_mode=src_mode,
        validation_summary=summary,
    )
