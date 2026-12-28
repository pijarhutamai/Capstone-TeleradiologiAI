"""
Stage 4 — Gate 3a: AI Model Inference Execution Service.

Executes the disease-specific ONNX model (ResNet50 for Pneumonia, EfficientNet-B0 for
Bone Cancer, ResNet18 for Brain Tumor) on a Gate-2-validated input tensor.

SAFETY RULES:
- Never fabricates mock or random diagnostic predictions when a model file or runtime
  is missing or fails; raises a controlled InferenceExecutionError instead so the
  examination transitions cleanly to AI_FAILED rather than emitting misleading results.
- Validates ONNX model input shape compatibility before execution.
- Optionally executes a deterministic horizontal-flip Test-Time Augmentation (TTA) pass
  when configured, enabling genuine orientation-consistency assessment in Stage 4b.
"""

from collections import OrderedDict
from dataclasses import dataclass
import gc
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.core.safety_config import get_selective_prediction_config
from app.models.enums import DiseaseType
from app.services.preprocessing_service import PreprocessedTensor, ResolvedModelSpec

MAX_CACHED_AI_MODELS = max(1, int(os.getenv("MAX_CACHED_AI_MODELS", "1")))
_ort_sessions: "OrderedDict[str, Tuple[Any, str, List[Any]]]" = OrderedDict()


class InferenceExecutionError(Exception):
    """Controlled error raised when model loading or ONNX inference fails."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass
class RawInferenceOutput:
    disease_type: DiseaseType
    model_version: str
    classes: List[str]
    positive_mapping: str
    screening_threshold: float
    logits: List[float]
    inference_ms: int
    tta_flip_logits: Optional[List[float]] = None
    tensor_shape: Optional[List[int]] = None


def clear_model_cache() -> None:
    """Evict cached ONNX sessions (useful for memory management or tests)."""
    _ort_sessions.clear()
    gc.collect()


def _create_ort_session(model_path: Path) -> Tuple[Any, str, List[Any]]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise InferenceExecutionError(
            code="INFERENCE_RUNTIME_UNAVAILABLE",
            message="Runtime inferensi AI (onnxruntime) tidak tersedia pada lingkungan server.",
            details={"missing_dependency": "onnxruntime"},
        ) from exc

    if not model_path.is_file():
        raise InferenceExecutionError(
            code="MODEL_ARTIFACT_MISSING",
            message="Berkas bobot model AI tidak ditemukan di server.",
            details={"model_filename": model_path.name},
        )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False

    try:
        session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        input_meta = session.get_inputs()[0]
        return session, input_meta.name, list(input_meta.shape)
    except Exception as exc:
        raise InferenceExecutionError(
            code="MODEL_LOAD_FAILED",
            message="Gagal memuat sesi model AI untuk inferensi.",
            details={"reason": type(exc).__name__},
        ) from exc


def _get_cached_session(spec: ResolvedModelSpec) -> Tuple[Any, str, List[Any]]:
    cache_key = spec.disease_type.value
    if cache_key in _ort_sessions:
        _ort_sessions.move_to_end(cache_key)
        return _ort_sessions[cache_key]

    while len(_ort_sessions) >= MAX_CACHED_AI_MODELS:
        _, evicted = _ort_sessions.popitem(last=False)
        del evicted
        gc.collect()

    loaded = _create_ort_session(spec.model_path)
    _ort_sessions[cache_key] = loaded
    return loaded


def _validate_session_input_compatibility(
    tensor_shape: Tuple[int, ...],
    model_input_shape: List[Any],
) -> None:
    """Confirm preprocessed tensor shape matches ONNX graph input specification."""
    if len(model_input_shape) != len(tensor_shape):
        raise InferenceExecutionError(
            code="MODEL_INPUT_COMPATIBILITY_ERROR",
            message=(
                f"Rank input tensor ({len(tensor_shape)}) tidak cocok dengan input model ONNX "
                f"({len(model_input_shape)})."
            ),
        )

    for idx, (actual_dim, expected_dim) in enumerate(zip(tensor_shape, model_input_shape)):
        if isinstance(expected_dim, int) and expected_dim > 0 and actual_dim != expected_dim:
            raise InferenceExecutionError(
                code="MODEL_INPUT_COMPATIBILITY_ERROR",
                message=(
                    f"Dimensi tensor pada axis {idx} ({actual_dim}) tidak cocok dengan "
                    f"input model ONNX ({expected_dim})."
                ),
            )


def execute_model_inference(
    preprocessed: PreprocessedTensor,
    enable_tta_consistency: Optional[bool] = None,
) -> RawInferenceOutput:
    """
    Execute the disease-specific ONNX model on a validated preprocessed tensor.
    """
    spec = preprocessed.spec
    sp_cfg = get_selective_prediction_config(spec.disease_type)
    run_tta = (
        enable_tta_consistency
        if enable_tta_consistency is not None
        else (settings.SAFETY_ENABLE_TTA_CONSISTENCY and sp_cfg.enable_tta_flip_consistency)
    )

    session, input_name, model_input_shape = _get_cached_session(spec)
    _validate_session_input_compatibility(tuple(preprocessed.tensor.shape), model_input_shape)

    t0 = time.perf_counter()
    try:
        raw_out = session.run(None, {input_name: preprocessed.tensor})
        if not raw_out or len(raw_out) == 0:
            raise InferenceExecutionError(
                code="EMPTY_MODEL_OUTPUT",
                message="Model AI mengembalikan output kosong.",
            )
        logits_arr = np.asarray(raw_out[0], dtype=np.float32)
        if logits_arr.ndim == 2 and logits_arr.shape[0] == 1:
            logits_vec = logits_arr[0]
        elif logits_arr.ndim == 1:
            logits_vec = logits_arr
        else:
            raise InferenceExecutionError(
                code="UNEXPECTED_MODEL_OUTPUT_SHAPE",
                message=f"Bentuk output model AI tidak terduga: {list(logits_arr.shape)}.",
            )

        tta_flip_logits: Optional[List[float]] = None
        if run_tta:
            flipped_tensor = np.ascontiguousarray(
                preprocessed.tensor[:, :, :, ::-1],
                dtype=np.float32,
            )
            flip_out = session.run(None, {input_name: flipped_tensor})
            if flip_out and len(flip_out) > 0:
                flip_arr = np.asarray(flip_out[0], dtype=np.float32)
                flip_vec = flip_arr[0] if (flip_arr.ndim == 2 and flip_arr.shape[0] == 1) else flip_arr
                if flip_vec.ndim == 1:
                    tta_flip_logits = [float(v) for v in flip_vec.tolist()]

    except InferenceExecutionError:
        raise
    except Exception as exc:
        raise InferenceExecutionError(
            code="INFERENCE_RUNTIME_ERROR",
            message="Terjadi kegagalan teknis saat menjalankan inferensi model AI.",
            details={"reason": type(exc).__name__},
        ) from exc

    duration_ms = max(1, int((time.perf_counter() - t0) * 1000))

    return RawInferenceOutput(
        disease_type=spec.disease_type,
        model_version=spec.model_version,
        classes=spec.classes,
        positive_mapping=spec.positive_mapping,
        screening_threshold=spec.screening_threshold,
        logits=[float(v) for v in logits_vec.tolist()],
        inference_ms=duration_ms,
        tta_flip_logits=tta_flip_logits,
        tensor_shape=list(preprocessed.tensor.shape),
    )
