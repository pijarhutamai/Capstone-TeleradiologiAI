"""
Stage 4 — Gate 3b: Model Output Validation & Uncertainty Assessment Service.

Evaluates raw model inference outputs using mathematically grounded, transparent,
and testable reliability criteria:
1. Model output validity: expected class count, finite logits, valid softmax sum.
2. Softmax screening confidence & decision margin (explicitly documented as
   uncalibrated model score, NOT clinical confidence).
3. Normalized Shannon predictive entropy:
   - Binary screening entropy H_bin(p_pos, p_neg) / ln(2) in [0.0, 1.0].
   - Multi-class entropy H_multi(p_1..p_K) / ln(K) in [0.0, 1.0] (crucial for
     4-class Brain MRI where high binary tumor sum can mask subtype confusion).
4. Horizontal-flip TTA consistency (when available): verifies that a simple
   horizontal reflection does not invert the binary screening decision or swing
   probability beyond the configured tolerance.

EXPLICIT LIMITATIONS:
- Softmax probability is NOT clinically calibrated confidence (no temperature-scaling
  calibration set is bundled in this repository).
- Ensemble disagreement and MC-Dropout epistemic uncertainty are NOT available
  because each disease currently deploys a single deterministic ONNX model.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.safety_config import (
    SelectivePredictionConfig,
    get_selective_prediction_config,
)
from app.models.enums import AbstainReason, PredictionResult
from app.services.ai_inference_service import RawInferenceOutput


@dataclass
class UncertaintyAssessment:
    output_valid: bool
    is_reliable: bool
    predicted_result: Optional[PredictionResult]
    confidence_score: Optional[float]
    p_positive: Optional[float]
    p_negative: Optional[float]
    decision_margin: Optional[float]
    binary_entropy: Optional[float]
    multiclass_entropy: Optional[float]
    uncertainty_score: Optional[float]
    class_probabilities: Dict[str, float] = field(default_factory=dict)
    tta_checked: bool = False
    tta_consistent: Optional[bool] = None
    tta_probability_delta: Optional[float] = None
    tta_label_agreement: Optional[bool] = None
    abstain_reason: Optional[AbstainReason] = None
    checks: Dict[str, Any] = field(default_factory=dict)
    limitations_note: str = ""

    def to_details_dict(self) -> Dict[str, Any]:
        return {
            "output_valid": self.output_valid,
            "is_reliable": self.is_reliable,
            "uncalibrated_softmax_confidence": (
                round(self.confidence_score, 4) if self.confidence_score is not None else None
            ),
            "p_positive": round(self.p_positive, 4) if self.p_positive is not None else None,
            "p_negative": round(self.p_negative, 4) if self.p_negative is not None else None,
            "decision_margin": (
                round(self.decision_margin, 4) if self.decision_margin is not None else None
            ),
            "binary_entropy": (
                round(self.binary_entropy, 4) if self.binary_entropy is not None else None
            ),
            "multiclass_entropy": (
                round(self.multiclass_entropy, 4) if self.multiclass_entropy is not None else None
            ),
            "uncertainty_score": (
                round(self.uncertainty_score, 4) if self.uncertainty_score is not None else None
            ),
            "class_probabilities": {
                k: round(float(v), 4) for k, v in self.class_probabilities.items()
            },
            "tta_consistency": {
                "checked": self.tta_checked,
                "consistent": self.tta_consistent,
                "probability_delta": (
                    round(self.tta_probability_delta, 4)
                    if self.tta_probability_delta is not None
                    else None
                ),
                "label_agreement": self.tta_label_agreement,
            },
            "abstain_reason": self.abstain_reason.value if self.abstain_reason else None,
            "checks": self.checks,
            "limitations_note": self.limitations_note,
        }


def _safe_softmax(logits: List[float]) -> Optional[np.ndarray]:
    if not logits or len(logits) < 2:
        return None
    if any((not isinstance(v, (int, float)) or not math.isfinite(float(v))) for v in logits):
        return None
    arr = np.array([float(v) for v in logits], dtype=np.float64)
    shifted = arr - np.max(arr)
    exp = np.exp(shifted)
    denom = float(np.sum(exp))
    if not math.isfinite(denom) or denom <= 0.0:
        return None
    probs = exp / denom
    if not np.isfinite(probs).all():
        return None
    if np.any(probs < -1e-6) or np.any(probs > 1.0 + 1e-6):
        return None
    if abs(float(np.sum(probs)) - 1.0) > 1e-3:
        return None
    return np.clip(probs, 0.0, 1.0)


def _normalized_entropy(probs: np.ndarray) -> float:
    k = len(probs)
    if k <= 1:
        return 0.0
    p = probs[probs > 1e-12]
    if p.size == 0:
        return 0.0
    h = -float(np.sum(p * np.log(p)))
    max_h = math.log(k)
    return float(np.clip(h / max_h, 0.0, 1.0))


def _map_binary_probabilities(
    class_probs: Dict[str, float],
    positive_mapping: str,
) -> Optional[Tuple[float, float]]:
    if positive_mapping == "class_pneumonia":
        if "PNEUMONIA" not in class_probs or "NORMAL" not in class_probs:
            return None
        p_pos = float(class_probs["PNEUMONIA"])
        p_neg = float(class_probs["NORMAL"])
    elif positive_mapping == "class_cancer":
        if "Cancer" not in class_probs or "Normal" not in class_probs:
            return None
        p_pos = float(class_probs["Cancer"])
        p_neg = float(class_probs["Normal"])
    elif positive_mapping == "complement_notumor":
        if "notumor" not in class_probs:
            return None
        p_neg = float(class_probs["notumor"])
        p_pos = max(0.0, min(1.0, 1.0 - p_neg))
    else:
        return None

    if not (math.isfinite(p_pos) and math.isfinite(p_neg)):
        return None
    if not (0.0 <= p_pos <= 1.0 and 0.0 <= p_neg <= 1.0):
        return None
    if abs((p_pos + p_neg) - 1.0) > 1e-2:
        return None
    return p_pos, p_neg


def assess_uncertainty(
    raw_output: RawInferenceOutput,
    config_override: Optional[SelectivePredictionConfig] = None,
) -> UncertaintyAssessment:
    """
    Validate model output and assess confidence, predictive entropy, and TTA consistency.
    """
    cfg = config_override or get_selective_prediction_config(raw_output.disease_type)
    checks: Dict[str, Any] = {}

    # 1. Output structure & finiteness validity check
    if len(raw_output.logits) != len(raw_output.classes):
        checks["output_validity"] = {
            "status": "FAIL",
            "reason": (
                f"Jumlah logit ({len(raw_output.logits)}) tidak cocok dengan "
                f"jumlah kelas ({len(raw_output.classes)})."
            ),
        }
        return UncertaintyAssessment(
            output_valid=False,
            is_reliable=False,
            predicted_result=None,
            confidence_score=None,
            p_positive=None,
            p_negative=None,
            decision_margin=None,
            binary_entropy=None,
            multiclass_entropy=None,
            uncertainty_score=None,
            abstain_reason=AbstainReason.INVALID_MODEL_OUTPUT,
            checks=checks,
            limitations_note=cfg.uncertainty_limitations,
        )

    probs = _safe_softmax(raw_output.logits)
    if probs is None:
        checks["output_validity"] = {
            "status": "FAIL",
            "reason": "Logit model mengandung NaN/Inf atau distribusi probabilitas tidak valid.",
        }
        return UncertaintyAssessment(
            output_valid=False,
            is_reliable=False,
            predicted_result=None,
            confidence_score=None,
            p_positive=None,
            p_negative=None,
            decision_margin=None,
            binary_entropy=None,
            multiclass_entropy=None,
            uncertainty_score=None,
            abstain_reason=AbstainReason.INVALID_MODEL_OUTPUT,
            checks=checks,
            limitations_note=cfg.uncertainty_limitations,
        )

    class_probs = {cls_name: float(probs[i]) for i, cls_name in enumerate(raw_output.classes)}
    mapped = _map_binary_probabilities(class_probs, raw_output.positive_mapping)
    if mapped is None:
        checks["output_validity"] = {
            "status": "FAIL",
            "reason": "Pemetaan kelas probabilitas biner tidak sesuai spesifikasi model.",
        }
        return UncertaintyAssessment(
            output_valid=False,
            is_reliable=False,
            predicted_result=None,
            confidence_score=None,
            p_positive=None,
            p_negative=None,
            decision_margin=None,
            binary_entropy=None,
            multiclass_entropy=None,
            uncertainty_score=None,
            class_probabilities=class_probs,
            abstain_reason=AbstainReason.INVALID_MODEL_OUTPUT,
            checks=checks,
            limitations_note=cfg.uncertainty_limitations,
        )

    p_pos, p_neg = mapped
    checks["output_validity"] = {"status": "PASS", "num_classes": len(raw_output.classes)}

    # 2. Screening confidence & decision margin
    threshold = float(raw_output.screening_threshold)
    is_positive = p_pos >= threshold
    predicted_result = PredictionResult.positive if is_positive else PredictionResult.negative
    confidence = p_pos if is_positive else p_neg
    margin = abs(p_pos - threshold)

    conf_passed = confidence >= cfg.min_confidence_threshold
    checks["confidence"] = {
        "status": "PASS" if conf_passed else "FAIL",
        "value": round(confidence, 4),
        "threshold": cfg.min_confidence_threshold,
        "decision_margin": round(margin, 4),
        "note": "Uncalibrated softmax score; not equivalent to clinical confidence.",
    }

    # 3. Normalized Shannon predictive entropy
    bin_entropy = _normalized_entropy(np.array([p_pos, p_neg], dtype=np.float64))
    multi_entropy = _normalized_entropy(probs)
    uncertainty_score = max(bin_entropy, multi_entropy) if len(probs) > 2 else bin_entropy

    bin_ent_ok = bin_entropy <= cfg.max_binary_entropy
    multi_ent_ok = True if len(probs) <= 2 else (multi_entropy <= cfg.max_multiclass_entropy)
    entropy_passed = bin_ent_ok and multi_ent_ok
    checks["entropy"] = {
        "status": "PASS" if entropy_passed else "FAIL",
        "binary_entropy": round(bin_entropy, 4),
        "max_binary_entropy": cfg.max_binary_entropy,
        "multiclass_entropy": round(multi_entropy, 4),
        "max_multiclass_entropy": cfg.max_multiclass_entropy,
        "uncertainty_score": round(uncertainty_score, 4),
    }

    # 4. Horizontal-flip TTA consistency check (if supplied)
    tta_checked = False
    tta_consistent: Optional[bool] = None
    tta_prob_delta: Optional[float] = None
    tta_label_agreement: Optional[bool] = None

    if raw_output.tta_flip_logits is not None:
        tta_checked = True
        flip_probs = (
            _safe_softmax(raw_output.tta_flip_logits)
            if len(raw_output.tta_flip_logits) == len(raw_output.classes)
            else None
        )
        if flip_probs is None:
            tta_consistent = False
            checks["tta_consistency"] = {
                "status": "FAIL",
                "reason": "Output TTA horizontal-flip tidak valid.",
            }
        else:
            flip_class_probs = {
                cls_name: float(flip_probs[i]) for i, cls_name in enumerate(raw_output.classes)
            }
            flip_mapped = _map_binary_probabilities(flip_class_probs, raw_output.positive_mapping)
            if flip_mapped is None:
                tta_consistent = False
                checks["tta_consistency"] = {
                    "status": "FAIL",
                    "reason": "Pemetaan kelas TTA horizontal-flip tidak valid.",
                }
            else:
                flip_p_pos, _ = flip_mapped
                flip_is_pos = flip_p_pos >= threshold
                tta_prob_delta = abs(p_pos - flip_p_pos)
                tta_label_agreement = (flip_is_pos == is_positive)
                tta_consistent = (
                    (not cfg.require_tta_label_agreement or tta_label_agreement)
                    and (tta_prob_delta <= cfg.max_tta_probability_delta)
                )
                checks["tta_consistency"] = {
                    "status": "PASS" if tta_consistent else "FAIL",
                    "probability_delta": round(tta_prob_delta, 4),
                    "max_probability_delta": cfg.max_tta_probability_delta,
                    "label_agreement": tta_label_agreement,
                }
    else:
        checks["tta_consistency"] = {
            "status": "SKIPPED",
            "reason": "TTA horizontal-flip consistency tidak diaktifkan pada eksekusi ini.",
        }

    # 5. Aggregate reliability decision
    abstain_reason: Optional[AbstainReason] = None
    if not conf_passed:
        abstain_reason = AbstainReason.LOW_CONFIDENCE
    elif not entropy_passed or (tta_checked and tta_consistent is False):
        abstain_reason = AbstainReason.HIGH_UNCERTAINTY

    is_reliable = abstain_reason is None

    return UncertaintyAssessment(
        output_valid=True,
        is_reliable=is_reliable,
        predicted_result=predicted_result,
        confidence_score=round(confidence, 4),
        p_positive=round(p_pos, 4),
        p_negative=round(p_neg, 4),
        decision_margin=round(margin, 4),
        binary_entropy=round(bin_entropy, 4),
        multiclass_entropy=round(multi_entropy, 4),
        uncertainty_score=round(uncertainty_score, 4),
        class_probabilities=class_probs,
        tta_checked=tta_checked,
        tta_consistent=tta_consistent,
        tta_probability_delta=round(tta_prob_delta, 4) if tta_prob_delta is not None else None,
        tta_label_agreement=tta_label_agreement,
        abstain_reason=abstain_reason,
        checks=checks,
        limitations_note=cfg.uncertainty_limitations,
    )
