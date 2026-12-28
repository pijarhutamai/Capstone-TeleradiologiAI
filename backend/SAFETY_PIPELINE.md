# Safety-by-Design AI Pipeline — Backend Documentation

This document describes the multi-stage Safety-by-Design backend architecture implemented for the Teleradiologi AI platform across all three supported modalities:

| Disease Type | Expected Modality | ONNX Model | Input Tensor |
|---|---|---|---|
| `pneumonia` | `chest_xray` (Chest X-Ray) | `resnet50` (`Model/lungpneumonia/pneumonia_model.onnx`) | `(1, 3, 224, 224)` float32 NCHW |
| `bone_cancer` | `bone_xray` (Bone X-Ray) | `efficientnet_b0` (`Model/bonecancer/bone_cancer_model.onnx`) | `(1, 3, 224, 224)` float32 NCHW |
| `brain_tumor` | `brain_mri` (Brain MRI) | `resnet18` (`Model/braintumor/brain_tumor_model.onnx`) | `(1, 3, 224, 224)` float32 NCHW |

---

## 1. Pipeline Overview

```text
Faskes Upload / Retake
  │
  ▼
Stage 1: Input Validation & Image Acquisition (image_validation_service.py)
  ├─ FAIL (empty, corrupted, unsupported/DICOM, bad dimensions, explicit modality mismatch) -> HTTP 400
  ▼
Stage 2 (Gate 1): Deterministic Image Quality Assessment (image_quality_service.py)
  ├─ FAIL (blur, dark, overexposed, low-res, chromaticity mismatch, low contrast, severe artifacts)
  │    └─> Examination status = retake_required | prediction_status = RETAKE_REQUIRED
  │        (AI inference NEVER executed; Faskes uploads replacement via POST /retake)
  ▼ PASS
Stage 3 (Gate 2): Model-Specific Preprocessing & Tensor Validation (preprocessing_service.py)
  ├─ FAIL -> Examination status = ai_failed | prediction_status = AI_FAILED
  ▼ PASS
Stage 4 (Gate 3): AI Model Inference & Uncertainty Assessment
  (ai_inference_service.py + uncertainty_service.py)
  ├─ Runtime failure -> Examination status = ai_failed | prediction_status = AI_FAILED
  ▼
Stage 5 (Gate 4): Tri-State Selective Prediction (selective_prediction_service.py)
  ├─ PREDICT  -> status = analyzed | prediction_status = PREDICT  | requires_radiologist_review = true
  ├─ ABSTAIN  -> status = analyzed | prediction_status = ABSTAIN  | predicted_result = null | requires_radiologist_review = true
  ▼
Radiologist Assignment (Manual or Automatic Least Queue)
  ▼
Radiologist Verification (ACCEPT / MODIFY / REJECT — AI prediction preserved separately)
  ▼
Faskes Finalization (status = finalized)
```

---

## 2. Tri-State Outcomes

- **`PREDICT`**: Image passed Gate 1 IQA, Gate 2 preprocessing, and Gate 3 reliability criteria (output validity, confidence threshold, normalized Shannon entropy, horizontal-flip TTA consistency). Result is adjunctive decision support only and **still requires radiologist verification**.
- **`RETAKE_REQUIRED`**: Image failed technical quality checks. AI diagnostic inference is blocked, no `ai_predictions` record is created, and radiologist assignment is blocked. Faskes replaces the image on the **same examination** via `POST /api/v1/examinations/{id}/retake`; prior images are preserved (`is_active=false`) for audit.
- **`ABSTAIN`**: Image passed technical quality checks and inference ran, but the output was invalid (`INVALID_MODEL_OUTPUT`), low-confidence (`LOW_CONFIDENCE`), or high-uncertainty / flip-inconsistent (`HIGH_UNCERTAINTY`). `predicted_result` and `probability` are `null`. **`ABSTAIN` must never be interpreted as `NEGATIVE`**. Case remains eligible for Manual/Automatic radiologist assignment and independent clinical verification.

---

## 3. Permitted State Transitions (`state_machine.py`)

| From | Permitted Targets |
|---|---|
| `uploaded` | `uploaded`, `processing`, `retake_required` |
| `retake_required` | `uploaded`, `retake_required` |
| `processing` | `analyzed`, `retake_required`, `ai_failed` |
| `ai_failed` | `processing`, `uploaded`, `retake_required` |
| `analyzed` | `assignment_pending`, `verified` |
| `assignment_pending` | `analyzed` |
| `verified` | `verified`, `finalized` |
| `finalized` | *(none — terminal)* |

---

## 4. Known Limitations & Clinical Validation Requirements

1. **Non-clinically validated thresholds**: All IQA and selective-prediction thresholds in `app/core/safety_config.py` are configurable engineering safeguards, **not** clinically validated diagnostic thresholds.
2. **Uncalibrated softmax scores**: Softmax outputs from the current ONNX models are not calibrated probabilities (no temperature-scaling / ECE calibration dataset is present) and are not equivalent to clinical confidence.
3. **Single-model inference**: Ensemble disagreement and MC-Dropout uncertainty are not supported by the single exported ONNX checkpoints; uncertainty assessment currently relies on output validity, normalized Shannon entropy (binary + 4-class for Brain MRI), and horizontal-flip TTA consistency.
4. **No DICOM support**: DICOM (`.dcm` / `.dicom`) parsing and metadata validation are not implemented and are explicitly rejected with `UNSUPPORTED_FORMAT`.
5. **Anatomical modality verification**: Without DICOM headers or a dedicated clinically validated modality classifier, pixel-level screening only detects non-radiological colorful images and explicit metadata mismatches—it cannot distinguish a grayscale Chest X-Ray from a grayscale Bone X-Ray automatically.
