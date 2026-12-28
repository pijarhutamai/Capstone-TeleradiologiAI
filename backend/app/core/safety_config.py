"""
Safety-by-Design configuration for the Teleradiology AI backend.

IMPORTANT LIMITATION NOTICE:
- All Image Quality Assessment (IQA) thresholds and Selective Prediction thresholds
  in this module are configurable engineering defaults designed to prevent clearly
  unsuitable inputs and low-confidence / unstable predictions from reaching users.
- They are NOT clinically validated diagnostic thresholds.
- Softmax probabilities produced by the current single ONNX models are uncalibrated
  model scores and must NEVER be interpreted as calibrated clinical confidence.
- Clinical threshold calibration requires prospectively collected, radiologist-annotated
  validation datasets specific to each Faskes 3T imaging device and modality.
"""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Optional, Tuple

from app.models.enums import DiseaseType, ModalityType

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


@dataclass(frozen=True)
class ModalityIQAConfig:
    """
    Per-modality deterministic Image Quality Assessment (IQA) thresholds.

    Separate profiles are maintained for Chest X-Ray, Bone X-Ray, and Brain MRI
    because each modality exhibits distinct intensity distributions, background
    proportions, and edge/texture characteristics.
    """

    modality: ModalityType
    display_name: str
    # Resolution & geometry
    min_width: int
    min_height: int
    recommended_min_dimension: int
    max_aspect_ratio: float
    # Blur / sharpness (4-neighbor Laplacian variance on luminance [0..255])
    min_laplacian_variance: float
    target_laplacian_variance: float
    # Brightness & exposure (luminance [0..255])
    min_mean_brightness: float
    max_mean_brightness: float
    ideal_brightness_range: Tuple[float, float]
    max_underexposed_ratio: float  # fraction of pixels <= 5
    max_overexposed_ratio: float   # fraction of pixels >= 250 (glare / saturation)
    # Contrast
    min_contrast_std: float
    min_dynamic_range_p95_p05: float
    # Artifact / degradation guards (conservative to avoid rejecting legitimate rural scans)
    max_blockiness_ratio: float
    max_impulse_noise_ratio: float
    min_unique_intensity_levels: int
    # Chromaticity / grayscale screening heuristic (detects non-radiological color photos)
    max_mean_hsv_saturation: float
    max_colored_pixel_ratio: float
    # Documentation
    rationale: str
    limitations: str


@dataclass(frozen=True)
class ModelPreprocessingProfile:
    """Model-specific preprocessing specification aligned with model metadata."""

    disease_type: DiseaseType
    expected_modality: ModalityType
    model_dir: Path
    model_filename: str
    metadata_filename: str
    predictor_class_name: str
    default_model_name: str
    default_version: str
    default_input_size: Tuple[int, int]  # (height, width)
    default_channels: int
    color_mode: str  # "RGB"
    resampling: str  # "BILINEAR"
    default_mean: Tuple[float, float, float]
    default_std: Tuple[float, float, float]
    default_classes: Tuple[str, ...]
    positive_mapping: str  # "class_pneumonia" | "class_cancer" | "complement_notumor"
    default_screening_threshold: float
    normalized_value_bounds: Tuple[float, float] = (-10.0, 10.0)


@dataclass(frozen=True)
class SelectivePredictionConfig:
    """
    Configurable selective prediction (PREDICT vs ABSTAIN) policy per disease.

    Note:
    - `min_confidence_threshold` applies to the uncalibrated softmax screening score.
    - `max_binary_entropy` applies to normalized binary Shannon entropy H(p_pos, p_neg)/ln(2) in [0, 1].
    - `max_multiclass_entropy` applies to normalized K-class Shannon entropy when K > 2 (Brain MRI).
    - `enable_tta_flip_consistency` runs a second deterministic inference pass on the
      horizontally flipped input tensor to detect orientation-fragile predictions.
    """

    disease_type: DiseaseType
    min_confidence_threshold: float
    max_binary_entropy: float
    max_multiclass_entropy: float
    enable_tta_flip_consistency: bool = True
    max_tta_probability_delta: float = 0.25
    require_tta_label_agreement: bool = True
    max_inference_retries: int = 3
    uncertainty_limitations: str = (
        "Uncertainty estimates rely on normalized softmax entropy and horizontal-flip "
        "consistency from a single ONNX model. Softmax probabilities are NOT clinically "
        "calibrated probabilities, and no ensemble or MC-Dropout model is currently deployed."
    )


DISEASE_TO_MODALITY: Dict[DiseaseType, ModalityType] = {
    DiseaseType.pneumonia: ModalityType.chest_xray,
    DiseaseType.bone_cancer: ModalityType.bone_xray,
    DiseaseType.brain_tumor: ModalityType.brain_mri,
}

MODALITY_ALIASES: Dict[str, ModalityType] = {
    "chestxray": ModalityType.chest_xray,
    "thorax": ModalityType.chest_xray,
    "cxr": ModalityType.chest_xray,
    "bonexray": ModalityType.bone_xray,
    "extremityxray": ModalityType.bone_xray,
    "brainmri": ModalityType.brain_mri,
    "mri": ModalityType.brain_mri,
    "mribrain": ModalityType.brain_mri,
}

MODALITY_IQA_CONFIGS: Dict[ModalityType, ModalityIQAConfig] = {
    ModalityType.chest_xray: ModalityIQAConfig(
        modality=ModalityType.chest_xray,
        display_name="Chest X-Ray",
        min_width=224,
        min_height=224,
        recommended_min_dimension=512,
        max_aspect_ratio=3.0,
        min_laplacian_variance=25.0,
        target_laplacian_variance=120.0,
        min_mean_brightness=35.0,
        max_mean_brightness=220.0,
        ideal_brightness_range=(70.0, 175.0),
        max_underexposed_ratio=0.80,
        max_overexposed_ratio=0.30,
        min_contrast_std=18.0,
        min_dynamic_range_p95_p05=50.0,
        max_blockiness_ratio=3.5,
        max_impulse_noise_ratio=0.15,
        min_unique_intensity_levels=16,
        max_mean_hsv_saturation=0.25,
        max_colored_pixel_ratio=0.20,
        rationale=(
            "Chest X-Rays span most of the image frame with rib cages, lung parenchyma, "
            "and mediastinal borders providing moderate-to-high spatial gradients and broad "
            "tonal contrast. Minimum 224x224 prevents upscaling distortion for ResNet50."
        ),
        limitations=(
            "Deterministic pixel statistics cannot verify clinical positioning (PA vs AP, "
            "inspiration depth, rotation, scapular overlap) or distinguish a grayscale "
            "chest X-ray from another grayscale radiograph without DICOM metadata."
        ),
    ),
    ModalityType.bone_xray: ModalityIQAConfig(
        modality=ModalityType.bone_xray,
        display_name="Bone X-Ray",
        min_width=224,
        min_height=224,
        recommended_min_dimension=512,
        max_aspect_ratio=3.5,
        min_laplacian_variance=30.0,
        target_laplacian_variance=140.0,
        min_mean_brightness=25.0,
        max_mean_brightness=220.0,
        ideal_brightness_range=(55.0, 170.0),
        max_underexposed_ratio=0.85,
        max_overexposed_ratio=0.30,
        min_contrast_std=16.0,
        min_dynamic_range_p95_p05=45.0,
        max_blockiness_ratio=3.5,
        max_impulse_noise_ratio=0.15,
        min_unique_intensity_levels=16,
        max_mean_hsv_saturation=0.25,
        max_colored_pixel_ratio=0.20,
        rationale=(
            "Bone X-Rays often include dark air margins around extremities (lower mean "
            "brightness tolerance than chest X-Ray) and elongated aspect ratios, while "
            "requiring crisp cortical margins for lytic/blastic lesion visibility."
        ),
        limitations=(
            "Does not evaluate orthopedic projection adequacy, joint inclusion, or cast "
            "artifact interference, and cannot verify anatomical site from raw JPEG/PNG pixels."
        ),
    ),
    ModalityType.brain_mri: ModalityIQAConfig(
        modality=ModalityType.brain_mri,
        display_name="Brain MRI",
        min_width=192,
        min_height=192,
        recommended_min_dimension=256,
        max_aspect_ratio=2.5,
        min_laplacian_variance=18.0,
        target_laplacian_variance=100.0,
        min_mean_brightness=18.0,
        max_mean_brightness=210.0,
        ideal_brightness_range=(40.0, 155.0),
        max_underexposed_ratio=0.92,
        max_overexposed_ratio=0.25,
        min_contrast_std=15.0,
        min_dynamic_range_p95_p05=45.0,
        max_blockiness_ratio=3.5,
        max_impulse_noise_ratio=0.15,
        min_unique_intensity_levels=16,
        max_mean_hsv_saturation=0.25,
        max_colored_pixel_ratio=0.20,
        rationale=(
            "Brain MRI slices typically contain 30-55% dark air background surrounding "
            "the cranium and smoother soft-tissue intensity gradients, necessitating "
            "lower brightness and global Laplacian floors than projection X-Rays, and "
            "accepting native 192x192+ slices."
        ),
        limitations=(
            "Cannot identify MRI pulse sequence (T1, T1+C, T2, FLAIR), slice plane "
            "(axial/coronal/sagittal), motion ghosting, or magnetic susceptibility artifacts "
            "without DICOM headers and sequence-specific clinical validation."
        ),
    ),
}

MODEL_PREPROCESSING_PROFILES: Dict[DiseaseType, ModelPreprocessingProfile] = {
    DiseaseType.pneumonia: ModelPreprocessingProfile(
        disease_type=DiseaseType.pneumonia,
        expected_modality=ModalityType.chest_xray,
        model_dir=REPO_ROOT / "Model" / "lungpneumonia",
        model_filename="pneumonia_model.onnx",
        metadata_filename="pneumonia_model_metadata.json",
        predictor_class_name="PneumoniaPredictor",
        default_model_name="resnet50",
        default_version="1.0.0",
        default_input_size=(224, 224),
        default_channels=3,
        color_mode="RGB",
        resampling="BILINEAR",
        default_mean=(0.485, 0.456, 0.406),
        default_std=(0.229, 0.224, 0.225),
        default_classes=("NORMAL", "PNEUMONIA"),
        positive_mapping="class_pneumonia",
        default_screening_threshold=0.50,
    ),
    DiseaseType.bone_cancer: ModelPreprocessingProfile(
        disease_type=DiseaseType.bone_cancer,
        expected_modality=ModalityType.bone_xray,
        model_dir=REPO_ROOT / "Model" / "bonecancer",
        model_filename="bone_cancer_model.onnx",
        metadata_filename="bone_cancer_model_metadata.json",
        predictor_class_name="BoneCancerPredictor",
        default_model_name="efficientnet_b0",
        default_version="1.0.0",
        default_input_size=(224, 224),
        default_channels=3,
        color_mode="RGB",
        resampling="BILINEAR",
        default_mean=(0.485, 0.456, 0.406),
        default_std=(0.229, 0.224, 0.225),
        default_classes=("Cancer", "Normal"),
        positive_mapping="class_cancer",
        default_screening_threshold=0.50,
    ),
    DiseaseType.brain_tumor: ModelPreprocessingProfile(
        disease_type=DiseaseType.brain_tumor,
        expected_modality=ModalityType.brain_mri,
        model_dir=REPO_ROOT / "Model" / "braintumor",
        model_filename="brain_tumor_model.onnx",
        metadata_filename="brain_tumor_model_metadata.json",
        predictor_class_name="BrainTumorPredictor",
        default_model_name="resnet18",
        default_version="1.0.0",
        default_input_size=(224, 224),
        default_channels=3,
        color_mode="RGB",
        resampling="BILINEAR",
        default_mean=(0.485, 0.456, 0.406),
        default_std=(0.229, 0.224, 0.225),
        default_classes=("glioma", "meningioma", "notumor", "pituitary"),
        positive_mapping="complement_notumor",
        default_screening_threshold=0.50,
    ),
}

SELECTIVE_PREDICTION_CONFIGS: Dict[DiseaseType, SelectivePredictionConfig] = {
    DiseaseType.pneumonia: SelectivePredictionConfig(
        disease_type=DiseaseType.pneumonia,
        min_confidence_threshold=0.70,
        max_binary_entropy=0.89,  # H_bin(0.70) ~= 0.881
        max_multiclass_entropy=0.89,
        enable_tta_flip_consistency=True,
        max_tta_probability_delta=0.25,
        require_tta_label_agreement=True,
        max_inference_retries=3,
    ),
    DiseaseType.bone_cancer: SelectivePredictionConfig(
        disease_type=DiseaseType.bone_cancer,
        min_confidence_threshold=0.72,
        max_binary_entropy=0.86,  # H_bin(0.72) ~= 0.855
        max_multiclass_entropy=0.86,
        enable_tta_flip_consistency=True,
        max_tta_probability_delta=0.25,
        require_tta_label_agreement=True,
        max_inference_retries=3,
    ),
    DiseaseType.brain_tumor: SelectivePredictionConfig(
        disease_type=DiseaseType.brain_tumor,
        min_confidence_threshold=0.72,
        max_binary_entropy=0.86,
        max_multiclass_entropy=0.85,  # guards against diffuse 4-class subtype confusion
        enable_tta_flip_consistency=True,
        max_tta_probability_delta=0.25,
        require_tta_label_agreement=True,
        max_inference_retries=3,
    ),
}


def get_expected_modality(disease_type: DiseaseType) -> ModalityType:
    return DISEASE_TO_MODALITY[disease_type]


def parse_modality_alias(raw_modality: str) -> Optional[ModalityType]:
    normalized = re.sub(r"[^a-z0-9]+", "", raw_modality.strip().lower())
    return MODALITY_ALIASES.get(normalized)


def get_iqa_config(disease_type: DiseaseType) -> ModalityIQAConfig:
    return MODALITY_IQA_CONFIGS[DISEASE_TO_MODALITY[disease_type]]


def get_preprocessing_profile(disease_type: DiseaseType) -> ModelPreprocessingProfile:
    return MODEL_PREPROCESSING_PROFILES[disease_type]


def get_selective_prediction_config(disease_type: DiseaseType) -> SelectivePredictionConfig:
    return SELECTIVE_PREDICTION_CONFIGS[disease_type]
