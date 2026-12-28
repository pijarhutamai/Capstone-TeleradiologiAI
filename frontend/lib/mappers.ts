import { examTypes, type Exam } from "@/data/mock";

export type RadiologistOption = {
  id: number;
  name: string;
  email: string;
  experience: number;
  pending: number;
};

export type BackendDraftFile = {
  name: string;
  size: number;
  path: string;
  url?: string | null;
};

export type BackendDraft = {
  id: number;
  created_by: number;
  disease_type: string;
  medical_record_no: string;
  patient_name: string;
  birth_day: string;
  birth_month: string;
  birth_year: string;
  gender: string | null;
  symptoms: string;
  files: BackendDraftFile[];
  saved_at: string;
};

export type PredictionStatusType = "PENDING" | "PREDICT" | "RETAKE_REQUIRED" | "ABSTAIN" | "AI_FAILED";
export type ImageQualityStatusType = "PENDING" | "PASS" | "FAIL";

export type BackendExam = {
  id: number;
  disease_type: "pneumonia" | "bone_cancer" | "brain_tumor";
  medical_record_no?: string;
  patient_name?: string;
  birth_date?: string;
  gender?: string;
  symptoms?: string;
  assignment_mode?: string | null;
  image_path: string;
  images?: string[];
  status:
    | "uploaded"
    | "processing"
    | "retake_required"
    | "ai_failed"
    | "analyzed"
    | "assignment_pending"
    | "verified"
    | "finalized";
  image_quality_status?: ImageQualityStatusType;
  prediction_status?: PredictionStatusType;
  failure_reason?: string | null;
  abstain_reason?: string | null;
  retake_allowed?: boolean;
  uploaded_by: number;
  uploader_name?: string | null;
  assigned_radiologist_id?: number | null;
  assigned_radiologist_name?: string | null;
  created_at: string;
  assigned_at?: string | null;
  // Field rata pada ExaminationListItem
  predicted_result?: "positive" | "negative" | null;
  ai_probability?: number | null;
  ai_inference_ms?: number | null;
  final_result?: "positive" | "negative" | null;
  decision?: "accept" | "reject" | "modify" | null;
  notes?: string | null;
  verified_at?: string | null;
  // Field Safety-by-Design pada ExaminationDetailOut
  image_quality?: {
    status?: ImageQualityStatusType;
    quality_status?: ImageQualityStatusType;
    quality_score?: number | null;
    failure_reason?: string | null;
    recommended_action?: string | null;
    retake_instruction?: string | null;
    allow_inference?: boolean;
    issues?: { code?: string; message?: string; severity?: string }[];
  } | null;
  ai_result?: {
    prediction_status: PredictionStatusType;
    predicted_result?: "positive" | "negative" | null;
    probability?: number | null;
    abstain_reason?: string | null;
    failure_reason?: string | null;
    recommended_action?: string | null;
    requires_radiologist_review?: boolean;
    decision_notice?: string | null;
  } | null;
  // Field bersarang pada ExaminationDetailOut
  ai_prediction?: {
    prediction_status?: PredictionStatusType;
    predicted_result: "positive" | "negative" | null;
    probability: number | null;
    abstain_reason?: string | null;
    inference_ms: number;
    model_version: string;
  } | null;
  verification?: {
    decision: "accept" | "reject" | "modify";
    final_result: "positive" | "negative";
    notes: string;
    verified_at: string;
    radiologist_name?: string | null;
  } | null;
};

const SLUG_TO_BACKEND: Record<string, BackendExam["disease_type"]> = {
  pneumonia: "pneumonia",
  "kanker-tulang": "bone_cancer",
  "tumor-otak": "brain_tumor",
};

const BACKEND_TO_SLUG: Record<string, string> = {
  pneumonia: "pneumonia",
  bone_cancer: "kanker-tulang",
  brain_tumor: "tumor-otak",
};

const FAILURE_REASON_LABELS: Record<string, string> = {
  IMAGE_TOO_BLURRY: "Citra terlalu buram / kurang tajam",
  IMAGE_TOO_DARK: "Citra terlalu gelap (underexposed)",
  IMAGE_OVEREXPOSED: "Citra terlalu terang / silau (overexposed)",
  INSUFFICIENT_RESOLUTION: "Resolusi citra terlalu rendah",
  CORRUPTED_IMAGE: "Berkas citra rusak atau tidak dapat dibaca",
  UNSUPPORTED_FORMAT: "Format berkas tidak didukung (gunakan JPG, JPEG, PNG, atau BMP)",
  INVALID_IMAGE_DIMENSIONS: "Dimensi atau rasio aspek citra tidak valid",
  MODALITY_MISMATCH: "Modalitas citra tidak sesuai dengan jenis pemeriksaan",
  LOW_CONTRAST: "Kontras citra terlalu rendah",
  SEVERE_ARTIFACTS: "Terdeteksi artefak atau degradasi visual berat",
};

const ABSTAIN_REASON_LABELS: Record<string, string> = {
  LOW_CONFIDENCE: "Tingkat keyakinan model berada di bawah ambang aman",
  HIGH_UNCERTAINTY: "Ketidakpastian atau inkonsistensi prediksi model terlalu tinggi",
  INVALID_MODEL_OUTPUT: "Output model tidak valid untuk ditampilkan",
};

export function formatFailureReason(code?: string | null): string {
  if (!code) return "Kualitas citra tidak memenuhi standar teknis";
  return FAILURE_REASON_LABELS[code] ?? code.replaceAll("_", " ");
}

export function formatAbstainReason(code?: string | null): string {
  if (!code) return "Model AI tidak cukup yakin untuk memberikan prediksi";
  return ABSTAIN_REASON_LABELS[code] ?? code.replaceAll("_", " ");
}

export function extractApiErrorMessage(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail.trim()) return detail;
  if (detail && typeof detail === "object") {
    const obj = detail as { message?: unknown; failure_reason?: unknown };
    if (typeof obj.message === "string" && obj.message.trim()) return obj.message;
    if (typeof obj.failure_reason === "string") return formatFailureReason(obj.failure_reason);
  }
  return fallback;
}

export function formatAiSummary(exam: Exam, examLabel: string): string {
  if (exam.predictionStatus === "RETAKE_REQUIRED" || exam.examStatus === "retake_required") {
    return "Perlu Retake Citra";
  }
  if (exam.predictionStatus === "ABSTAIN") {
    return "Belum Konklusif (ABSTAIN)";
  }
  if (exam.predictionStatus === "AI_FAILED" || exam.examStatus === "ai_failed") {
    return "Analisis AI Gagal";
  }
  if (exam.predictionStatus === "PENDING" && exam.examStatus === "uploaded") {
    return "Menunggu Analisis AI";
  }
  const label = exam.aiPositive ? examLabel : `Bukan ${examLabel}`;
  return `${label} | ${exam.aiScore}%`;
}

export function slugToBackendDisease(slug: string): BackendExam["disease_type"] {
  return SLUG_TO_BACKEND[slug] ?? "pneumonia";
}

export function backendDiseaseToSlug(disease: string): string {
  return BACKEND_TO_SLUG[disease] ?? disease;
}

export function formatExamId(numericId: number, diseaseOrSlug: string): string {
  const slug = backendDiseaseToSlug(diseaseOrSlug);
  const prefix = examTypes.find((t) => t.slug === slug)?.prefix ?? "EX";
  return `${prefix}-${String(numericId).padStart(4, "0")}`;
}

export function parseExamId(idOrCode: string): number {
  const cleaned = decodeURIComponent(idOrCode).trim();
  const match = cleaned.match(/(\d+)$/);
  return match ? Number.parseInt(match[1], 10) : Number.NaN;
}

export function toProxiedApiUrl(url: string): string {
  if (url.startsWith("/api/v1/")) {
    return `/api/backend/${url.slice("/api/v1/".length)}`;
  }
  return url;
}

function toProxiedImageUrl(url: string): string {
  return toProxiedApiUrl(url);
}

export function mapBackendExamToUi(raw: BackendExam): Exam {
  const slug = backendDiseaseToSlug(raw.disease_type);
  const predictionStatus: PredictionStatusType =
    raw.ai_result?.prediction_status ??
    raw.ai_prediction?.prediction_status ??
    raw.prediction_status ??
    (raw.status === "retake_required"
      ? "RETAKE_REQUIRED"
      : raw.status === "ai_failed"
        ? "AI_FAILED"
        : raw.ai_prediction || raw.predicted_result
          ? "PREDICT"
          : "PENDING");

  const imageQualityStatus: ImageQualityStatusType =
    raw.image_quality?.quality_status ??
    raw.image_quality?.status ??
    raw.image_quality_status ??
    (predictionStatus === "RETAKE_REQUIRED" ? "FAIL" : "PASS");

  const predictedRaw = raw.ai_result?.predicted_result ?? raw.ai_prediction?.predicted_result ?? raw.predicted_result ?? null;
  const probRaw = raw.ai_result?.probability ?? raw.ai_prediction?.probability ?? raw.ai_probability ?? null;
  const verifResult = raw.verification?.final_result ?? raw.final_result ?? null;
  const verifAt = raw.verification?.verified_at ?? raw.verified_at ?? null;
  const verifNote = raw.verification?.notes ?? raw.notes ?? null;
  const radiologistName = raw.verification?.radiologist_name ?? raw.assigned_radiologist_name ?? null;
  const isVerified = verifAt !== null || raw.status === "verified" || raw.status === "finalized";
  const autoAssigned = raw.assignment_mode === "automatic";

  const rawImages =
    raw.images && raw.images.length > 0
      ? raw.images
      : raw.image_path
        ? [raw.image_path]
        : ["/sample/xray.jpg"];

  const qualityIssues = (raw.image_quality?.issues ?? [])
    .filter((item) => item && item.severity !== "WARNING" && item.message)
    .map((item) => item.message as string);

  return {
    id: formatExamId(raw.id, slug),
    medicalRecordNo: raw.medical_record_no || "-",
    patientName: raw.patient_name || "-",
    faskes: raw.uploader_name || "Faskes 3T",
    type: slug,
    aiPositive: predictedRaw === "positive",
    aiScore: probRaw !== null ? Math.round(probRaw * 100) : 0,
    // Aturan Figma Desktop-6: jika auto-assigned dan belum diverifikasi, faskes tidak melihat nama dokter
    radiologist: autoAssigned && !isVerified ? null : radiologistName,
    autoAssigned,
    submittedAt: raw.created_at.slice(0, 10),
    verifiedAt: verifAt ? verifAt.slice(0, 10) : null,
    verdictPositive: verifResult ? verifResult === "positive" : null,
    note: verifNote,
    birthDate: raw.birth_date || "2000-01-01",
    gender: raw.gender === "Perempuan" ? "Perempuan" : "Laki-Laki",
    symptoms: raw.symptoms || "-",
    images: rawImages.map(toProxiedImageUrl),
    examStatus: raw.status,
    imageQualityStatus,
    predictionStatus,
    failureReason: raw.image_quality?.failure_reason ?? raw.ai_result?.failure_reason ?? raw.failure_reason ?? null,
    abstainReason: raw.ai_result?.abstain_reason ?? raw.ai_prediction?.abstain_reason ?? raw.abstain_reason ?? null,
    recommendedAction: raw.ai_result?.recommended_action ?? raw.image_quality?.retake_instruction ?? null,
    qualityScore: raw.image_quality?.quality_score ?? null,
    qualityIssues,
    retakeAllowed: raw.retake_allowed ?? (raw.status === "retake_required" || raw.status === "uploaded" || raw.status === "ai_failed"),
  };
}
