"use client";

import { useRouter } from "next/navigation";
import { useRef, useState } from "react";
import { AlertCircle, AlertTriangle, RefreshCw, UploadCloud } from "react-feather";
import { useAssignments } from "@/components/AssignmentProvider";
import BackButton from "@/components/BackButton";
import Button from "@/components/Button";
import ImageViewer from "@/components/ImageViewer";
import { InfoBox, InfoRow } from "@/components/InfoBox";
import type { Exam } from "@/data/mock";
import {
  extractApiErrorMessage,
  formatAbstainReason,
  formatAiSummary,
  formatFailureReason,
  parseExamId,
} from "@/lib/mappers";

const filled = "rounded-md border border-primary-300 bg-primary-100 p-[7px]";
const label = "text-b4 font-bold";
const panel = "rounded-lg border border-neutral-300 p-3";

export default function DetailView({ exam, examLabel, href }: { exam: Exam; examLabel: string; href: string }) {
  const router = useRouter();
  const { assignments, assign } = useAssignments();
  const retakeInputRef = useRef<HTMLInputElement>(null);
  const [assigning, setAssigning] = useState(false);
  const [retaking, setRetaking] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const assigned = assignments[exam.id];
  const radiologist = assigned ? assigned.radiologist : exam.radiologist;
  const autoAssigned = assigned ? assigned.radiologist === null : exam.autoAssigned;

  const isRetake = exam.predictionStatus === "RETAKE_REQUIRED" || exam.examStatus === "retake_required";
  const isAbstain = exam.predictionStatus === "ABSTAIN";
  const isAiFailed = exam.predictionStatus === "AI_FAILED" || exam.examStatus === "ai_failed";

  const state = exam.verifiedAt
    ? "verified"
    : isRetake
      ? "retake"
      : isAiFailed
        ? "ai_failed"
        : radiologist
          ? "assigned"
          : autoAssigned
            ? "auto"
            : "ai";

  const result = (positive: boolean) => (positive ? examLabel : `Bukan ${examLabel}`);
  const ai = formatAiSummary(exam, examLabel);
  const [year, month, day] = exam.birthDate.split("-");

  const handleAutoAssign = async () => {
    setActionError(null);
    setAssigning(true);
    try {
      const numericId = parseExamId(exam.id);
      const res = await fetch(`/api/backend/examinations/${numericId}/assign`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "automatic" }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(extractApiErrorMessage(body.detail, "Gagal melakukan Automatic Assignment"));
      }
      assign(exam.id, null);
      router.refresh();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : "Gagal melakukan penugasan otomatis");
    } finally {
      setAssigning(false);
    }
  };

  const handleRetakeFile = async (file: File | null) => {
    if (!file) return;
    setActionError(null);
    setRetaking(true);
    try {
      const numericId = parseExamId(exam.id);
      const fd = new FormData();
      fd.append("image", file);
      fd.append("auto_analyze", "true");
      const res = await fetch(`/api/backend/examinations/${numericId}/retake`, {
        method: "POST",
        body: fd,
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(extractApiErrorMessage(body.detail, "Gagal mengunggah citra pengganti"));
      }
      router.refresh();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : "Gagal mengunggah citra pengganti");
    } finally {
      setRetaking(false);
    }
  };

  const handleRetryAnalyze = async () => {
    setActionError(null);
    setRetrying(true);
    try {
      const numericId = parseExamId(exam.id);
      const res = await fetch(`/api/backend/examinations/${numericId}/analyze`, { method: "POST" });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(extractApiErrorMessage(body.detail, "Gagal menjalankan ulang analisis AI"));
      }
      router.refresh();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : "Gagal menjalankan ulang analisis AI");
    } finally {
      setRetrying(false);
    }
  };

  return (
    <div className="flex min-h-[calc(100vh-104px)] flex-col">
      <BackButton />

      <input
        ref={retakeInputRef}
        type="file"
        accept=".jpeg,.jpg,.png,.bmp"
        hidden
        onChange={(e) => {
          const picked = e.target.files?.[0] ?? null;
          e.target.value = "";
          void handleRetakeFile(picked);
        }}
      />

      <div className={`${panel} mt-5 grid grid-cols-1 gap-4.5 @2xl:grid-cols-2`}>
        <div className="flex flex-col gap-3">
          <section className="flex flex-col gap-1.5">
            <h2 className="font-bold">Data Pasien</h2>
            <div className={`${panel} flex flex-col gap-3`}>
              <div className="flex flex-col gap-1">
                <span className={label}>ID Rekam Medis</span>
                <span className={filled}>{exam.medicalRecordNo}</span>
              </div>
              <div className="flex flex-col gap-1">
                <span className={label}>Nama Pasien</span>
                <span className={filled}>{exam.patientName}</span>
              </div>
              <div className="flex flex-col gap-1">
                <span className={label}>Tanggal Lahir</span>
                <span className="flex items-center gap-1 text-center">
                  <span className={`${filled} w-[37px]`}>{day}</span>
                  <span className="w-[7px]">/</span>
                  <span className={`${filled} w-[37px]`}>{month}</span>
                  <span className="w-[7px]">/</span>
                  <span className={`${filled} w-[53px]`}>{year}</span>
                </span>
              </div>
              <div className="flex flex-col gap-1">
                <span className={label}>Jenis Kelamin</span>
                <span className="flex gap-2">
                  {["Laki-Laki", "Perempuan"].map((option) => (
                    <span
                      key={option}
                      className={`rounded-md border p-[7px] ${option === exam.gender ? "border-neutral-800 bg-neutral-800 text-neutral-100" : "border-neutral-400"}`}
                    >
                      {option}
                    </span>
                  ))}
                </span>
              </div>
            </div>
          </section>
          <div className="flex flex-1 flex-col gap-1">
            <span className={label}>Gejala Klinis</span>
            <p className={`${filled} min-h-[140px] flex-1`}>{exam.symptoms}</p>
          </div>
        </div>

        <section className="flex flex-col gap-1.5">
          <h2 className="font-bold">{state === "verified" ? "Hasil Radiologi" : "Hasil"}</h2>
          <div className={`${panel} flex flex-col gap-3`}>
            {state === "retake" && (
              <div className="flex flex-col gap-1">
                <span className={label}>Safety Gate — Kualitas Citra</span>
                <div
                  role="alert"
                  className="flex flex-col gap-2 rounded-md border border-[#fecaca] bg-[#fef2f2] p-3 text-[#7f1d1d]"
                >
                  <div className="flex items-start gap-2">
                    <AlertCircle className="mt-0.5 size-4 shrink-0 text-[#b91c1c]" />
                    <div className="flex flex-col gap-0.5">
                      <span className="text-b3 font-bold">Perlu Pengambilan Ulang Citra (RETAKE REQUIRED)</span>
                      <span className="text-b4 font-medium">{formatFailureReason(exam.failureReason)}</span>
                    </div>
                  </div>
                  {exam.qualityIssues && exam.qualityIssues.length > 0 && (
                    <p className="text-b4 text-[#991b1b]">{exam.qualityIssues[0]}</p>
                  )}
                  <p className="text-b4 text-[#991b1b]">
                    Inferensi AI dihentikan agar tidak menampilkan prediksi yang tidak andal. Unggah citra pengganti yang lebih jelas.
                  </p>
                </div>
              </div>
            )}

            {state === "ai_failed" && (
              <div className="flex flex-col gap-1">
                <span className={label}>Safety Gate — Status Analisis</span>
                <div
                  role="alert"
                  className="flex flex-col gap-1.5 rounded-md border border-[#fecaca] bg-[#fef2f2] p-3 text-[#7f1d1d]"
                >
                  <div className="flex items-center gap-2">
                    <AlertCircle className="size-4 shrink-0 text-[#b91c1c]" />
                    <span className="text-b3 font-bold">Analisis AI Gagal Dijalankan</span>
                  </div>
                  <p className="text-b4 text-[#991b1b]">
                    Terjadi kendala teknis saat inferensi ({exam.failureReason ?? "AI_FAILED"}). Silakan coba ulang atau unggah citra pengganti.
                  </p>
                </div>
              </div>
            )}

            {state === "ai" && isAbstain && (
              <div className="flex flex-col gap-1">
                <span className={label}>Hasil Analisis AI — Safety Gate</span>
                <div
                  role="status"
                  className="flex flex-col gap-1.5 rounded-md border border-secondary-300 bg-secondary-100 p-3 text-secondary-1000"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5 text-b3 font-bold">
                      <AlertTriangle className="size-4 shrink-0 text-secondary-800" />
                      Belum Konklusif (ABSTAIN)
                    </span>
                    <span className="rounded-sm bg-secondary-200 px-2 py-0.5 text-b5 font-bold text-secondary-1000">
                      Wajib Telaah Radiolog
                    </span>
                  </div>
                  <p className="text-b4">{formatAbstainReason(exam.abstainReason)}.</p>
                  <p className="text-b4">
                    <b>ABSTAIN bukan berarti hasil negatif.</b> Teruskan pemeriksaan ini ke dokter radiologi untuk telaah mandiri.
                  </p>
                </div>
              </div>
            )}

            {state === "ai" && !isAbstain && (
              <div className="flex flex-col gap-1">
                <span className={label}>Hasil Analisis AI</span>
                <div className="flex items-center justify-between rounded-md border border-secondary-300 bg-secondary-200 p-2 text-secondary-1000">
                  <span className="text-b2 font-bold">{result(exam.aiPositive)}</span>
                  <span>
                    Confidence Score: <b>{exam.aiScore}%</b>
                  </span>
                </div>
              </div>
            )}

            {(state === "auto" || state === "assigned") && (
              <InfoBox>
                <InfoRow label="Status">Menunggu Verifikasi</InfoRow>
                {state === "assigned" && <InfoRow label="Nama Radiologi">{radiologist}</InfoRow>}
                <InfoRow label="Hasil Analisis AI">{ai}</InfoRow>
              </InfoBox>
            )}

            {state === "verified" && exam.verdictPositive !== null && (
              <InfoBox>
                <InfoRow label="Nama Radiologi">{radiologist}</InfoRow>
                <InfoRow label="Tanggal diverifikasi">{exam.verifiedAt!.split("-").reverse().join("/")}</InfoRow>
                <InfoRow label="Hasil Verifikasi">
                  <span className="block font-bold">{result(exam.verdictPositive)}</span>
                  {isAbstain ? (
                    <span className="block text-b4">(Keputusan mandiri radiolog — AI sebelumnya ABSTAIN)</span>
                  ) : (
                    exam.verdictPositive !== exam.aiPositive && <span className="block text-b4">(Hasil Deteksi AI ditolak)</span>
                  )}
                </InfoRow>
                <div>
                  <span className={`${label} block`}>Catatan</span>
                  <p>{exam.note}</p>
                </div>
              </InfoBox>
            )}
            <ImageViewer key={exam.images[0] ?? "img"} images={exam.images} />
          </div>
        </section>
      </div>

      {actionError && (
        <p role="alert" className="mt-3 text-right text-b4 font-bold text-[#991b1b]">
          {actionError}
        </p>
      )}

      {state === "retake" && (
        <div className="sticky bottom-5 mt-auto flex justify-end gap-[9px] pt-5">
          <button
            type="button"
            disabled={retaking}
            onClick={() => retakeInputRef.current?.click()}
            className="flex flex-1 cursor-pointer items-center justify-center gap-2 rounded-md bg-[#b91c1c] px-4 py-2 text-b3 font-bold text-neutral-100 transition-colors hover:bg-[#991b1b] disabled:cursor-not-allowed disabled:opacity-60 @md:w-[220px] @md:flex-none"
          >
            <UploadCloud className="size-4" />
            {retaking ? "Mengunggah..." : "Unggah Ulang Citra"}
          </button>
        </div>
      )}

      {state === "ai_failed" && (
        <div className="sticky bottom-5 mt-auto flex justify-end gap-[9px] pt-5">
          <Button
            variant="outline"
            disabled={retaking}
            onClick={() => retakeInputRef.current?.click()}
            className="flex-1 justify-center @md:w-[196px] @md:flex-none"
          >
            {retaking ? "Mengunggah..." : "Unggah Ulang Citra"}
          </Button>
          <button
            type="button"
            disabled={retrying}
            onClick={handleRetryAnalyze}
            className="flex flex-1 cursor-pointer items-center justify-center gap-2 rounded-md bg-[#b91c1c] px-4 py-2 text-b3 font-bold text-neutral-100 transition-colors hover:bg-[#991b1b] disabled:cursor-not-allowed disabled:opacity-60 @md:w-[196px] @md:flex-none"
          >
            <RefreshCw className="size-4" />
            {retrying ? "Menganalisis..." : "Coba Analisis Ulang"}
          </button>
        </div>
      )}

      {state === "verified" && (
        <div className="sticky bottom-5 mt-auto flex justify-end gap-[9px] pt-5">
          <Button variant="neutral" href={`${href}/laporan`} className="flex-1 justify-center @md:w-[188px] @md:flex-none">
            Export Laporan
          </Button>
        </div>
      )}

      {state === "ai" && (
        <div className="sticky bottom-5 mt-auto flex justify-end gap-[9px] pt-5">
          <Button variant="outline" href={`${href}/assign`} className="flex-1 justify-center @md:w-[188px] @md:flex-none">
            Manual Assignment
          </Button>
          <Button variant="neutral" disabled={assigning} onClick={handleAutoAssign} className="flex-1 justify-center @md:w-[188px] @md:flex-none">
            {assigning ? "Menugaskan..." : "Automatic Assignment"}
          </Button>
        </div>
      )}
    </div>
  );
}
