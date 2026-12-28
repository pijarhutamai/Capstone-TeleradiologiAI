import hashlib
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import HTTPException, UploadFile, status

from app.core.config import settings

# Diagnostic image formats supported for AI inference
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
# Non-image clinical attachments allowed as auxiliary files (never passed to AI models)
AUXILIARY_ATTACHMENT_EXTENSIONS = {".txt", ".docx", ".pdf", ".xlsx"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | AUXILIARY_ATTACHMENT_EXTENSIONS
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB


def is_image_path(path: str) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def resolve_safe_upload_path(rel_path: str) -> Optional[Path]:
    """
    Memastikan relative path berada secara aman di dalam UPLOAD_DIR (anti path-traversal).
    Mengembalikan Path absolut jika valid dan file ada, atau None jika tidak aman / tidak ditemukan.
    """
    if not rel_path or ".." in rel_path or os.path.isabs(rel_path):
        return None
    base = Path(settings.UPLOAD_DIR).resolve()
    candidate = (base / rel_path).resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def save_image_bytes(
    data: bytes,
    original_filename: str,
    extension: str,
    disease_type: str,
) -> Dict[str, Any]:
    """
    Menyimpan byte citra yang sudah tervalidasi ke uploads/images/{disease_type}/{uuid}{ext}.
    Tidak membocorkan path filesystem absolut ke response error.
    """
    clean_ext = extension.lower() if extension.startswith(".") else f".{extension.lower()}"
    if clean_ext not in IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "UNSUPPORTED_FORMAT",
                "failure_reason": "UNSUPPORTED_FORMAT",
                "message": f"Format citra '{clean_ext}' tidak didukung.",
            },
        )

    relative_dir = os.path.join("images", disease_type.lower())
    target_folder = os.path.join(settings.UPLOAD_DIR, relative_dir)
    os.makedirs(target_folder, exist_ok=True)

    unique_filename = f"{uuid.uuid4()}{clean_ext}"
    dest_path = os.path.join(target_folder, unique_filename)

    try:
        with open(dest_path, "wb") as f:
            f.write(data)
    except OSError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error_code": "STORAGE_WRITE_ERROR",
                "message": "Gagal menyimpan berkas citra medis ke penyimpanan aman.",
            },
        )

    rel_path = os.path.relpath(dest_path, settings.UPLOAD_DIR).replace("\\", "/")
    return {
        "name": Path(original_filename).name,
        "size": len(data),
        "path": rel_path,
        "sha256": compute_sha256(data),
    }


def save_uploaded_file(upload_file: UploadFile, relative_dir: str) -> Dict[str, Any]:
    """
    Menyimpan berkas upload ke direktori lokal di bawah UPLOAD_DIR/{relative_dir}/{uuid}.{ext}.
    Mengembalikan metadata {name, size, path}.
    """
    filename = Path(upload_file.filename or "upload.jpg").name
    file_ext = Path(filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "UNSUPPORTED_FORMAT",
                "failure_reason": "UNSUPPORTED_FORMAT",
                "message": (
                    f"Format berkas '{file_ext}' tidak didukung. "
                    f"Format yang diizinkan: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
                ),
            },
        )

    upload_file.file.seek(0, os.SEEK_END)
    file_size = upload_file.file.tell()
    upload_file.file.seek(0)
    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "CORRUPTED_IMAGE",
                "failure_reason": "CORRUPTED_IMAGE",
                "message": f"Berkas '{filename}' kosong (0 byte).",
            },
        )
    if file_size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "FILE_TOO_LARGE",
                "message": f"Ukuran berkas '{filename}' melebihi batas maksimal 50 MB.",
            },
        )

    target_folder = os.path.join(settings.UPLOAD_DIR, relative_dir)
    os.makedirs(target_folder, exist_ok=True)

    unique_filename = f"{uuid.uuid4()}{file_ext}"
    dest_path = os.path.join(target_folder, unique_filename)

    try:
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(upload_file.file, buffer)
    except OSError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error_code": "STORAGE_WRITE_ERROR",
                "message": "Gagal menyimpan berkas ke penyimpanan lokal.",
            },
        )

    rel_path = os.path.relpath(dest_path, settings.UPLOAD_DIR).replace("\\", "/")
    return {"name": filename, "size": file_size, "path": rel_path}


def save_medical_image(upload_file: UploadFile, disease_type: str) -> str:
    """
    Menyimpan berkas citra medis ke uploads/images/{disease_type}/{uuid}.{ext}.
    Mengembalikan relative file path untuk disimpan di database.
    """
    saved = save_uploaded_file(upload_file, os.path.join("images", disease_type.lower()))
    return saved["path"]
