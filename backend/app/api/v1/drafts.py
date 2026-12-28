import json
import mimetypes
import os
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Form
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.api.v1.deps import require_role
from app.models.user import User
from app.models.draft import Draft
from app.models.enums import UserRole, DiseaseType
from app.schemas.draft import DraftOut, DraftFileMeta
from app.services.storage import resolve_safe_upload_path, save_uploaded_file

router = APIRouter(prefix="/drafts", tags=["Draft Pemeriksaan"])


def _serialize_draft(draft: Draft) -> DraftOut:
    raw_files = draft.files_meta if isinstance(draft.files_meta, list) else []
    files_out = [
        DraftFileMeta(
            name=str(item.get("name", "file")),
            size=int(item.get("size", 0)),
            path=str(item.get("path", "")),
            url=(
                f"{settings.API_V1_STR}/drafts/{draft.id}/files/{idx}/content"
                if item.get("path")
                else None
            ),
        )
        for idx, item in enumerate(raw_files)
        if isinstance(item, dict) and item.get("path")
    ]
    return DraftOut(
        id=draft.id,
        created_by=draft.created_by,
        disease_type=draft.disease_type,
        medical_record_no=draft.medical_record_no,
        patient_name=draft.patient_name,
        birth_day=draft.birth_day,
        birth_month=draft.birth_month,
        birth_year=draft.birth_year,
        gender=draft.gender,
        symptoms=draft.symptoms,
        files=files_out,
        saved_at=draft.saved_at,
    )


def _merge_files(
    existing_files_json: Optional[str],
    new_files: Optional[List[UploadFile]],
    user_id: int,
) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    if existing_files_json:
        try:
            parsed = json.loads(existing_files_json)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and item.get("path"):
                        merged.append({
                            "name": str(item.get("name", "file")),
                            "size": int(item.get("size", 0)),
                            "path": str(item["path"]),
                        })
        except Exception:
            pass

    if new_files:
        for f in new_files:
            if f is not None and f.filename:
                merged.append(save_uploaded_file(f, os.path.join("drafts", str(user_id))))

    return merged


@router.get("/", response_model=List[DraftOut])
def list_drafts(
    disease_type: Optional[DiseaseType] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """Daftar draft milik akun Faskes yang sedang login."""
    query = db.query(Draft).filter(Draft.created_by == current_user.id)
    if disease_type:
        query = query.filter(Draft.disease_type == disease_type)
    drafts = query.order_by(Draft.saved_at.desc()).all()
    return [_serialize_draft(d) for d in drafts]


@router.post("/", response_model=DraftOut, status_code=status.HTTP_201_CREATED)
def create_draft(
    disease_type: DiseaseType = Form(...),
    medical_record_no: str = Form(""),
    patient_name: str = Form(""),
    birth_day: str = Form(""),
    birth_month: str = Form(""),
    birth_year: str = Form(""),
    gender: Optional[str] = Form(None),
    symptoms: str = Form(""),
    existing_files_json: Optional[str] = Form(None),
    files: Optional[List[UploadFile]] = File(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """Simpan draft pemeriksaan baru ke PostgreSQL."""
    files_meta = _merge_files(existing_files_json, files, current_user.id)
    draft = Draft(
        created_by=current_user.id,
        disease_type=disease_type,
        medical_record_no=medical_record_no,
        patient_name=patient_name,
        birth_day=birth_day,
        birth_month=birth_month,
        birth_year=birth_year,
        gender=gender or None,
        symptoms=symptoms,
        files_meta=files_meta,
        saved_at=datetime.now(timezone.utc),
    )
    db.add(draft)
    db.commit()
    db.refresh(draft)
    return _serialize_draft(draft)


@router.put("/{draft_id}", response_model=DraftOut)
def update_draft(
    draft_id: int,
    disease_type: DiseaseType = Form(...),
    medical_record_no: str = Form(""),
    patient_name: str = Form(""),
    birth_day: str = Form(""),
    birth_month: str = Form(""),
    birth_year: str = Form(""),
    gender: Optional[str] = Form(None),
    symptoms: str = Form(""),
    existing_files_json: Optional[str] = Form(None),
    files: Optional[List[UploadFile]] = File(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """Perbarui draft yang sudah tersimpan."""
    draft = db.query(Draft).filter(Draft.id == draft_id, Draft.created_by == current_user.id).first()
    if not draft:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Draft tidak ditemukan")

    draft.disease_type = disease_type
    draft.medical_record_no = medical_record_no
    draft.patient_name = patient_name
    draft.birth_day = birth_day
    draft.birth_month = birth_month
    draft.birth_year = birth_year
    draft.gender = gender or None
    draft.symptoms = symptoms
    draft.files_meta = _merge_files(existing_files_json, files, current_user.id)
    draft.saved_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(draft)
    return _serialize_draft(draft)


@router.get("/{draft_id}/files/{file_index}/content")
def get_draft_file_content(
    draft_id: int,
    file_index: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """Mengirim berkas draft secara terotentikasi (hanya Faskes pemilik draft)."""
    draft = db.query(Draft).filter(Draft.id == draft_id, Draft.created_by == current_user.id).first()
    if not draft:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Draft tidak ditemukan")

    raw_files = draft.files_meta if isinstance(draft.files_meta, list) else []
    if file_index < 0 or file_index >= len(raw_files):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Berkas draft tidak ditemukan")

    item = raw_files[file_index]
    if not isinstance(item, dict) or not item.get("path"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Berkas draft tidak ditemukan")

    safe_file = resolve_safe_upload_path(str(item["path"]))
    if safe_file is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Berkas draft tidak ditemukan")

    guessed_type, _ = mimetypes.guess_type(str(item.get("name") or safe_file.name))
    return FileResponse(
        path=str(safe_file),
        media_type=guessed_type or "application/octet-stream",
        filename=str(item.get("name") or safe_file.name),
        headers={"Cache-Control": "private, no-store"},
    )


@router.delete("/{draft_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_draft(
    draft_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.faskes)),
):
    """Hapus draft milik Faskes yang sedang login."""
    draft = db.query(Draft).filter(Draft.id == draft_id, Draft.created_by == current_user.id).first()
    if not draft:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Draft tidak ditemukan")
    db.delete(draft)
    db.commit()
