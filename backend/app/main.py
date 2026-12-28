import logging
import os
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.api.v1.router import api_v1_router

logger = logging.getLogger("teleradiologi.app")

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=(
        "Backend API Platform Teleradiologi Berbasis AI dengan Safety-by-Design, "
        "Image Quality Assessment (IQA), dan Tri-State Selective Prediction "
        "(PREDICT / RETAKE_REQUIRED / ABSTAIN)."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

# Konfigurasi CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Keamanan citra medis: berkas citra TIDAK diekspos via URL publik secara default.
# Akses citra medis dilayani melalui endpoint terotentikasi /api/v1/examinations/{id}/images/.../content.
uploads_path = settings.UPLOAD_DIR
os.makedirs(uploads_path, exist_ok=True)
if settings.ALLOW_PUBLIC_UPLOADS:
    app.mount("/uploads", StaticFiles(directory=uploads_path), name="uploads")


@app.exception_handler(Exception)
async def safe_unhandled_exception_handler(request: Request, exc: Exception):
    """
    Penanganan galat aman: jangan pernah membocorkan stack trace internal,
    path filesystem, atau detail kredensial ke klien.
    """
    logger.exception("Unhandled server error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": {
                "error_code": "INTERNAL_SERVER_ERROR",
                "message": "Terjadi kesalahan internal pada server. Silakan coba kembali.",
            }
        },
    )


# Hubungkan Router API v1
app.include_router(api_v1_router, prefix=settings.API_V1_STR)


@app.get("/", tags=["Health Check"])
def root():
    return {
        "status": "online",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "docs": "/docs",
        "safety_pipeline": {
            "enabled": True,
            "outcomes": ["PREDICT", "RETAKE_REQUIRED", "ABSTAIN"],
        },
        "endpoints": {
            "auth": f"{settings.API_V1_STR}/auth",
            "examinations": f"{settings.API_V1_STR}/examinations",
            "radiologist": f"{settings.API_V1_STR}/radiologist",
            "dashboard": f"{settings.API_V1_STR}/dashboard",
        },
    }
