import os
import pytest
from fastapi.testclient import TestClient

# Test memakai SQLite sementara agar tidak menyentuh database Postgres development.
# Harus di-set sebelum app diimpor.
os.environ["DATABASE_URL"] = "sqlite:///./test_teleradiologi.db"
os.environ.setdefault("SECRET_KEY", "test-secret-key-not-for-production")
os.environ["ENVIRONMENT"] = "development"
os.environ["ALLOW_PUBLIC_UPLOADS"] = "false"

from app.main import app  # noqa: E402
from seed_demo import seed  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def setup_database():
    """Menjalankan seeder sekali sebelum test suite dieksekusi."""
    seed()
    yield


@pytest.fixture()
def api_client():
    return TestClient(app)


def login_headers(client: TestClient, email: str, password: str = "password123") -> dict:
    res = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, f"Login failed for {email}: {res.text}"
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
