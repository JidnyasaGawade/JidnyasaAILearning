"""Smoke test for /health. Uses FastAPI's in-process TestClient, so it
passes in CI even without a running Postgres — the DB dependency check
inside /health reports its own error in that case, which is exactly what
these assertions check for.
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_returns_200():
    response = client.get("/health")
    assert response.status_code == 200


def test_health_reports_dependencies():
    body = client.get("/health").json()
    assert "status" in body
    assert "dependencies" in body
    assert "database" in body["dependencies"]
