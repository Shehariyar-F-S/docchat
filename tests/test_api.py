from fastapi.testclient import TestClient
from unittest.mock import patch
from app.main import app

client = TestClient(app)

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"

def test_health_endpoint_exists():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "services" in data

@patch("app.api.routes.process_pdf")
@patch("app.api.routes.ingest_chunks")
def test_ingest_pdf(mock_ingest, mock_process):
    mock_process.return_value = [{"text": "test", "metadata": {}}]
    mock_ingest.return_value = 1

    with open("tests/sample.pdf", "rb") as f:
        response = client.post(
            "/api/v1/ingest",
            files={"file": ("test.pdf", f, "application/pdf")}
        )
    assert response.status_code == 200
    assert response.json()["chunks_created"] == 1

@patch("app.api.routes.retrieve")
@patch("app.api.routes.generate")
@patch("app.api.routes.log_query")
def test_query(mock_log, mock_generate, mock_retrieve):
    mock_retrieve.return_value = ([{
        "text": "Paris is the capital of France.",
        "metadata": {"filename": "geo.pdf", "page": 1, "chunk_index": 0},
        "relevance_score": 0.92
    }], 45.2)
    mock_generate.return_value = ("Paris is the capital of France.", 320.1)
    mock_log.return_value = "run-abc123"

    response = client.post("/api/v1/query", json={
        "question": "What is the capital of France?"
    })
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert len(data["sources"]) == 1
    assert data["sources"][0]["relevance_score"] == 0.92

def test_query_too_short():
    response = client.post("/api/v1/query", json={"question": "Hi"})
    assert response.status_code == 422

def test_ingest_non_pdf():
    response = client.post(
        "/api/v1/ingest",
        files={"file": ("doc.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 400
