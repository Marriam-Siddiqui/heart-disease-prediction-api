from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert "version" in payload


def test_predict_endpoint():
    patient = {
        "age": 58,
        "sex": 1,
        "cp": 0,
        "trestbps": 100,
        "chol": 248,
        "fbs": 0,
        "restecg": 1,
        "thalach": 122,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 0,
        "thal": 2,
    }

    response = client.post("/predict", json=patient)
    assert response.status_code == 200
    data = response.json()
    assert data["disease_prediction"] in {"Yes", "No"}
    assert isinstance(data["probability"], float)
    assert 0.0 <= data["probability"] <= 1.0
    assert isinstance(data["confidence"], float)
    assert 0.0 <= data["confidence"] <= 1.0