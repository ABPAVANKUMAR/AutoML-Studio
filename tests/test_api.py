from fastapi.testclient import TestClient
from api import app

MODEL_ID = "e3555ad96eb3"

def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

def test_model_catalogue():
    with TestClient(app) as client:
        response = client.get("/models")
        assert response.status_code == 200
        assert response.json()["total"] >= 1

def test_production_prediction():
    with TestClient(app) as client:
        response = client.post("/predict", json={
            "model_id": MODEL_ID,
            "features": {
                "sepal_length": 5.8,
                "sepal_width": 3.0,
                "petal_length": 4.35,
                "petal_width": 1.3
            }
        })
        assert response.status_code == 200
        result = response.json()
        assert "prediction" in result
        assert "confidence" in result
        assert 0 <= result["confidence"] <= 1

def test_missing_feature_rejected():
    with TestClient(app) as client:
        response = client.post("/predict", json={
            "model_id": MODEL_ID,
            "features": {
                "sepal_length": 5.8,
                "sepal_width": 3.0,
                "petal_length": 4.35
            }
        })
        assert response.status_code == 422

def test_extra_feature_rejected():
    with TestClient(app) as client:
        response = client.post("/predict", json={
            "model_id": MODEL_ID,
            "features": {
                "sepal_length": 5.8,
                "sepal_width": 3.0,
                "petal_length": 4.35,
                "petal_width": 1.3,
                "extra": 10
            }
        })
        assert response.status_code == 422

def test_nonproduction_model_rejected():
    with TestClient(app) as client:
        response = client.post("/predict", json={
            "model_id": "invalid-model-id",
            "features": {
                "sepal_length": 5.8,
                "sepal_width": 3.0,
                "petal_length": 4.35,
                "petal_width": 1.3
            }
        })
        assert response.status_code == 404
