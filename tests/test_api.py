from fastapi.testclient import TestClient

from feature_selection_service.api.app import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_feature_selection_endpoint():
    payload = {
        "target": "failure",
        "strategy": "ensemble",
        "top_k": 2,
        "data": [
            {"pressure": 1.0, "temperature": 10, "vibration": 0.1, "failure": 0},
            {"pressure": 2.0, "temperature": 12, "vibration": 0.2, "failure": 0},
            {"pressure": 3.0, "temperature": 14, "vibration": 0.3, "failure": 1},
            {"pressure": 4.0, "temperature": 18, "vibration": 0.5, "failure": 1},
        ],
    }
    response = client.post("/v1/feature-selection", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "ensemble"
    assert len(body["selected_features"]) == 2

