# tests/test_api.py
from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)

def test_predict():
    payload = {
        "math_score": 80, "programming": 85, "creativity": 50,
        "communication": 60, "management": 40, "problem_solving": 90
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "recommended_domain" in data
    assert "top3" in data
    assert isinstance(data["top3"], list) and len(data["top3"]) >= 1
