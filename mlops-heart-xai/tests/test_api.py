"""Tests de l'API FastAPI (nécessite un modèle entraîné)."""
from fastapi.testclient import TestClient

from src.app import app

PATIENT = {
    "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1,
    "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3,
    "ca": 0, "thal": 6,
}


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_predict_returns_proba_and_top3():
    with TestClient(app) as client:
        r = client.post("/predict", json=PATIENT)
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["probability"] <= 1.0
        assert len(body["top3_shap"]) == 3
        # le top-3 doit être trié par |SHAP| décroissant
        vals = [abs(f["shap_value"]) for f in body["top3_shap"]]
        assert vals == sorted(vals, reverse=True)


def test_predict_rejects_invalid_input():
    with TestClient(app) as client:
        bad = dict(PATIENT, age=250)
        assert client.post("/predict", json=bad).status_code == 422
