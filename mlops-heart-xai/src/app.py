"""API FastAPI : prédiction du risque cardiaque + top-3 facteurs SHAP.

Lancement : uvicorn src.app:app --reload
"""
import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ARTIFACTS_DIR, FEATURES, MLFLOW_TRACKING_URI
from src.explainer_model import load_explainer

PREDICTION_LOG = ARTIFACTS_DIR / "predictions_log.jsonl"

FEATURE_LABELS = {
    "age": "Âge", "sex": "Sexe", "cp": "Type de douleur thoracique",
    "trestbps": "Pression artérielle au repos", "chol": "Cholestérol",
    "fbs": "Glycémie à jeun > 120 mg/dl", "restecg": "ECG au repos",
    "thalach": "Fréquence cardiaque max", "exang": "Angine d'effort",
    "oldpeak": "Dépression ST (oldpeak)", "slope": "Pente du segment ST",
    "ca": "Nb de vaisseaux colorés (fluoroscopie)", "thal": "Thalassémie",
}


class Patient(BaseModel):
    """Données cliniques d'un patient (aucun identifiant nominatif)."""
    age: int = Field(..., ge=18, le=100)
    sex: Literal[0, 1]
    cp: Literal[1, 2, 3, 4]
    trestbps: float = Field(..., ge=70, le=250)
    chol: float = Field(..., ge=100, le=600)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: float = Field(..., ge=60, le=220)
    exang: Literal[0, 1]
    oldpeak: float = Field(..., ge=0, le=7)
    slope: Literal[1, 2, 3]
    ca: Literal[0, 1, 2, 3]
    thal: Literal[3, 6, 7]

    model_config = {"json_schema_extra": {"example": {
        "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1,
        "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3,
        "ca": 0, "thal": 6}}}


class Resources:
    """Modèle et explainer chargés une seule fois au démarrage."""
    model = None
    explainer = None
    info: dict = {}


def load_resources():
    with open(ARTIFACTS_DIR / "run_info.json") as f:
        Resources.info = json.load(f)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    Resources.model = mlflow.xgboost.load_model(Resources.info["model_uri"])
    Resources.explainer = load_explainer(Resources.info["explainer_uri"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_resources()
    yield


app = FastAPI(title="Heart risk XAI API", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok" if Resources.model is not None else "not_loaded",
        "model_version": Resources.info.get("model_version"),
        "explainer_version": Resources.info.get("explainer_version"),
    }


@app.post("/predict")
def predict(patient: Patient):
    if Resources.model is None:
        raise HTTPException(503, "Modèle non chargé")

    x = pd.DataFrame([patient.model_dump()])[FEATURES]
    proba = float(Resources.model.predict_proba(x)[0, 1])
    shap_vals = np.asarray(Resources.explainer.shap_values(x))[0]

    top_idx = np.argsort(np.abs(shap_vals))[::-1][:3]
    top3 = [{
        "feature": FEATURES[i],
        "label": FEATURE_LABELS[FEATURES[i]],
        "value": float(x.iloc[0, i]),
        "shap_value": round(float(shap_vals[i]), 4),
        "effect": "augmente le risque" if shap_vals[i] > 0 else "diminue le risque",
    } for i in top_idx]

    request_id = str(uuid.uuid4())
    response = {
        "request_id": request_id,
        "probability": round(proba, 4),
        "prediction": int(proba >= 0.5),
        "risk_level": "élevé" if proba >= 0.7 else "modéré" if proba >= 0.3 else "faible",
        "top3_shap": top3,
        "model_version": Resources.info.get("model_version"),
        "explainer_version": Resources.info.get("explainer_version"),
        "disclaimer": "Outil d'aide à la décision, ne remplace pas l'avis d'un médecin.",
    }

    # Journal d'audit : sert aussi d'entrée au monitoring de dérive SHAP
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "features": patient.model_dump(),
        "shap_values": dict(zip(FEATURES, map(float, shap_vals))),
        "probability": proba,
        "model_version": response["model_version"],
        "explainer_version": response["explainer_version"],
    }
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    with open(PREDICTION_LOG, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return response
