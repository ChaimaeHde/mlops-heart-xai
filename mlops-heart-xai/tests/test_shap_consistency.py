"""Vérifie que l'explainer rechargé depuis MLflow redonne les SHAP de l'entraînement.

Prérequis : avoir lancé `python -m src.train` (crée artifacts/ et mlflow.db).
"""
import json

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import pytest

from src.config import ARTIFACTS_DIR, FEATURES, MLFLOW_TRACKING_URI, TOP_K_RANKING
from src.explainer_model import load_explainer
from src.train import shap_ranking


@pytest.fixture(scope="module")
def run_info():
    with open(ARTIFACTS_DIR / "run_info.json") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def explainer(run_info):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return load_explainer(run_info["explainer_uri"])


@pytest.fixture(scope="module")
def X_test():
    return pd.read_csv(ARTIFACTS_DIR / "X_test.csv")[FEATURES]


def test_shap_values_identical(explainer, X_test):
    """Les SHAP recalculés doivent être identiques à ceux enregistrés à l'entraînement."""
    expected = np.load(ARTIFACTS_DIR / "shap_test.npy")
    actual = np.asarray(explainer.shap_values(X_test))
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_shap_hash_matches_mlflow_tag(explainer, X_test, run_info):
    """L'empreinte des SHAP correspond au tag enregistré dans le run MLflow."""
    import hashlib
    actual = np.asarray(explainer.shap_values(X_test))
    h = hashlib.sha256(np.round(actual, 6).tobytes()).hexdigest()
    run = mlflow.get_run(run_info["run_id"])
    assert h == run.data.tags["shap_test_sha256"]


def test_shap_additivity(explainer, X_test, run_info):
    """Propriété de base de SHAP : base_value + somme des SHAP = sortie du modèle (log-odds)."""
    model = mlflow.xgboost.load_model(run_info["model_uri"])
    margin = model.predict(X_test, output_margin=True)
    shap_vals = np.asarray(explainer.shap_values(X_test))
    reconstructed = explainer.expected_value + shap_vals.sum(axis=1)
    np.testing.assert_allclose(reconstructed, margin, atol=1e-4)


def test_top_k_ranking_stable(explainer):
    """Le top-k des variables (importance globale) ne change pas après rechargement."""
    X_train = pd.read_csv(ARTIFACTS_DIR / "X_train.csv")[FEATURES]
    with open(ARTIFACTS_DIR / "shap_ranking.json") as f:
        saved = list(json.load(f))[:TOP_K_RANKING]
    recomputed = list(shap_ranking(np.asarray(explainer.shap_values(X_train))))[:TOP_K_RANKING]
    assert recomputed == saved
