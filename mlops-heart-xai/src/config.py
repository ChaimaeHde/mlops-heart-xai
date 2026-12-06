"""Paramètres communs du projet (chemins, noms MLflow, seuils)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "heart_cleveland.csv"
ARTIFACTS_DIR = ROOT / "artifacts"          # sorties locales (non versionnées)
REFERENCE_DIR = ROOT / "reference"          # baseline versionnée dans git

MLFLOW_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT_NAME = "heart-risk-xai"
MODEL_NAME = "heart-risk-xgb"
EXPLAINER_NAME = "heart-risk-shap-explainer"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET = "target"

RANDOM_STATE = 42
TEST_SIZE = 0.25

# Seuils de monitoring (valeurs usuelles pour le PSI)
PSI_WARNING = 0.1
PSI_ALERT = 0.2
KS_PVALUE = 0.05

# Nombre de variables du top SHAP qu'on contrôle en CI
TOP_K_RANKING = 5
