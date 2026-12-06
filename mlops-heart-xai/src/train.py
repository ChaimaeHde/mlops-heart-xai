"""Entraînement XGBoost + explainer SHAP, le tout tracé et versionné dans MLflow.

Usage :
    python -m src.train                    # entraînement normal
    python -m src.train --update-baseline  # met aussi à jour reference/shap_ranking_baseline.json
"""
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pyfunc
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from mlflow.models import infer_signature
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

from src.config import (
    ARTIFACTS_DIR, DATA_PATH, EXPERIMENT_NAME, FEATURES, MLFLOW_TRACKING_URI,
    EXPLAINER_NAME, MODEL_NAME, RANDOM_STATE, REFERENCE_DIR,
)
from src.data import load_data, split_data
from src.explainer_model import ShapExplainerModel

PARAMS = {
    "n_estimators": 200,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
}


def file_sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def shap_ranking(shap_values: np.ndarray) -> dict:
    """Importance globale = moyenne des |SHAP| par variable, triée."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    return {FEATURES[i]: round(float(mean_abs[i]), 6) for i in order}


def main(update_baseline: bool = False):
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    with mlflow.start_run(run_name="xgb-shap") as run:
        # 1) Modèle
        model = xgb.XGBClassifier(**PARAMS)
        model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = {
            "test_auc": roc_auc_score(y_test, proba),
            "test_accuracy": accuracy_score(y_test, pred),
            "test_f1": f1_score(y_test, pred),
            "test_recall": recall_score(y_test, pred),  # important en clinique : rater un malade coûte cher
        }
        mlflow.log_params(PARAMS)
        mlflow.log_metrics(metrics)

        # 2) Explainer SHAP
        explainer = shap.TreeExplainer(model)
        shap_train = explainer.shap_values(X_train)
        shap_test = explainer.shap_values(X_test)

        ranking = shap_ranking(shap_train)

        # Sauvegardes locales : servent au test de cohérence et au monitoring
        X_train.to_csv(ARTIFACTS_DIR / "X_train.csv", index=False)
        X_test.to_csv(ARTIFACTS_DIR / "X_test.csv", index=False)
        np.save(ARTIFACTS_DIR / "shap_train.npy", shap_train)
        np.save(ARTIFACTS_DIR / "shap_test.npy", shap_test)
        with open(ARTIFACTS_DIR / "shap_ranking.json", "w") as f:
            json.dump(ranking, f, indent=2)

        # Résumé global SHAP (graphique)
        shap.summary_plot(shap_train, X_train, show=False)
        plt.tight_layout()
        plt.savefig(ARTIFACTS_DIR / "shap_summary.png", dpi=120)
        plt.close()
        shap.summary_plot(shap_train, X_train, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(ARTIFACTS_DIR / "shap_importance_bar.png", dpi=120)
        plt.close()

        for name in ["X_test.csv", "shap_test.npy", "shap_train.npy",
                     "shap_ranking.json", "shap_summary.png", "shap_importance_bar.png"]:
            mlflow.log_artifact(str(ARTIFACTS_DIR / name), artifact_path="shap_reference")

        # 3) Versionnement modèle + explainer (traçabilité)
        signature = infer_signature(X_train, proba)
        model_info = mlflow.xgboost.log_model(
            model, name="model", signature=signature,
            input_example=X_train.head(3), registered_model_name=MODEL_NAME,
        )
        # L'explainer est un actif à part entière : enregistré et versionné comme le modèle
        explainer_info = mlflow.pyfunc.log_model(
            name="explainer",
            python_model=ShapExplainerModel(explainer, FEATURES),
            input_example=X_train.head(3),
            registered_model_name=EXPLAINER_NAME,
            pip_requirements=[f"shap=={shap.__version__}", f"xgboost=={xgb.__version__}"],
        )

        shap_hash = hashlib.sha256(np.round(shap_test, 6).tobytes()).hexdigest()
        mlflow.set_tags({
            "data_sha256": file_sha256(DATA_PATH),
            "shap_version": shap.__version__,
            "xgboost_version": xgb.__version__,
            "explainer_type": "TreeExplainer",
            "shap_test_sha256": shap_hash,
            "top3_features": ", ".join(list(ranking)[:3]),
        })
        # Lien explicite modèle <-> explainer dans le registry (piste d'audit)
        client = mlflow.MlflowClient()
        model_version = model_info.registered_model_version
        explainer_version = explainer_info.registered_model_version
        client.set_model_version_tag(MODEL_NAME, model_version, "explainer_version", explainer_version)
        client.set_model_version_tag(EXPLAINER_NAME, explainer_version, "model_version", model_version)

        run_info = {
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "explainer_uri": explainer_info.model_uri,
            "model_version": model_version,
            "explainer_version": explainer_version,
            "shap_test_sha256": shap_hash,
            "metrics": {k: round(v, 4) for k, v in metrics.items()},
        }
        with open(ARTIFACTS_DIR / "run_info.json", "w") as f:
            json.dump(run_info, f, indent=2)

    if update_baseline:
        REFERENCE_DIR.mkdir(exist_ok=True)
        with open(REFERENCE_DIR / "shap_ranking_baseline.json", "w") as f:
            json.dump(ranking, f, indent=2)
        print("Baseline SHAP mise à jour.")

    print(json.dumps(run_info, indent=2))
    print("Top SHAP :", list(ranking)[:5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-baseline", action="store_true")
    main(parser.parse_args().update_baseline)
