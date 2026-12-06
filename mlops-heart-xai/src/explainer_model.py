"""Enveloppe MLflow (pyfunc) pour l'explainer SHAP.

Au départ on utilisait mlflow.shap.log_explainer, mais avec shap 0.54 le
rechargement d'un TreeExplainer échoue ("Unsupported encoder type found: None").
On enregistre donc l'explainer comme modèle pyfunc : il est sérialisé avec
cloudpickle, versionné dans le Model Registry et rechargeable comme le modèle.
"""
import mlflow.pyfunc
import numpy as np
import pandas as pd


class ShapExplainerModel(mlflow.pyfunc.PythonModel):
    def __init__(self, explainer, feature_names):
        self.explainer = explainer
        self.feature_names = list(feature_names)

    def predict(self, context, model_input: pd.DataFrame, params=None):
        """Retourne les valeurs SHAP (une colonne par variable)."""
        values = self.explainer.shap_values(model_input[self.feature_names])
        return pd.DataFrame(np.asarray(values), columns=self.feature_names)


def load_explainer(uri: str):
    """Recharge l'explainer SHAP depuis MLflow (objet shap.TreeExplainer)."""
    return mlflow.pyfunc.load_model(uri).unwrap_python_model().explainer
