"""Expérience : la dérive des explications SHAP prévient-elle un changement d'avis du modèle ?

Pour chaque scénario, on augmente progressivement l'intensité de la dérive et on mesure :
  - flip_rate      : % de patients dont la classe prédite change par rapport au même lot
                     sans dérive (= le modèle "change d'avis")
  - shap_alerts    : nb de variables en alerte sur la distribution SHAP (PSI + KS)
  - feature_alerts : nb de variables en alerte sur les données brutes (PSI + KS)
On répète sur plusieurs tirages et on moyenne.

Usage : python -m monitoring.simulate_drift
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, FEATURES, MLFLOW_TRACKING_URI
from src.explainer_model import load_explainer
from monitoring.drift_report import REPORT_DIR, compare, simulate_batch

SCENARIOS = ["aging", "chol_calibration", "case_mix"]
INTENSITIES = np.round(np.linspace(0, 1, 6), 2)
SEEDS = range(5)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    run_info = json.load(open(ARTIFACTS_DIR / "run_info.json"))
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model = mlflow.xgboost.load_model(run_info["model_uri"])
    explainer = load_explainer(run_info["explainer_uri"])

    X_ref = pd.read_csv(ARTIFACTS_DIR / "X_test.csv")[FEATURES].to_numpy(float)
    shap_ref = np.load(ARTIFACTS_DIR / "shap_test.npy")

    rows = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            base = simulate_batch(scenario, 0.0, seed=seed)
            base_pred = model.predict(base)
            for intensity in INTENSITIES:
                batch = simulate_batch(scenario, intensity, seed=seed)
                pred = model.predict(batch)
                proba = model.predict_proba(batch)[:, 1]
                shap_cur = np.asarray(explainer.shap_values(batch))
                shap_tab = compare(shap_ref, shap_cur)
                feat_tab = compare(X_ref, batch.to_numpy(float))
                if scenario == "case_mix":
                    # ici ce sont d'autres patients, pas les mêmes modifiés : on compare au taux de positifs
                    flip = abs(pred.mean() - base_pred.mean())
                else:
                    flip = float((pred != base_pred).mean())
                rows.append({
                    "scenario": scenario, "seed": seed, "intensity": intensity,
                    "flip_rate": flip, "mean_proba": float(proba.mean()),
                    "shap_alerts": int((shap_tab["status"] == "ALERTE").sum()),
                    "shap_psi_max": float(shap_tab["psi"].max()),
                    "feature_alerts": int((feat_tab["status"] == "ALERTE").sum()),
                })

    df = pd.DataFrame(rows)
    res = df.groupby(["scenario", "intensity"]).mean(numeric_only=True).drop(columns="seed").round(3)
    res.to_csv(REPORT_DIR / "simulation_results.csv")
    print(res.to_string())

    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(15, 4), sharey=False)
    for ax, scenario in zip(axes, SCENARIOS):
        r = res.loc[scenario]
        ax.plot(r.index, r["shap_alerts"], "o-", label="alertes SHAP")
        ax.plot(r.index, r["feature_alerts"], "s--", label="alertes variables")
        ax.set_xlabel("intensité de la dérive")
        ax.set_ylabel("nb de variables en alerte")
        ax.set_title(scenario)
        ax2 = ax.twinx()
        ax2.plot(r.index, 100 * r["flip_rate"], "^:", color="tab:red", label="% changement de prédiction")
        ax2.set_ylabel("% changement de prédiction", color="tab:red")
        if scenario == SCENARIOS[0]:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "simulation_drift.png", dpi=120)
    print(f"\nRésultats : {REPORT_DIR / 'simulation_results.csv'}")


if __name__ == "__main__":
    main()
