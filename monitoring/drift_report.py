"""Rapport de dérive : PSI + test KS sur la distribution des valeurs SHAP.

Référence : SHAP calculés sur le jeu de test (artifacts/shap_test.npy), c.-à-d. des
données jamais vues par le modèle. On a d'abord pris les SHAP du jeu d'entraînement,
mais ils sont plus "extrêmes" (le modèle connaît ces patients) et le PSI déclenchait
des alertes même sans aucune dérive.
Lot courant :
  --source log       -> prédictions réelles journalisées par l'API
  --source simulate  -> lot simulé à partir du jeu de test, avec un scénario de dérive

Exemples :
    python -m monitoring.drift_report --source simulate --scenario none
    python -m monitoring.drift_report --source simulate --scenario aging --intensity 1
    python -m monitoring.drift_report --source log
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import (
    ARTIFACTS_DIR, FEATURES, KS_PVALUE, MLFLOW_TRACKING_URI, PSI_ALERT, PSI_WARNING,
    RANDOM_STATE,
)
from src.explainer_model import load_explainer

REPORT_DIR = ARTIFACTS_DIR / "monitoring"
SCENARIOS = ["none", "aging", "chol_calibration", "case_mix"]


# ---------------------------------------------------------------- métriques
def psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index avec des classes fixées sur les quantiles de la référence."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:          # variable quasi constante
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    eps = 1e-4
    ref_pct, cur_pct = np.clip(ref_pct, eps, None), np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def status(psi_value: float, ks_pvalue: float) -> str:
    """Avec ~75 patients en référence le PSI seul est bruité : on exige aussi un KS significatif."""
    if psi_value >= PSI_ALERT and ks_pvalue < KS_PVALUE:
        return "ALERTE"
    if psi_value >= PSI_WARNING or ks_pvalue < KS_PVALUE:
        return "surveillance"
    return "stable"


def compare(ref: np.ndarray, cur: np.ndarray) -> pd.DataFrame:
    rows = []
    for j, feat in enumerate(FEATURES):
        ks = ks_2samp(ref[:, j], cur[:, j])
        p = psi(ref[:, j], cur[:, j])
        rows.append({
            "feature": feat, "psi": round(p, 4), "ks_stat": round(float(ks.statistic), 4),
            "ks_pvalue": round(float(ks.pvalue), 4), "status": status(p, ks.pvalue),
            "ks_drift": bool(ks.pvalue < KS_PVALUE),
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- lots courants
def simulate_batch(scenario: str, intensity: float, n: int = 200, seed: int = RANDOM_STATE):
    """Construit un lot 'production' à partir du jeu de test (jamais vu à l'entraînement)."""
    rng = np.random.default_rng(seed)
    X = pd.read_csv(ARTIFACTS_DIR / "X_test.csv")[FEATURES]

    if scenario == "case_mix":
        # population plus 'grave' : on sur-échantillonne les patients asymptomatiques avec vaisseaux atteints
        w = 1 + intensity * 4 * ((X["cp"] == 4) & (X["ca"] > 0))
        idx = rng.choice(len(X), size=n, replace=True, p=w / w.sum())
    else:
        idx = rng.choice(len(X), size=n, replace=True)
    batch = X.iloc[idx].reset_index(drop=True).copy()

    # petit bruit de mesure pour que le lot ne soit pas une simple copie du jeu de test
    noise = {"age": 2, "trestbps": 5, "chol": 10, "thalach": 5, "oldpeak": 0.2}
    for col, sd in noise.items():
        batch[col] = batch[col] + rng.normal(0, sd, n)
    batch["age"] = batch["age"].round()
    batch["oldpeak"] = batch["oldpeak"].clip(lower=0)

    if scenario == "aging":
        # patientèle plus âgée (ex : nouveau service de gériatrie)
        batch["age"] = (batch["age"] + 10 * intensity).clip(upper=100)
        batch["thalach"] = (batch["thalach"] - 15 * intensity).clip(lower=60)
    elif scenario == "chol_calibration":
        # automate de labo mal calibré : cholestérol surestimé
        batch["chol"] = batch["chol"] * (1 + 0.3 * intensity)
    return batch


def batch_from_log():
    path = ARTIFACTS_DIR / "predictions_log.jsonl"
    if not path.exists():
        sys.exit("Aucun journal de prédictions : appelez d'abord l'API /predict.")
    rows = [json.loads(line) for line in open(path)]
    X = pd.DataFrame([r["features"] for r in rows])[FEATURES]
    shap_vals = pd.DataFrame([r["shap_values"] for r in rows])[FEATURES].to_numpy()
    return X, shap_vals


# ---------------------------------------------------------------- rapport
def evidently_report(X_ref: pd.DataFrame, X_cur: pd.DataFrame, shap_ref, shap_cur, out_dir):
    """Rapports HTML Evidently : dérive des variables et dérive des SHAP."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        print("Evidently non installé : rapport HTML ignoré.")
        return
    Report([DataDriftPreset()]).run(
        current_data=X_cur, reference_data=X_ref
    ).save_html(str(out_dir / "evidently_features.html"))
    cols = [f"shap_{f}" for f in FEATURES]
    Report([DataDriftPreset()]).run(
        current_data=pd.DataFrame(shap_cur, columns=cols),
        reference_data=pd.DataFrame(shap_ref, columns=cols),
    ).save_html(str(out_dir / "evidently_shap.html"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["simulate", "log"], default="simulate")
    parser.add_argument("--scenario", choices=SCENARIOS, default="none")
    parser.add_argument("--intensity", type=float, default=1.0)
    parser.add_argument("--no-evidently", action="store_true")
    parser.add_argument("--fail-on-alert", action="store_true",
                        help="code retour 1 si une variable dépasse le seuil d'alerte")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    run_info = json.load(open(ARTIFACTS_DIR / "run_info.json"))
    X_ref = pd.read_csv(ARTIFACTS_DIR / "X_test.csv")[FEATURES]
    shap_ref = np.load(ARTIFACTS_DIR / "shap_test.npy")

    if args.source == "log":
        X_cur, shap_cur = batch_from_log()
        label = "log"
    else:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        explainer = load_explainer(run_info["explainer_uri"])
        X_cur = simulate_batch(args.scenario, args.intensity)
        shap_cur = np.asarray(explainer.shap_values(X_cur))
        label = f"{args.scenario}_{args.intensity:g}"

    shap_table = compare(shap_ref, shap_cur)
    feat_table = compare(X_ref.to_numpy(float), X_cur.to_numpy(float))

    # changement de l'importance globale (classement)
    rank_ref = [FEATURES[i] for i in np.argsort(-np.abs(shap_ref).mean(0))]
    rank_cur = [FEATURES[i] for i in np.argsort(-np.abs(shap_cur).mean(0))]

    n_alerts = int((shap_table["status"] == "ALERTE").sum())
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "batch": label, "n_current": len(X_cur),
        "model_version": run_info.get("model_version"),
        "explainer_version": run_info.get("explainer_version"),
        "shap_psi_max": float(shap_table["psi"].max()),
        "shap_alerts": n_alerts,
        "top3_reference": rank_ref[:3], "top3_current": rank_cur[:3],
        "shap_drift": shap_table.to_dict(orient="records"),
        "feature_drift": feat_table.to_dict(orient="records"),
    }
    out_json = REPORT_DIR / f"drift_{label}.json"
    json.dump(summary, open(out_json, "w"), indent=2, ensure_ascii=False)

    if not args.no_evidently:
        evidently_report(X_ref, X_cur, shap_ref, shap_cur, REPORT_DIR)

    print(f"\n=== Dérive SHAP ({label}, n={len(X_cur)}) ===")
    print(shap_table.to_string(index=False))
    print(f"\nTop-3 référence : {rank_ref[:3]} | top-3 courant : {rank_cur[:3]}")
    print(f"Alertes SHAP (PSI >= {PSI_ALERT} et KS p < {KS_PVALUE}) : {n_alerts}")
    print(f"Rapport : {out_json}")

    if args.fail_on_alert and n_alerts > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
