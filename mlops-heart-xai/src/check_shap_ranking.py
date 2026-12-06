"""Contrôle CI : le classement SHAP du nouveau modèle doit rester proche de la baseline.

On compare le top-k de l'importance globale (moyenne des |SHAP|) avec
reference/shap_ranking_baseline.json (versionné dans git). Si le top-k change
trop, la CI échoue : un changement de "raisonnement" du modèle doit être
validé explicitement (python -m src.train --update-baseline + commit).
"""
import json
import sys

from scipy.stats import spearmanr

from src.config import ARTIFACTS_DIR, REFERENCE_DIR, TOP_K_RANKING

MIN_TOPK_OVERLAP = 4      # au moins 4 variables communes sur le top-5
MIN_SPEARMAN = 0.8        # corrélation de rang minimale sur toutes les variables


def main() -> int:
    with open(REFERENCE_DIR / "shap_ranking_baseline.json") as f:
        baseline = list(json.load(f))
    with open(ARTIFACTS_DIR / "shap_ranking.json") as f:
        current = list(json.load(f))

    top_base, top_cur = baseline[:TOP_K_RANKING], current[:TOP_K_RANKING]
    overlap = len(set(top_base) & set(top_cur))
    rho = spearmanr([baseline.index(f) for f in current], range(len(current))).statistic

    print(f"Baseline top-{TOP_K_RANKING} : {top_base}")
    print(f"Courant  top-{TOP_K_RANKING} : {top_cur}")
    print(f"Variables communes : {overlap}/{TOP_K_RANKING} | Spearman : {rho:.3f}")

    ok = top_cur[0] == top_base[0] and overlap >= MIN_TOPK_OVERLAP and rho >= MIN_SPEARMAN
    print("Contrôle classement SHAP :", "OK" if ok else "ÉCHEC")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
