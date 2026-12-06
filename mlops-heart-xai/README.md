# Pipeline MLOps explicable – prédiction du risque cardiaque

Mini-projet du module **MLOps et Cloud computing** (ENSAM Rabat, filière INDIA, 2026/2027).

Modèle XGBoost sur le jeu UCI Heart Disease (Cleveland). Chaque prédiction est accompagnée
de ses 3 facteurs SHAP principaux, et l'explainer SHAP est traité comme un actif MLOps :
versionné dans MLflow, testé en CI et surveillé en production (dérive PSI / KS).

Question de départ : *quand le modèle « change d'avis », peut-on le voir venir grâce à la
dérive des explications ?*

## Démarrage en 3 commandes

```bash
pip install -r requirements.txt
python -m src.train
uvicorn src.app:app --reload        # puis http://localhost:8000/docs
```

Python 3.11 ou 3.12 recommandé.

Commandes utiles ensuite :

```bash
pytest -v                                                   # tests (cohérence SHAP + API)
python -m src.check_shap_ranking                            # contrôle du classement SHAP
python -m monitoring.drift_report --scenario case_mix       # rapport de dérive sur un lot simulé
python -m monitoring.drift_report --source log              # dérive sur les vraies requêtes de l'API
python -m monitoring.simulate_drift                         # expérience complète (graphique)
mlflow ui --backend-store-uri sqlite:///mlflow.db           # interface MLflow
```

## Structure

```
├── data/heart_cleveland.csv          # UCI Heart Disease, Cleveland (303 patients)
├── src/
│   ├── config.py                     # chemins, noms MLflow, seuils
│   ├── data.py                       # chargement, nettoyage, split
│   ├── train.py                      # XGBoost + SHAP + MLflow
│   ├── explainer_model.py            # enveloppe pyfunc pour versionner l'explainer
│   ├── app.py                        # API FastAPI
│   └── check_shap_ranking.py         # contrôle CI du classement SHAP
├── tests/
│   ├── test_shap_consistency.py      # SHAP rechargés == SHAP de l'entraînement
│   └── test_api.py
├── monitoring/
│   ├── drift_report.py               # PSI + KS sur la distribution SHAP (+ Evidently)
│   └── simulate_drift.py             # expérience de dérive progressive
├── reference/shap_ranking_baseline.json   # classement SHAP de référence (versionné)
└── .github/workflows/ci.yml
```

## Le pipeline

1. **Données** – 303 patients, 13 variables cliniques. Les 6 patients avec `ca` ou `thal`
   manquant sont retirés (297 restants). Cible binaire : présence d'une maladie cardiaque.
   Split stratifié 75 / 25.
2. **Entraînement** (`src/train.py`) – XGBoost (200 arbres, profondeur 3). Sur le jeu de test :
   AUC ≈ 0,92, accuracy ≈ 0,89, rappel ≈ 0,89.
3. **Explications** – `shap.TreeExplainer`. On enregistre dans MLflow : le résumé global
   (graphiques + classement des variables), les SHAP du jeu de test et leur empreinte SHA-256.
4. **Versionnement** – le modèle (`heart-risk-xgb`) et l'explainer (`heart-risk-shap-explainer`)
   sont deux modèles du Model Registry, liés par des tags (`explainer_version` / `model_version`).
   Le run garde aussi le hash du jeu de données et les versions de shap/xgboost.
   *Remarque :* `mlflow.shap.log_explainer` enregistre bien un TreeExplainer mais son rechargement
   échoue avec shap 0.54 (`Unsupported encoder type found: None`). On a donc enveloppé l'explainer
   dans un modèle `mlflow.pyfunc` (voir `src/explainer_model.py`).
5. **API** (`src/app.py`) – `POST /predict` renvoie la probabilité, un niveau de risque, le top-3
   SHAP (variable, valeur, contribution, sens) et les versions modèle/explainer. Les entrées sont
   validées (plages cliniques plausibles). Chaque requête est journalisée dans
   `artifacts/predictions_log.jsonl`.
6. **CI** (`.github/workflows/ci.yml`) – à chaque push : entraînement, tests de cohérence SHAP,
   contrôle du classement SHAP par rapport à `reference/shap_ranking_baseline.json`
   (même variable n°1, ≥ 4/5 variables communes dans le top-5, Spearman ≥ 0,8), puis
   monitoring sur un lot sans dérive (doit passer sans alerte).
7. **Monitoring** (`monitoring/drift_report.py`) – compare la distribution SHAP d'un lot courant à
   la référence (SHAP du jeu de test) : PSI et test de Kolmogorov-Smirnov par variable, plus des
   rapports HTML Evidently (variables brutes et valeurs SHAP). Alerte si PSI ≥ 0,2 **et** KS p < 0,05.

### Pourquoi le jeu de test comme référence ?

Au début on utilisait les SHAP du jeu d'entraînement. Résultat : 8 variables en alerte sur un lot
*sans aucune dérive*. Le modèle connaît les patients d'entraînement, leurs SHAP sont plus marqués.
Avec une référence hors-échantillon et la double condition PSI + KS, le lot témoin ne déclenche
plus d'alerte.

### Résultat de l'expérience de dérive

`monitoring/simulate_drift.py` applique 3 scénarios avec une intensité croissante (0 → 1, 5 tirages) :

| Scénario | Ce qui change | % prédictions modifiées (intensité 1) | Alertes SHAP | Alertes variables |
|---|---|---|---|---|
| `aging` | patients +10 ans, FC max −15 | ~7 % | 2,4 | 2 |
| `chol_calibration` | cholestérol surestimé de 30 % | ~6 % | 3,6 | 1 |
| `case_mix` | plus de patients asymptomatiques avec vaisseaux atteints | ~26 % | 4,0 | 1,4 |

Ce qu'on en retient : la dérive SHAP ne détecte pas tout plus tôt (sur `aging`, la dérive des
variables brutes apparaît avant). Mais quand le changement de population touche les variables qui
comptent pour le modèle (`case_mix`), les SHAP réagissent plus tôt et plus fort que les données
brutes, et c'est justement le cas où le modèle change le plus d'avis. Les deux surveillances sont
complémentaires. Limite importante : la référence ne contient que 75 patients, le PSI reste bruité.

## Considérations de conformité médicale

- **Confidentialité** : l'API ne reçoit aucun identifiant (nom, CIN, IPP), seulement des variables
  cliniques. Le journal contient un `request_id` aléatoire. En situation réelle, il faudrait
  chiffrer le journal, limiter sa durée de conservation et contrôler l'accès.
- **Réglementation** : au Maroc, la loi 09-08 (protection des données personnelles, CNDP) s'applique
  aux données de santé. En Europe : RGPD (art. 9, données de santé), AI Act (système à haut risque)
  et règlement MDR 2017/745 si l'outil est utilisé comme dispositif médical.
- **Traçabilité / audit** : chaque prédiction est rattachée à une version de modèle et une version
  d'explainer ; chaque version renvoie à un run MLflow (paramètres, métriques, hash des données).
- **Usage** : outil d'aide à la décision, il ne remplace pas le médecin. Le jeu Cleveland est petit,
  ancien (1988) et majoritairement masculin : le modèle n'est pas validé cliniquement.

## Données

UCI Machine Learning Repository – Heart Disease (Cleveland), Janosi, Steinbrunn, Pfisterer et Detrano (1988).
Encodage UCI d'origine (`cp` 1–4, `thal` 3/6/7, `?` pour les valeurs manquantes).
