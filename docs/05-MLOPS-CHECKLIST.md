# 05 — Checklist MLOps alignée sur le barème /20

État au 28/12/2026. Une case est cochée seulement si une preuve existe dans le dépôt ; ce qui manque est écrit sous la case.

## 1. Conception et DVC — 3 pts
- [x] Package `src/` propre, typé, documenté, formaté black / flake8 : contrôlé par la [CI](../.github/workflows/ci.yml)
- [x] `dvc.yaml`, `dvc.lock`, remote configuré, reproductibilité : [dvc.yaml](../dvc.yaml), [dvc.lock](../dvc.lock), remote DagsHub
  - Limite : les étapes de données sont verrouillées dans `dvc.lock` ; `train` et `evaluate` ont tourné sur GPU distant (Colab, Kaggle), hors `dvc repro`, et sont suivies dans MLflow.

## 2. MLflow — 3 pts
- [x] Runs avec paramètres, métriques, artefacts, courbes : [tracking.py](../src/models/tracking.py), runs sur DagsHub (identifiants dans [docs/09](09-IMPLEMENTATION.md))
- [x] Modèle champion enregistré dans Model Registry
  - Règles codées et seuils atteints pour les deux modèles ([champion.py](../src/models/champion.py), D020 et D022) ; promus le 28/12/2026 sur DagsHub : `dentvision-tabular` version 1 et `dentvision-yolo-detector` version 5.

## 3. Serving — 3 pts
- [x] FastAPI `/predict`, `/health`, validation Pydantic, batch : [main.py](../src/api/main.py), plus `/detect` pour YOLO
- [x] Docker multi-stage, non-root, healthcheck : [Dockerfile](../Dockerfile)

## 4. CI/CD — 4 pts
- [x] Tests unitaires, schémas, inférence ; couverture >75 % : [tests/](../tests), seuil imposé par la CI
- [x] GitHub Actions lint + tests ; rapport CML sur PR
  - Lint et tests en place ; rapport CML ([cml_report.py](../scripts/cml_report.py)) publié en commentaire, première fois sur la [PR 19](https://github.com/zouloulou75/dentvision-ai/pull/19).
  - En plus du critère : à chaque fusion dans `main`, image Docker publiée puis mise en ligne ([deploy.yml](../.github/workflows/deploy.yml), [docs/16](16-DEPLOIEMENT.md)). En service depuis le 28/12/2026 : première mise en ligne et retour arrière sans coupure (219 visites sur 219 réussies).

## 5. Orchestration et déploiement — 3 pts
- [x] Prefect 3.x : flow, tasks, retries, work pool, CRON : [retraining.py](../flows/retraining.py), [prefect.yaml](../prefect.yaml)
- [x] Blue/Green, Canary ou Shadow ; stratégie rollback : [blue_green.py](../src/deployment/blue_green.py) pour le modèle, [release.sh](../infra/server/release.sh) pour le code

## 6. Observabilité — 4 pts
- [x] KS sur variables numériques, Chi² sur catégorielles, PSI formel : [drift.py](../src/monitoring/drift.py) ; variables acceptées par l'enseignant (D021)
- [x] Dashboard HTML et métriques Prometheus OpenMetrics : [drift_report.py](../src/monitoring/drift_report.py), [metrics.py](../src/monitoring/metrics.py)
- [x] Déclenchement automatique d'un flow de réentraînement en cas de seuil dépassé, avec contrôle qualité avant promotion : [retraining.py](../flows/retraining.py), [retrain.py](../src/models/retrain.py)

## Bonus (1 à 2 pts selon guide)
- [x] Démo Streamlit / Gradio ou monitoring Grafana : [tableau de bord Grafana](../infra/grafana/dashboards/dentvision-api.json)

## Attention spécifique vision
Le choix des features et des groupes de référence pour KS/Chi²/PSI doit être justifié et accepté par l'enseignant. Un drift d'images n'est pas automatiquement capturé par ces tests.
