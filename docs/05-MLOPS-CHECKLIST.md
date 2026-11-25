# 05 — Checklist MLOps alignée sur le barème /20

## 1. Conception et DVC — 3 pts
- [ ] Package `src/` propre, typé, documenté, formaté black / flake8
- [ ] `dvc.yaml`, `dvc.lock`, remote configuré, reproductibilité

## 2. MLflow — 3 pts
- [ ] Runs avec paramètres, métriques, artefacts, courbes
- [ ] Modèle champion enregistré dans Model Registry

## 3. Serving — 3 pts
- [ ] FastAPI `/predict`, `/health`, validation Pydantic, batch
- [ ] Docker multi-stage, non-root, healthcheck

## 4. CI/CD — 4 pts
- [ ] Tests unitaires, schémas, inférence ; couverture >75 %
- [ ] GitHub Actions lint + tests ; rapport CML sur PR

## 5. Orchestration et déploiement — 3 pts
- [ ] Prefect 3.x : flow, tasks, retries, work pool, CRON
- [ ] Blue/Green, Canary ou Shadow ; stratégie rollback

## 6. Observabilité — 4 pts
- [ ] KS sur variables numériques, Chi² sur catégorielles, PSI formel
- [ ] Dashboard HTML et métriques Prometheus OpenMetrics
- [ ] Déclenchement automatique d'un flow de réentraînement en cas de seuil dépassé, avec contrôle qualité avant promotion

## Bonus (1 à 2 pts selon guide)
- [ ] Démo Streamlit / Gradio ou monitoring Grafana

## Attention spécifique vision
Le choix des features et des groupes de référence pour KS/Chi²/PSI doit être justifié et accepté par l'enseignant. Un drift d'images n'est pas automatiquement capturé par ces tests.
