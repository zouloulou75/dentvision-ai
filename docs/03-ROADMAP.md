# 03 — Roadmap 6 semaines (3 étudiants)

| Semaine | Résultat démontrable | Critère de sortie |
|---|---|---|
| 1 | Validation sujet, audit licence/dataset, dépôt et SYNOPSIS | Accord enseignant ou plan B acté |
| 2 | Dataset inventorié, splits, baseline et DVC remote | Pipeline reproductible, pas de fuite entre splits |
| 3 | Deux expériences MLflow et Registry | Métriques comparables, modèle candidat documenté |
| 4 | API FastAPI, tests, Docker non-root, CI + CML | `/health`, `/predict`, tests et CI fonctionnels |
| 5 | Prefect 3.x, scheduling, Blue/Green ou Canary | Déploiement démontré avec rollback |
| 6 | Drift KS/Chi²/PSI, Prometheus, dashboard, démo | Scénario de drift et réentraînement reproductibles |

**Calendrier officiel** : le guide prévoit Jalon 1 fin S2, Jalon 2 fin S4, Jalon 3 fin S5, Jalon 4 fin S6, puis rapport et soutenance S7/8. Adapter le tableau aux dates réelles communiquées.

## Démo finale (5 minutes)
1. Afficher un exemple public et appeler l'API.
2. Montrer la version du modèle dans MLflow.
3. Injecter une dérive documentée et afficher les tests.
4. Montrer le dashboard et le déclenchement Prefect.
5. Montrer le déploiement Blue/Green et retour arrière.
