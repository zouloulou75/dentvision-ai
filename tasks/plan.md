# Plan de fin de projet — DentVision AI

État au 28/12/2026, après la fusion des PR n°9 à n°18 (commit `acd2fbb`).
Le détail de chaque tâche (critères d'acceptation, vérification) est dans [todo.md](todo.md).

## Où on en est

Presque tout le barème `docs/05-MLOPS-CHECKLIST.md` est implémenté : DVC, MLflow, API
(`/predict`, `/predict/batch`, `/detect`), Docker non-root avec healthcheck, CI (224 tests,
couverture 98 %), Prefect (retries, work pool, CRON), Blue/Green avec retour arrière,
dérive KS/Chi²/PSI, Prometheus et Grafana.

Il reste quatre types de travail :

1. **Un manque technique noté** : le rapport CML sur les PR (bloc CI/CD, 4 pts).
2. **Des décisions humaines** qui bloquent la promotion des champions et l'évaluation finale.
3. **L'évaluation finale** sur la validation officielle, à faire une seule fois.
4. **La documentation et la soutenance** : checklist, démo de 5 minutes, présentation.

## Ordre et dépendances

```
T1 Décisions enseignant ──┬── T3 Champion tabulaire ──┐
                          └── T4 Champion YOLO ───────┼── T5 Évaluation finale ── T8 Présentation
T2 Rapport CML ───────────────────────────────────────┤
T6 Docs à jour (maintenant, puis cases finales) ──────┘
T7 Répétition de la démo (dès T2 et T3 faits)
(option) T10 Améliorer YOLO : uniquement AVANT T5
```

T1, T2 et T6 peuvent démarrer tout de suite, en parallèle.

## Liste des tâches

### Phase 0 — Décisions (bloquant)
- [ ] T1 : Faire valider par l'enseignant D020, l'objectif YOLO, les variables de dérive et D019

### Phase 1 — Combler les manques (en parallèle de T1)
- [ ] T2 : Rapport CML en commentaire de chaque PR (codé le 28/12, à confirmer sur une PR)
- [ ] T6 : Mettre à jour `docs/05`, `docs/09` et `docs/03` (`docs/05` et `docs/09` faits le 28/12 ; `docs/03` attend les dates)

### Checkpoint A
- [ ] CI verte et commentaire CML visible sur une PR de test
- [ ] Les réponses de l'enseignant sont consignées dans `docs/08` avec la date

### Phase 2 — Modèles retenus et évaluation finale
- [x] T3 : Promouvoir le champion tabulaire (après T1)
- [x] T4 : Champion YOLO ou limite documentée (après T1)
- [ ] (option) T10 : Améliorations YOLO, à décider avant T5
- [x] T5 : Évaluation unique sur la validation officielle (46 radiographies, 182 annotations)

### Checkpoint B
- [x] Alias `champion` visibles dans DagsHub (ou absence justifiée pour YOLO)
- [ ] Résultats de validation enregistrés, avec le commit et le run MLflow du modèle évalué

### Phase 3 — Soutenance
- [ ] T7 : Répéter la démo de 5 minutes de bout en bout
- [ ] T8 : Mettre la présentation à jour avec les résultats finaux

### Checkpoint C (veille de la soutenance)
- [ ] Démo chronométrée sous 5 minutes, avec captures de secours
- [ ] Toutes les cases de `docs/05` cochées avec un lien vers la preuve

## Responsable

Alaa réalise toutes les tâches restantes.

## Risques

| Risque | Impact | Parade |
|---|---|---|
| L'enseignant ne répond pas à temps | Moyen | Présenter D020 comme « proposition » ; aucune promotion sans accord (D013) |
| Évaluation finale relancée ou modèle retouché après | Élevé (fuite) | Figer le modèle avant T5, noter commit et run, une seule exécution |
| Démo dépendante d'Internet (DagsHub) | Moyen | `dvc pull` des modèles la veille, captures d'écran de secours |
| Image Docker d'environ 3 Go longue à construire | Faible | Construire la veille ; la commande Prefect de `docs/09` est écrite pour Windows, à adapter sous Linux |
| Dépôt public sans licence | Moyen | Décision du propriétaire du dépôt (D014 encore ouverte) |

## Questions ouvertes

- Quelles sont les dates réelles de la soutenance (le guide dit S7/8) ?
- L'enseignant veut-il aussi une évaluation du modèle tabulaire sur la validation officielle ?
  Le code actuel ne la prévoit pas (`compare_tabular.py` n'utilise que Train et Dev).
- Quelle licence pour le dépôt ? Décision à prendre par Alaa.
