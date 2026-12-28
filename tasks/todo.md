# Tâches restantes — DentVision AI

Vue d'ensemble, ordre et risques : [plan.md](plan.md). Cocher une case seulement avec une preuve
(lien de PR, capture, fichier de résultats).

---

## T1 : Décisions de l'enseignant

**Description.** Obtenir en une seule réunion ou un seul message les validations qui bloquent la suite.
Pour l'objectif YOLO, s'appuyer sur la référence publiée : la meilleure méthode du challenge DENTEX
(MICCAI 2023) obtient un AP50 de 0,602 sur la tâche diagnostic, alors que notre objectif est de 0,80
et que notre meilleur modèle (yolo11s, 1024 px) atteint 0,474 sur Dev.

**Critères d'acceptation.**
- [x] D020 (seuils du champion tabulaire : macro-F1 ≥ 0,50, rappel périapical ≥ 0,70) acceptée ou modifiée
- [x] Objectif YOLO tranché : seuil recalibré, choisi par l'équipe (D022)
- [x] Variables et seuils de dérive (`docs/09`, section dérive) acceptés, comme l'exige `docs/05`
- [x] D019 (approche tabulaire B) acceptée
- [ ] Dates du rapport et de la soutenance connues

**Vérification.** Chaque réponse est consignée dans `docs/08-RISQUES-DECISIONS.md`, avec la date et la mention « validé par l'enseignant ».
**Dépendances.** Aucune. **Fichiers.** `docs/08-RISQUES-DECISIONS.md`. **Taille.** XS.

---

## T2 : Rapport CML sur les PR

**Description.** Seul manque technique du barème (bloc CI/CD, 4 pts). Ajouter à la CI un job qui publie
en commentaire de chaque PR le résultat des tests, la couverture et les métriques Dev des modèles servis. Aucune donnée DENTEX ni aucun secret
dans le rapport : le jeton GitHub fourni par Actions suffit.

**Critères d'acceptation.**
- [ ] Chaque PR reçoit un commentaire CML automatique (tests réussis/échoués, couverture totale)
- [ ] Le commentaire est mis à jour, sans s'accumuler, quand on pousse un nouveau commit
- [ ] La CI actuelle (black, flake8, pytest, couverture ≥ 75 %) reste inchangée et verte

**Vérification.** Ouvrir une PR de test et voir le commentaire apparaître.
**Dépendances.** Aucune. **Fichiers.** `.github/workflows/ci.yml` (droit `pull-requests: write`). **Taille.** S.

---

## T3 : Promotion du champion tabulaire

**Description.** Une fois D020 validée, appliquer la règle déjà codée par Molka. La commande se lance avec
MLflow pointé sur DagsHub : c'est donc le titulaire du jeton qui l'exécute, sur sa machine.

**Critères d'acceptation.**
- [x] `python -m src.models.champion check` affiche que les seuils sont atteints
- [x] `python -m src.models.champion promote --approved-by "Prénom Nom"` a été exécuté
- [x] `dentvision-tabular` porte l'alias `champion` dans DagsHub, onglet *Models*

**Vérification.** Capture de l'onglet *Models* ; nom de l'approbateur et date consignés dans `docs/08`.
**Dépendances.** T1. **Fichiers.** `docs/08-RISQUES-DECISIONS.md`, `docs/09-IMPLEMENTATION.md`. **Taille.** XS.

---

## T4 : Champion YOLO, ou limite documentée

**Description.** Suivre la décision de T1.
- **Objectif recalibré accepté** : étendre la règle de `src/models/champion.py` au registre
  `dentvision-yolo-detector`, puis promouvoir la version 5 (yolo11s, 1024 px, la moins confuse entre classes).
- **Objectif de 0,80 maintenu** : ne pas promouvoir, et expliquer pourquoi dans `docs/09` avec la référence DENTEX.

**Critères d'acceptation.**
- [x] Soit l'alias `champion` est posé sur la version YOLO retenue, via la même règle (approbateur nommé, D013)
- [ ] Soit l'absence de champion YOLO est justifiée dans `docs/09`
- [x] Les tests existants passent ; une règle YOLO nouvelle a son test

**Vérification.** `pytest` vert ; DagsHub, onglet *Models*.
**Dépendances.** T1. **Fichiers.** `src/models/champion.py`, `configs/`, `tests/`, `docs/09`. **Taille.** S à M.

---

## T5 : Évaluation unique sur la validation officielle

**Description.** Mesurer le modèle retenu sur la validation officielle (46 radiographies, 182 annotations).
Elle utilise les mêmes 4 classes que l'entraînement (`docs/10`, ligne 18), donc aucune correspondance de
taxonomie n'est à valider. Le protocole (`docs/04`) impose **une seule exécution, en fin de projet** :
plus aucune retouche du modèle ensuite. À lancer sur Kaggle ou Colab (Ultralytics n'est pas installé en local).

**Critères d'acceptation.**
- [x] Le modèle est figé avant l'exécution : run MLflow `fc0e8bbf`, version 5 de `dentvision-yolo-detector`
- [x] `python -m src.models.evaluate_yolo --weights <best.pt> --partition benchmark --experiment <nom>` exécuté une fois
- [x] Le JSON de résultats est conservé et les chiffres sont reportés dans `docs/09`, sans formulation clinique

**Vérification.** Les métriques du JSON correspondent exactement à celles reportées dans `docs/09`.
**Dépendances.** T4 (et T10 si on la fait). **Fichiers.** `docs/09-IMPLEMENTATION.md`. **Taille.** S.

---

## T6 : Documentation à jour

**Description.** L'enseignant peut consulter le dépôt à tout moment. Or la checklist du barème est
entièrement décochée, et `docs/09` dit encore qu'aucun pipeline DVC/MLflow/Prefect ne fonctionne.

**Critères d'acceptation.**
- [ ] `docs/05` : chaque case faite est cochée avec un lien vers la preuve (fichier, PR, capture)
- [ ] `docs/09` : « Statut honnete » réécrit selon l'état réel ; « Priorites suivantes » renvoie à `tasks/plan.md`
- [ ] `docs/03` : dates réelles ajoutées dès que T1 les donne

**Vérification.** Relecture ; CI verte.
**Dépendances.** Aucune pour démarrer ; cases finales après T2 à T5. **Fichiers.** `docs/03`, `docs/05`, `docs/09`. **Taille.** S.

---

## Checkpoint A
- [ ] CI verte et commentaire CML visible sur une PR
- [ ] Décisions de T1 consignées dans `docs/08`

## Checkpoint B
- [x] Champions posés ou absence justifiée
- [x] Évaluation finale faite une seule fois, résultats reportés

---

## T7 : Répétition de la démo de 5 minutes

**Description.** Dérouler le scénario de `docs/03-ROADMAP.md` sur une machine Linux avec Docker :
appel de l'API, version du modèle dans MLflow, injection d'une dérive documentée, Grafana et déclenchement
Prefect, bascule Blue/Green puis retour arrière.

**Critères d'acceptation.**
- [ ] Le scénario passe de bout en bout, chronométré sous 5 minutes
- [x] Un script de démo ([docs/15](../docs/15-DEMO.md)) est écrit, commandes Linux comprises (celle du worker Prefect de `docs/09` est pour Windows)
- [ ] Des captures de secours existent pour chaque étape qui dépend d'Internet

**Vérification.** Une répétition complète, chronométrée.
**Dépendances.** T2, T3. **Fichiers.** un script de démo dans `docs/`. **Taille.** M.

---

## T8 : Présentation finale

**Description.** 10 diapositives dans `presentation/v5/` (hors Git, car elles contiennent des radiographies), à partir
du template V4. Le résultat de la validation officielle s'ajoute seul quand
`reports/evaluation_benchmark_yolo11s-1024.json` existe : relancer `node presentation/v5/build_deck.js`.

**Critères d'acceptation.**
- [x] Tous les chiffres viennent des fichiers de résultats
- [x] Le PDF et le PPTX sont générés depuis la même source
- [x] Résultat de T5 affiché

**Dépendances.** T5. **Taille.** M.

---

## Checkpoint C (veille de la soutenance)
- [ ] Démo répétée, captures de secours prêtes
- [ ] Toutes les cases de `docs/05` cochées avec preuve

---

## T10 (option) : Améliorer YOLO

**Description.** Seulement s'il reste du temps, et **avant** T5. Pistes, de la moins chère à la plus chère :
seuil de confiance orienté vers le rappel, évaluation sans distinction de classe, rééquilibrage des lésions
périapicales, entraînement final sur Train + Dev.

**Critères d'acceptation.**
- [ ] Toute amélioration est mesurée sur Dev, avec le même protocole que les 5 expériences existantes
- [ ] Décision « on garde ou non » prise avant de lancer T5

**Dépendances.** T1. **Taille.** M à L.
