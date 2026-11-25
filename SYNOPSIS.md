# FICHE DE CADRAGE DU PROJET MLOPS — 2026/2027


## 1. Informations équipe
- **Titre** : DentVision AI — Plateforme MLOps d'aide à la détection d'anomalies dentaires
- **Équipe** : Molka Cherni ; Alaa Eddine Zamouri ; Sarra Touati
- **GitHub** : https://github.com/zouloulou75/dentvision-ai.git
- **Enseignant** : Haythem Ghazouani


## 2. Problématique métier et cas d'usage
Les radiographies dentaires peuvent contenir des anomalies difficiles à localiser. Le projet vise un **outil expérimental d'aide à la revue d'images**, sans décision clinique autonome.
- **Décision** : signaler des zones suspectes à un professionnel, qui reste responsable de l'interprétation.
- **KPI provisoires** : mAP, rappel par catégorie, faux positifs par image, latence d'inférence. Les seuils cibles seront définis après baseline.

## 3. Formulation ML et dataset
- **Deux volets** : détection sur images et modélisation tabulaire (sous réserve de cibles et caractéristiques fiables).
- **Tâche vision** : détection d'objets (localisation + classe), à faire valider car le guide mentionne classification/régression.
- **Cible vision** : 4 classes de diagnostic DENTEX (Impacted, Caries, Deep Caries, Periapical Lesion), localisées par dent (numérotation FDI = quadrant + numéro de dent).
- **Données auditées** (`python -m src.data.audit_dentex`) :
  - validation : 50 radiographies, 182 annotations, format COCO à 3 niveaux (quadrant / dent / diagnostic) ;
  - test : 250 radiographies, 1 600 polygones LabelMe avec 8 étiquettes en turc — aucune n'a d'équivalent vérifié (`docs/10-DATASET-TAXONOMY.md`) ; aucune évaluation croisée sans validation experte ;
  - entraînement : 705 radiographies, 3 529 annotations, mêmes 4 classes ; seul ensemble utilisé pour entraîner (1 image identique au test exclue).
- **Préparation** : conversion COCO → YOLO des 4 classes vérifiées, déterministe et testée (entraînement : 3 521 annotations sur 677 images ; validation : 182/182, vérification uniquement) ; inventaire par image et statistiques par étiquette.
- **Volet tabulaire** : 3 529 annotations d'entraînement et 182 de validation partagent la taxonomie à 4 classes (≥ 2 000 lignes), avec ≥ 5 caractéristiques numériques et 2 catégorielles ; lignes non indépendantes (plusieurs par image, pas d'identifiant patient) : recevabilité à faire valider par l'enseignant.
- **Source** : https://zenodo.org/records/7812323 — licence et citation à confirmer.



## 4. Architecture MLOps prévisionnelle
- **DVC** : données et pipelines versionnés, remote sur serveur du groupe.
- **MLflow** : suivi des essais, métriques, artefacts et Model Registry.
- **FastAPI** : `/health`, `/predict` et endpoint batch avec validation Pydantic.
- **Docker** : build multi-stage, image non-root, healthcheck.
- **CI/CD** : GitHub Actions, black, flake8, Pytest (>75 % de couverture), rapport CML sur PR.
- **Prefect 3.x** : flows/tasks, retries, work pool, scheduling CRON.
- **Déploiement** : Blue/Green ou Canary avec rollback.
- **Monitoring** : rapport HTML, Prometheus OpenMetrics, suivi qualité et dérive.

## 5. Scénario de dérive simulée
- **Vision** : variation de luminosité, contraste, résolution, appareil/source d'acquisition (si métadonnées disponibles).
- **Statistiques imposées** : KS sur features numériques, Chi² sur features catégorielles, PSI sur distributions définies ; ne pas inventer de métadonnées absentes.
- **Alerte** : définir seuils justifiés et proportion de variables dérivantes ; le guide mentionne une dérive critique ≥30 %.
- **Réentraînement** : déclenchement contrôlé avec validation du modèle candidat avant promotion ; documenter le déclenchement automatique exigé au barème.

