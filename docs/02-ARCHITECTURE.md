# 02 — Architecture cible

```mermaid
flowchart TD
  A[Dataset validé / DENTEX candidat] --> B[DVC ingest et validation]
  B --> C[Prétraitement et splits]
  C --> D[Prefect flow entraînement]
  D --> E[MLflow Tracking et Registry]
  E --> F[Validation / promotion]
  F --> G[API FastAPI en Docker]
  G --> H[Interface démo]
  G --> I[Prometheus / dashboard]
  B --> J[Statistiques de référence]
  I --> K[KS / Chi2 / PSI sur features pertinentes]
  J --> K
  K --> L{Dérive critique ?}
  L -->|Oui| M[Déclenchement du flow / garde-fous]
  M --> D
  N[GitHub Actions / Pytest / CML] --> G
  F --> O[Blue-Green ou Canary + rollback]
  O --> G
```

## Frontières
- `src/data/` : validation, ingestion, versioning.
- `src/models/` : entraînement, évaluation, export.
- `src/api/` : API FastAPI et schémas Pydantic.
- `src/monitoring/` : features de dérive et métriques.
- `flows/` : orchestration Prefect.
- `tests/` : tests unitaires, schémas, intégration.
- `infra/` : Docker, déploiement et monitoring.

## Sécurité et éthique
- Images publiques autorisées seulement ; aucune donnée patient privée dans Git ou logs.
- Aucune réponse de diagnostic définitif ; scores présentés comme estimations du modèle.
- Pas de promotion d'un modèle sans vérification des métriques et possibilité de rollback.

## Architecture à deux volets (validation du sujet confirmée)
```mermaid
flowchart TD
  A[DENTEX radiographies et annotations] --> B[Audit qualité et licences]
  B --> C[Splits sans fuite par patient ou image]
  C --> D[Volet vision : détection des anomalies]
  C --> E[Volet tabulaire : caractéristiques justifiées]
  E --> F[Classifieur tabulaire et KS / Chi2 / PSI]
  D --> G[MLflow + DVC + Prefect]
  F --> G
  G --> H[FastAPI / Docker / Blue-Green]
  H --> I[Dashboard / Prometheus]
```
Les variables tabulaires et les cibles doivent être définies après audit. Ne jamais utiliser des prédictions de modèle comme vérités terrain sans justification, ni faire fuiter la cible dans les features.

## Couche données implémentée (Mission 1)
```mermaid
flowchart LR
  Z1[validation_data.zip] --> A[src/data/audit_dentex.py]
  J[validation_triple.json] --> A
  Z2[test_data.zip] --> A
  A --> R[reports/dentex_audit.json + .md]
  Z1 & J & Z2 --> V[src/data/visualize_annotations.py]
  V --> F[reports/figures/*_annotated.png]
```
- **Entrées** : archives d'origine dans `data/raw/dentex/`, lues sans extraction (répertoire central du ZIP, 24 premiers octets de chaque PNG).
- **Lecteurs partagés** (`audit_dentex.py`) : `coco_shapes` pour la validation (COCO à 3 niveaux, dent FDI = nom du quadrant + nom du numéro de dent) et `labelme_shapes` pour le test (`<code>-<nom>-<FDI>`). Les deux renvoient `{label, tooth, points}`, réutilisé par la visualisation et, plus tard, par la conversion vers le format du détecteur.
- **Contrôles** : formats détectés, fichiers manquants, doublons, artefacts (`.ipynb_checkpoints`), annotations orphelines, boîtes et polygones hors image, tailles JSON ≠ PNG, étiquettes mal formées, plusieurs étiquettes sur une dent.
- **Tests** : `tests/conftest.py` construit des archives synthétiques avec défauts volontaires ; aucune donnée réelle en CI.
- **Mission 2A** : `src/data/build_inventory.py` (inventaire par image, statistiques par étiquette, graphique) et `src/data/convert_to_yolo.py` (COCO à 3 niveaux → étiquettes YOLO des 4 classes vérifiées, manifeste de traçabilité, rapport de rejets) réutilisent les mêmes lecteurs ; sorties dans `reports/` et `data/processed/`, hors Git.

## Architecture hybride (Mission 3A)
```mermaid
flowchart LR
  subgraph Local[Machine locale — CPU, sans GPU]
    A[Audit / conversion / split] --> B[Matérialisation YOLO]
    A --> T[Faisabilité tabulaire]
    B --> P[Paquet distant + revue de licence]
  end
  subgraph GPU[GPU distant — Colab / Kaggle / serveur]
    P --> N[Notebook : check_environment]
    N --> TR[train_yolo --resume]
    TR --> EV[evaluate_yolo dev]
    TR --> ML[(MLflow : runs + registry)]
  end
  ML --> R{Promotion humaine}
  R -->|champion| API[FastAPI / Docker]
```
- **Local** : préparation et validation des données, tests CPU légers, ML tabulaire.
- **Distant** : entraînement intensif, avec checkpoints sur stockage persistant.
- **MLflow** : alias `candidate` à l'enregistrement ; `champion` seulement après approbation humaine et objectifs atteints ; aucun passage automatique en production.
- **DVC** : `dvc.yaml` décrit Audit → Conversion → Split → Matérialisation → Entraînement → Évaluation ; les archives DENTEX sont des dépendances, jamais copiées dans le cache ; aucun remote configuré.
