# DentVision AI

**Plateforme intelligente d'aide à l'analyse des radiographies dentaires panoramiques, par Deep Learning et MLOps.**

Projet académique du module MLOps, TEK-UP 2026. Encadrant : Haythem Ghazouani.

> **Avertissement** : DentVision AI est un prototype académique d'aide à la lecture, **pas un dispositif médical**. Il ne doit pas servir à diagnostiquer des patients.

---

## Le projet

La radiographie panoramique montre toute la dentition sur une seule image, mais sa lecture est longue et délicate : lésions petites, contrastes faibles, structures superposées.

**Problématique :** comment automatiser la détection des anomalies dentaires tout en garantissant la fiabilité, la traçabilité et l'évolution des modèles de Machine Learning ?

DentVision AI combine :

| Volet | Rôle |
|---|---|
| **Computer Vision** | YOLO11 détecte et localise 4 anomalies : carie, carie profonde, lésion périapicale, dent incluse |
| **Machine Learning tabulaire** | second avis sur une dent sélectionnée, à partir de mesures de sa région |
| **Plateforme web** | radiographie annotée, dentition 3D interactive (numérotation FDI), rapport |
| **MLOps** | versionnage des données, suivi des expériences, API, conteneurs, CI/CD, monitoring de la dérive |

## État d'avancement

| Statut | Composants |
|---|---|
| **Réalisé** | audit du dataset DENTEX ; nettoyage ; conversion des annotations au format YOLO ; partitionnement Train / Dev sans fuite ; table tabulaire (3 521 lignes) ; ML tabulaire comparé (régression logistique, Random Forest) et servi par l'API comme modèle candidat ; YOLO11 n / s / m entraînés, suivis dans MLflow (DagsHub) et servis par `/detect` ; image Docker de l'API avec YOLO (CPU), testée en local ; monitoring de l'API (Prometheus et Grafana), testé en local ; détection de dérive des données (KS, Chi², PSI) avec rapport HTML ; réentraînement du modèle tabulaire par Prefect en cas de dérive, avec contrôle qualité, testé en local ; déploiement Blue/Green du modèle tabulaire avec retour arrière, testé en local ; prédictions par lot ; numérotation automatique des dents (YOLO11s, 32 classes FDI) ; site web : accueil, présentation du projet et espace dentiste (radiographie annotée, second avis, dentition 3D générique, synthèse imprimable) ; mise en ligne sur un serveur, automatique à chaque fusion dans `main`, avec retour arrière ; champions tabulaire et YOLO dans MLflow, promus après approbation humaine ; tests automatisés et CI GitHub Actions, avec rapport CML sur les pull requests ; pipeline DVC des données, partagé sur DagsHub |

**Aucun modèle n'est validé cliniquement** : les modèles servis sont des candidats, pour la recherche uniquement. Ils ne sont pas dans Git : l'équipe les récupère avec `dvc pull` ([commandes](#obtenir-les-données)). Sans eux, `/predict` et `/detect` renvoient volontairement HTTP 503 plutôt qu'un faux résultat.

## Architecture cible

```mermaid
flowchart LR
    D[DENTEX<br/>radiographies annotées] --> V[DVC<br/>versionnage des données]
    V --> Y[YOLO11<br/>détection]
    V --> S[Scikit-learn<br/>classification tabulaire]
    Y --> M[MLflow<br/>suivi + registre]
    S --> M
    M --> A[FastAPI<br/>API de prédiction]
    A --> W[Plateforme web<br/>radiographie + 3D]
    G[GitHub Actions<br/>CI/CD] --> K[Docker] --> A
    A --> P[Prometheus + Grafana]
    A --> E[KS, Chi², PSI<br/>dérive]
    E -. réentraînement contrôlé<br/>validation humaine .-> O[Prefect<br/>orchestration]
    O -.-> Y
    O -.-> S
```

Un modèle ne passe de « candidate » à « champion » qu'après une validation humaine. Il est ensuite déployé en Blue/Green.

## Données : DENTEX

| | Radiographies | Annotations | Usage |
|---|---|---|---|
| Entraînement (`quadrant-enumeration-disease`) | 705 → **677 retenues** | **3 521** | Train **537** / Dev **140** (stratification multilabel, seed 42) |
| Validation officielle | 50 | 182 | évaluation finale uniquement |
| Test officiel | 250 | 1 600 polygones (taxonomie différente) | benchmark, jamais pour l'entraînement |

**Classes :**

| Classe | Annotations | Part |
|---|---|---|
| Caries | 2 184 | 62,0 % |
| Impacted | 604 | 17,2 % |
| Deep Caries | 575 | 16,3 % |
| Periapical Lesion | 158 | 4,5 % |

**Exclusions :**
- 27 radiographies sans annotation, qu'on ne suppose pas saines ;
- 1 radiographie identique à une image du test.

### Obtenir les données
Aucune radiographie n'est dans Git. DENTEX est sous licence **CC BY-NC-SA 4.0** (usage non commercial, attribution) : le stockage DVC sur DagsHub doit rester réservé à l'équipe.

**Option 1 — avec DVC (recommandée pour l'équipe).** Les données préparées sont versionnées par DVC sur DagsHub : on récupère seulement ce dont on a besoin.

```bash
pip install -e '.[mlops]'
dvc remote modify origin --local user <identifiant DagsHub>     # écrit dans .dvc/config.local, jamais commité
dvc remote modify origin --local password <jeton DagsHub>
dvc pull materialize          # dataset YOLO complet : 537 Train / 140 Dev (~2,8 Go)
dvc pull materialize_smoke    # sous-ensemble du test technique (~94 Mo)
dvc pull tabular_features     # table du volet tabulaire (~1 Mo, aucune image)
dvc pull models/tabular/model.joblib models/yolo/best.pt models/yolo_teeth/best.pt    # les trois modèles servis par l'API (~38 Mo)
dvc pull models/vae/vae.pt    # facultatif : alerte « radiographie inhabituelle » (~8 Mo)
```

**Option 2 — depuis la source officielle**, pour tout régénérer soi-même :

1. Récupérer les archives :
   - `training_data.zip` et `validation_data.zip` sur [Zenodo 7812323](https://zenodo.org/records/7812323) ;
   - `test_data.zip` sur Hugging Face, `ibrahimhamamci/DENTEX`.
2. Vérifier l'empreinte MD5 de chaque archive par rapport à celle affichée par la source (voir [docs/14](docs/14-LICENCES.md)).
3. Placer les fichiers ainsi, **sans les extraire** : le code lit les images directement dans les archives.

```text
data/raw/dentex/
├── training_data.zip                         # 10,9 Go
├── train_quadrant_enumeration_disease.json   # extrait de training_data.zip
├── validation_data.zip                       # 150 Mo
├── validation_triple.json
└── test_data.zip                             # 765 Mo (benchmark)
```

Les données dérivées sont reproductibles à l'identique : labels YOLO, partitions dans `data/splits/`, table tabulaire. `dvc repro` relance les étapes de `dvc.yaml` dont une dépendance a changé, puis `dvc push` envoie les résultats sur DagsHub.

## Installation

Il faut Python 3.11 ou plus récent.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,serving]'
```

| Profil | Contenu |
|---|---|
| `dev` | pytest, couverture, black, flake8 |
| `serving` | FastAPI, uvicorn |
| `smoke-cpu` | PyTorch CPU + Ultralytics + MLflow, pour le test technique ; version verrouillée : `requirements/smoke-cpu.lock.txt` |
| `cv-gpu` | Ultralytics, avec PyTorch CUDA fourni par la machine GPU |
| `mlops` | MLflow, DVC |
| `orchestration` | Prefect |

## Utilisation

```bash
# Données
python -m src.data.audit_dentex                 # audit des archives (lecture sans extraction)
python -m src.data.convert_to_yolo \
  --annotations data/raw/dentex/train_quadrant_enumeration_disease.json \
  --images-zip data/raw/dentex/training_data.zip \
  --images-prefix training_data/quadrant-enumeration-disease/xrays/ \
  --exclude-identical-to data/raw/dentex/validation_data.zip \
  --exclude-identical-to data/raw/dentex/test_data.zip \
  --output data/processed/yolo_train
python -m src.data.split_dataset                # partitions Train / Dev + contrôle des fuites
python -m src.data.tabular_features             # table tabulaire (une ligne par annotation)

# Computer Vision
python scripts/check_environment.py             # Python, RAM, disque, GPU / CUDA
python -m src.data.materialize_yolo --dry-run   # place disque nécessaire, sans rien écrire
python scripts/run_smoke_test.py                # test technique en dry-run ; --execute pour le lancer
python -m src.models.train_yolo --experiment yolo11n-baseline --mode full
python -m src.models.evaluate_yolo --weights <best.pt> --partition dev

# Machine Learning tabulaire
python -m src.models.compare_tabular --mlflow             # compare et garde le meilleur : models/tabular/model.joblib
python -m src.models.tabular_baseline --dentex --mlflow   # régression logistique seule (remplace ce modèle)

# API
uvicorn src.api.main:app --reload               # site : http://localhost:8000/ ; /predict, /detect, /second-opinion : /docs
docker build -t dentvision-api . && docker run -p 8000:8000 -v "$PWD/models:/app/models:ro" dentvision-api

# API + monitoring (après docker build) : tableau de bord sur http://localhost:3000
docker compose up -d

# Dérive des données : reports/drift/drift.html
python -m src.monitoring.drift                       # partition Dev
python -m src.monitoring.drift --images <dossier>    # nouvelles radiographies

# Réentraînement en cas de dérive (Prefect, environnement séparé : docs/09)
python -m flows.retraining --images <dossier>

# Déploiement Blue/Green (après docker compose up -d) : docs/09
python -m src.deployment.blue_green status

# Mise en ligne sur un serveur (HTTPS) : docs/16
infra/server/deploy.sh <nom de domaine>
```

Configurations : `configs/dataset.yaml`, `configs/yolo_baseline.yaml` (augmentations réalistes uniquement : aucun retournement, mosaic ni mixup) et `configs/yolo_experiments.yaml`. Les étapes DVC sont décrites dans `dvc.yaml`.

## Qualité

```bash
pytest                                     # 9 tests d'intégration à part (-m integration)
pytest --cov=src                           # couverture ; 75 % au moins dans la CI
black --check src tests && flake8 src tests --max-line-length=88 --extend-ignore=E203,W503
```

Les tests utilisent des données synthétiques : ils tournent sans aucune radiographie, y compris dans la CI GitHub Actions. Attention, la couverture mesure la qualité du code, pas la performance d'un modèle.

## Structure du dépôt

```text
src/
├── data/      audit, conversion YOLO, partitionnement, détection de doublons, matérialisation, table tabulaire
├── models/    entraînement et évaluation YOLO, suivi MLflow, baseline tabulaire
├── api/       service FastAPI
└── utils/     description de l'environnement (Python, RAM, disque, GPU)
configs/       dataset, YOLO11 baseline et expériences
scripts/       contrôle de l'environnement, test technique, paquet GPU distant, verrouillage des dépendances
notebooks/     entraînement sur GPU distant
tests/         tests unitaires (données synthétiques) et d'intégration
docs/          documentation technique détaillée (01 à 14)
```

## Équipe

| Membre | Rôle |
|---|---|
| Alaa Eddine Zamouri | AI Engineering & Computer Vision |
| Molka Cherni | Data Engineering & MLOps |
| Sarra Touati | AI Engineering & Computer Vision & MLOps|

Les deux volets (Deep Learning et Machine Learning tabulaire) sont menés par les trois membres, chacun sur ses propres expériences, comparées dans un MLflow commun.

## Documentation

[Synopsis](SYNOPSIS.md) ·
[Validation du dataset](docs/01-VALIDATION-DATASET.md) ·
[Architecture](docs/02-ARCHITECTURE.md) ·
[Feuille de route](docs/03-ROADMAP.md) ·
[Protocole ML](docs/04-PROTOCOLE-ML.md) ·
[Checklist MLOps](docs/05-MLOPS-CHECKLIST.md) ·
[Équipe](docs/06-EQUIPE.md) ·
[Démarrage](docs/07-DEMARRAGE.md) ·
[Risques et décisions](docs/08-RISQUES-DECISIONS.md) ·
[Implémentation](docs/09-IMPLEMENTATION.md) ·
[Taxonomies](docs/10-DATASET-TAXONOMY.md) ·
[GPU distant](docs/11-REMOTE-GPU-TRAINING.md) ·
[Volet tabulaire](docs/12-TABULAR-DATASET-FEASIBILITY.md) ·
[Audit technique](docs/13-AUDIT-TECHNIQUE.md) ·
[Licences](docs/14-LICENCES.md) ·
[Démonstration](docs/15-DEMO.md) ·
[Mise en ligne](docs/16-DEPLOIEMENT.md)

## Licences et citation

- **Code :** [AGPL-3.0](LICENSE), © 2026 Alaa Eddine Zamouri, Molka Cherni et Sarra Touati. Cette licence ne couvre ni les données DENTEX, ni les photos de l'équipe (`src/api/web/equipe/`), à ne pas réutiliser.
- **Données :** DENTEX, CC BY-NC-SA 4.0, usage non commercial avec attribution.
- **Ultralytics YOLO11 :** AGPL-3.0. C'est la raison du choix ci-dessus : le service est public, et chaque page donne le lien vers le code source (voir [docs/14](docs/14-LICENCES.md)).

Si vous utilisez DENTEX, citez les auteurs :
- Hamamci et al., *DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays*, arXiv:2305.19112, 2023.
- Hamamci et al., *Diffusion-Based Hierarchical Multi-Label Object Detection to Analyze Panoramic Dental X-rays*, MICCAI 2023.
