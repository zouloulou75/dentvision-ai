# 13 — Audit technique avant la Mission 3A (24/11/2026)

> Mesures prises sur la machine locale le 24/11/2026, sans rien installer ni modifier. Les tailles « installées » sont des estimations ; les autres chiffres sont mesurés.

## 1. Dépôt
- **Code existant réutilisable** :
  - `src/data/audit_dentex.py` : lecteurs ZIP sans extraction, `png_fingerprints`, `identical_images`, constantes `TRAIN_*` ;
  - `src/data/convert_to_yolo.py` : `--images-prefix`, `--exclude-identical-to` ;
  - `src/data/build_inventory.py`, `src/data/visualize_annotations.py`, `src/models/tabular_baseline.py`, `src/api/main.py`.
- **Tests** : 73 tests, couverture 98,6 %, black et flake8 propres.
- **Absents** : `configs/`, `notebooks/`, `scripts/`, `src/models/train_yolo.py`, `src/data/split_dataset.py`.
- **Git** : **aucun dépôt local** (`.git` absent) et dépôt GitHub distant vide. Conséquence : la « version Git locale » demandée pour MLflow sera indisponible tant que Git n'est pas initialisé (décision de l'équipe).

## 2. Environnement mesuré
| Élément | Valeur |
|---|---|
| CPU | Intel Core i5-1335U, 12 threads |
| RAM | 38 Gio, 25 Gio disponibles |
| GPU | Intel Iris Xe uniquement ; pas de GPU NVIDIA, `nvidia-smi` absent : **CUDA indisponible** |
| Python 3.14.4 | Linuxbrew ; interpréteur du `.venv` actuel |
| Python 3.13.16 | `/usr/bin/python3.13` |
| Python 3.12.3 | `/usr/bin/python3.12` (Python système, non modifié) |
| Python 3.11 | **absent** |
| `.venv` actuel | 436 Mo : fastapi, numpy 2.5.5, pandas 3.1.1, pillow 13, scikit-learn 1.9.1, outils de test. **Pas** de torch, ultralytics, mlflow, dvc ni prefect |

## 3. Compatibilité des dépendances prévues
Résolution réelle par `pip install --dry-run` (rien installé) dans des environnements jetables, avec l'index CPU de PyTorch :

| Paquet | Python 3.12 | Python 3.13 | Python 3.14 |
|---|---|---|---|
| torch | 2.15.0+cpu | 2.15.0+cpu | 2.15.0+cpu |
| torchvision | 0.29.2+cpu | 0.29.2+cpu | 0.29.2+cpu |
| ultralytics | 8.4.218 | 8.4.218 | 8.4.218 |
| mlflow | 3.18.0 | 3.18.0 | 3.18.0 |
| dvc | 3.67.1 | 3.67.1 | 3.67.1 |
| prefect | 3.9.4 | 3.9.4 | 3.9.4 |
| Paquets à installer | 223 | 221 | 221 |

- Seul paquet « nvidia » résolu : `nvidia-ml-py` (simple interface de requête GPU, sans CUDA).
- Téléchargement mesuré pour Python 3.12 : **≈ 590 Mo** (torch 210 Mo, opencv 79 Mo, pyarrow 55 Mo, polars 54 Mo, scipy 35 Mo).
- **Recommandation** : environnement ML en **Python 3.12**, créé par `python3.12 -m venv` (le Python système n'est pas modifié). Toute la pile se résout et 3.12 est la version courante des notebooks hébergés ; `scripts/check_environment.py` la vérifiera sur place.
- **Python 3.11** : pas nécessaire. À garder en solution de repli seulement si un environnement distant l'impose ; la CI et le Dockerfile utilisent aujourd'hui 3.11.
- En local, installer torch depuis l'index CPU pour éviter les roues CUDA ; sur GPU distant, utiliser le torch préinstallé.

## 4. Disque
**Mesuré : 9,7 Go libres sur 233 Go (96 % utilisés).**

| Élément | Taille | Remarque |
|---|---|---|
| `data/raw/dentex/` | 12 Go apparents | **liens physiques** partagés avec `~/Téléchargements` : supprimer une seule des deux copies ne libère **rien** |
| `src/data/raw/` | 1,2 Go | copie extraite en double des ZIP, régénérable : libérable |
| `.venv` (Python 3.14) | 436 Mo | libérable s'il est remplacé par l'environnement 3.12 |

### Besoins de stockage estimés pour la Mission 3A
| Poste | Local | Remarque |
|---|---|---|
| Environnement ML CPU (Python 3.12) | ≈ 0,6 Go téléchargé, ≈ 2 à 2,5 Go installé (estimation) | `--no-cache-dir` pour ne pas doubler le téléchargement |
| Hachage perceptuel | ≈ 0 | lecture en flux depuis les ZIP, une image en mémoire à la fois |
| Manifestes et rapports de partition | < 5 Mo | |
| Sous-ensemble du smoke test | ≈ 0,1 Go | ≈ 24 radiographies de 4 Mo |
| Paquet pour le GPU distant (677 PNG + étiquettes + manifestes) | ≈ 2,8 Go, temporaire | à supprimer après l'envoi ; PNG déjà compressés |
| MLflow local et poids du smoke test | < 0,1 Go | yolo11n ≈ 6 Mo par checkpoint |
| **Pic total** | **≈ 5,5 Go** | sur 9,7 Go libres : faisable, marge ≈ 4 Go |

Recommandations : supprimer `src/data/raw/` (1,2 Go) ; ne pas compter sur la suppression des ZIP de `~/Téléchargements` ; construire le paquet distant juste avant l'envoi puis le supprimer.

## 5. Exclusions Git et Docker
Vérifiées avec `git check-ignore` dans un dépôt de test :
- **Déjà ignorés** : `data/processed/`, `runs/`, `*.pt` (poids YOLO), `mlruns/`, `*.zip`, `reports/`, `.ipynb_checkpoints/`.
- **À ajouter** : `mlflow.db` (base SQLite de suivi MLflow, sinon suivie par Git) et `/build/` (dossier de préparation du paquet distant).
- **Suivi volontairement** : `data/splits/` (proposition) — manifestes de quelques centaines de Ko qui rendent la partition reproductible et auditable sans DVC.
- **`.dockerignore`** : n'exclut pas `notebooks/`, `docs/`, `tests/`, `presentation/`, `mlflow.db`, `build/`. Sans effet sur l'image (le Dockerfile ne copie que `src/` et `pyproject.toml`), mais alourdit le contexte de build.

## 6. Points d'attention
- **Quasi-doublons** : un hachage perceptuel (dHash) est réalisable sans extraction, en décodant chaque PNG en mémoire depuis le ZIP (≈ 1 000 images).
- **Stratification multilabel** : aucune bibliothèque dédiée n'est installée. Il faudra soit une implémentation itérative courte en numpy, soit ajouter `iterative-stratification`.
- **Version Git dans MLflow** : indisponible sans `git init`.

## 7. Mesures complémentaires (fin de Mission 3A)
- Dataset YOLO complet à matérialiser (537 + 140 + 46 radiographies) : **2,95 Go** ; sous-ensemble smoke (16 + 8) : **0,09 Go** (`materialize_yolo --dry-run`).
- Paquet distant complet : **2,96 Go** ; smoke : **0,09 Go** (`prepare_remote_training.py`).
- Disque libre en fin de mission : environ 9,3 Go.

## 8. Mission 3B.1 — stockage, profils de dépendances et verrouillage
### Consommation disque expliquée
- 9,6 → 7,0 Go pendant la Mission 3A, puis 7,4 → **4,9 Go** pendant la Mission 3B.1. Fichiers de plus de 10 Mo modifiés sur ces périodes :
  - un **autre projet local**, sans lien avec DentVision : un nouvel arbre de build Next.js d'environ **1,8 Go toutes les 20 à 25 minutes** ;
  - packs Git d'autres projets (≈ 0,4 Go), index GNOME Tracker (≈ 0,38 Go), journaux système (≈ 0,2 Go).
- **Part de DentVision** : ≈ 80 Mo (fichiers temporaires 71 Mo dont 53 Mo d'environnement de validation de la présentation, sorties 1,3 Mo, PyYAML 3 Mo, `.git` 120 Ko). Les environnements jetables de compatibilité ont été supprimés ; leurs rapports JSON (8,6 Mo) restent dans le dossier temporaire.
- **Données redondantes** : `src/data/raw/` (1,2 Go, copie extraite) ; les ZIP de `~/Téléchargements` sont des liens physiques vers `data/raw/dentex/` (12 Go comptés une seule fois).
- **Seuil de sécurité** : `storage.min_free_gb: 3.0` (`configs/dataset.yaml`) ; la matérialisation, le paquet distant et le smoke test refusent toute opération qui laisserait moins de 3 Go libres.

### Profils de dépendances (`pyproject.toml`)
| Profil | Contenu | Usage |
|---|---|---|
| core | numpy, pandas, pillow, pyyaml, scikit-learn, scipy | données, utilitaires |
| `dev` | pytest, pytest-cov, httpx, black, flake8 | tests, lint |
| `serving` | fastapi, uvicorn, pydantic, python-multipart, prometheus-client | API, Docker, CI |
| `cv-cpu` | torch 2.14.1+cpu, torchvision 0.29.1+cpu, ultralytics 8.4.218 | smoke test CPU, Docker |
| `cv-gpu` | ultralytics 8.4.218 (torch CUDA fourni par la plateforme) | entraînement distant |
| `mlops` | mlflow 3.18.0, dvc 3.67.1 | suivi, versionnement |
| `orchestration` | prefect 3.9.4 | flows |
| `smoke-cpu` | cv-cpu + mlflow | smoke test minimal |

- **Compatibilité vérifiée** : torchvision 0.29 est construit pour torch 2.14. La résolution libre associait torch 2.15.0 et torchvision 0.29.2 (couple décalé) ; l'index CPU ne propose pas encore de torchvision pour torch 2.15. Le couple est donc figé à **torch 2.14.1 + torchvision 0.29.1**. Ultralytics 8.4.218 n'impose que torch ≥ 1.8 et torchvision ≥ 0.9 sous Linux.
- **Verrouillage** : `scripts/lock_dependencies.py` (résolution `pip --dry-run` dans un environnement jetable, aucune installation) → `requirements/smoke-cpu.lock.txt` : **107 distributions** avec empreintes SHA-256 pour Python 3.12 (contre 221 pour la pile complète).
- **Smoke test, espace nécessaire** : environnement ≈ 2,5 Go (estimation : téléchargement ≈ 0,5 Go), dataset 0,09 Go, poids yolo11n de quelques Mo, runs et MLflow < 0,1 Go → **≈ 2,6 Go, plus 3 Go de marge, soit ≈ 5,6 Go libres nécessaires**.
