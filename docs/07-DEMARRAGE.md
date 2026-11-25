# 07 — Démarrage technique (Linux)

## Prérequis
Python 3.11 recommandé pour compatibilité, Git, Docker, accès au serveur et à GitHub. GPU facultatif pour la préparation ; conseillé pour entraîner un détecteur.

## Initialiser le dépôt
```bash
mkdir dentvision-ai && cd dentvision-ai
git init
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## Installer les outils (après validation des versions)
```bash
pip install dvc mlflow fastapi uvicorn pydantic pytest pytest-cov black flake8 prefect
```

Pour la vision, sélectionner une version compatible de PyTorch et du détecteur selon le GPU/CPU, et **figer les dépendances** dans `pyproject.toml` / lockfile. Ne pas installer aveuglément les versions les plus récentes sur le serveur.

## Créer les dossiers
```bash
mkdir -p src/data src/models src/serving src/monitoring flows tests infra reports data/raw data/processed
printf 'data/raw/
data/processed/
.venv/
.env
mlruns/
' >> .gitignore
```

## Premiers tickets
1. Créer le dépôt GitHub privé ou public sans données sensibles.
2. Soumettre `SYNOPSIS.md` à l'enseignant.
3. Auditer les licences et fichiers DENTEX avant téléchargement massif.
4. Écrire un script `inspect_dataset.py` pour compter images, classes et splits.
5. Définir un test minimal de schéma et un workflow CI.

## Commandes futures attendues
```bash
dvc pull
pytest
```
Ces commandes ne fonctionneront qu'une fois le code, les données et le remote DVC effectivement configurés. **Ce pack contient des documents de cadrage, pas une application exécutable.**
