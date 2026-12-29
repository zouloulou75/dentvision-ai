# 15 — Script de la démo (5 minutes, Linux)

Toutes les commandes se lancent depuis la racine du dépôt.

## Déjà essayé
| Étape | Essai |
|---|---|
| `/health`, `/predict`, `/predict/batch` | 28/12/2026, Linux, API lancée sans Docker |
| Page web : import, détection, second avis, synthèse | 28/12/2026, Linux, Chrome |
| Dérive simulée (20 s) | 28/12/2026, Linux |
| Docker, `/detect`, Blue/Green | 28/12/2026, Linux : `deploy` 13 s, bascule 3 s, retour arrière 3 s ; 300 requêtes `/predict` pendant l'essai, aucune erreur |
| Grafana, Prefect | 28/12/2026, Linux : requêtes visibles dans Grafana ; flow terminé en 1 min 20, `challenger_rejected`, modèle servi inchangé |

## La veille
Il faut au moins 8 Go libres sur le disque de Docker pour construire l'image, plus la place de l'environnement Prefect.

```bash
source .venv/bin/activate
dvc pull models/tabular/model.joblib models/yolo/best.pt models/yolo_teeth/best.pt models/vae/vae.pt
dvc pull tabular_features materialize     # commande séparée : ensemble, DVC oublie les modèles
mkdir -p models/deployment/proxy          # sinon Docker crée ce dossier en root
docker build -t dentvision-api .
docker compose up -d
python -m src.deployment.blue_green status

# Prefect, dans un environnement séparé
python3 -m venv .venv-prefect
.venv-prefect/bin/python -m pip install -e '.[orchestration]' mlflow==3.18.0 scikit-learn==1.9.1   # même version que le modèle
```

Faire une capture d'écran de chaque étape : elle servira de secours.

## Dix minutes avant
```bash
docker compose up -d
python -m src.deployment.blue_green status      # blue et green doivent répondre
.venv-prefect/bin/prefect server start          # terminal 2, à laisser ouvert
```

Si le port 3000 est déjà pris, lancer `export GRAFANA_PORT=3001` avant `docker compose up -d` et ouvrir http://localhost:3001.

Ouvrir dans le navigateur : http://localhost:8000 (site), http://localhost:8000/app/ (espace dentiste), http://localhost:3000 (Grafana), http://127.0.0.1:4200 (Prefect) et l'onglet *Models* de DagsHub.

Importer une radiographie dans l'espace dentiste : le premier appel est lent (environ 9 s), les suivants non.

Lancer aussi une première fois la commande de l'étape 4 : elle dure environ 1 min 20, donc son résultat doit déjà être visible dans Prefect pendant la démo.

## Déroulé
### 1. Le site (1 min)
Montrer l'accueil (http://localhost:8000), puis ouvrir l'espace dentiste et importer `data/processed/yolo_dataset/images/dev/train_103.png` : trois dents incluses, numérotées 38, 28 et 18 automatiquement, avec le second avis. Confirmer la première. Dire que le numéro est une proposition à vérifier (juste 9 fois sur 10 sur Dev). L'API elle-même est visible dans http://localhost:8000/docs.

Pour montrer les limites (facultatif) : importer une radiographie d'une autre source, ou une radiographie de Dev retournée à l'envers. La page avertit, avec la raison, que les résultats peuvent être faux. Dire que le modèle a appris sur un seul jeu de données, et que le système le signale au lieu de le cacher.

À dire : le modèle est un candidat de recherche. Une réponse vide ne signifie pas que les dents sont saines.

### 2. Le modèle dans MLflow (45 s)
Montrer dans DagsHub les runs, puis les versions et leurs alias. Vérifier que `/health` affiche le même `model_id` que le champion tabulaire :
```bash
curl -s http://localhost:8000/health
```

### 3. La dérive (45 s)
```bash
python -m src.monitoring.drift --images data/processed/yolo_dataset/images/dev --simulate dark
xdg-open reports/drift/drift.html
```
Résultat attendu : 4 variables sur 7 en dérive, alerte globale. À dire : la dérive est simulée en assombrissant les images.

### 4. Grafana et Prefect (1 min 15)
Montrer dans Grafana les requêtes de l'étape 1, puis ouvrir dans Prefect le flow lancé avant la démo. Commande :
```bash
export PREFECT_API_URL=http://127.0.0.1:4200/api
.venv-prefect/bin/python -m flows.retraining --no-mlflow \
  --images data/processed/yolo_dataset/images/dev --simulate dark
```
Résultat attendu : `challenger_rejected`. À dire : le nouveau modèle a un meilleur macro-F1, mais il manque plus de lésions périapicales ; le contrôle qualité le refuse. Le flow est aussi programmé chaque lundi à 8 h (`prefect.yaml`).

### 5. Blue/Green et retour arrière (1 min)
```bash
python -m src.deployment.blue_green deploy --model models/tabular/model.joblib
python -m src.deployment.blue_green switch --approved-by "Alaa Eddine Zamouri"
curl -sI -X GET http://localhost:8000/health | grep -i x-dentvision-color
python -m src.deployment.blue_green rollback
```
Le `deploy` prend le plus de temps : le lancer avant la démo si besoin. À dire : c'est le même modèle des deux côtés, pour montrer le mécanisme.

## Après
```bash
docker compose down        # garde l'historique
```
Arrêter le serveur Prefect avec Ctrl+C.
