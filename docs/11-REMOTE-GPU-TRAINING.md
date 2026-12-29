# 11 — Entraînement sur GPU distant (Colab, Kaggle, serveur NVIDIA)

> La machine locale n'a pas de GPU NVIDIA (`docs/13-AUDIT-TECHNIQUE.md`) : l'entraînement YOLO complet se fait ailleurs. **Aucun GPU gratuit n'est garanti** ; aucune radiographie ne quitte la machine avant la revue de licence (`docs/14-LICENCES.md`).

## Flux actuel : GitHub + DVC/DagsHub (depuis le 02/12/2026)
Les données préparées sont versionnées par DVC sur le remote DagsHub (`zouloulou75/dentvision-ai`). Le notebook n'a plus besoin du paquet zip :

1. ouvrir `notebooks/01_remote_gpu_training.ipynb` dans Colab (ou Kaggle), runtime GPU ;
2. déclarer les secrets `DAGSHUB_USER` et `DAGSHUB_TOKEN` (jamais dans une cellule) ;
3. exécuter : clone GitHub → `pip install -e ".[remote]"` → `dvc pull materialize [materialize_smoke]` → `train_yolo` → `evaluate_yolo` ;
4. suivre les runs dans le MLflow de DagsHub : `https://dagshub.com/zouloulou75/dentvision-ai/experiments`.

La section suivante décrit le flux d'origine par paquet zip, conservé pour un serveur sans accès à DagsHub.

## Expérience : démarrer du modèle des dents (Kaggle)
`notebooks/02_kaggle_yolo_depuis_dents.ipynb` compare `yolo11s-1024` et `yolo11s-1024-teeth-init`, avec 3 graines chacun. Seuls les poids de départ changent. Règle fixée avant les résultats (`src/models/compare_yolo.py`) : gain moyen de mAP50 d'au moins 0,02 sur Dev, sans baisse sur les lésions périapicales. Aucun modèle n'est inscrit ni promu automatiquement, et la validation officielle n'est pas réutilisée.

## Principe (flux par paquet zip)
Le notebook ne contient aucune logique d'entraînement. Il appelle les modules du projet, livrés dans un paquet autonome :

```text
local                                         distant (GPU)
scripts/prepare_remote_training.py  ──zip──▶  notebook : décompresse, vérifie, installe,
  images + labels (train/dev/benchmark)        python -m src.models.train_yolo --resume
  manifestes, empreinte, configs, code         python -m src.models.evaluate_yolo
                                               → checkpoints + mlflow.db sur stockage persistant
```

## Étapes
| Étape | Commande / cellule | Garde-fou |
|---|---|---|
| 1. Plan et taille | `python scripts/prepare_remote_training.py [--smoke]` | n'écrit rien ; vérifie l'espace disque (complet : 2,96 Go ; smoke : 0,09 Go) |
| 2. Paquet | `... --write --licence-reviewed` | refus sans confirmation de la revue de licence (code 2) ou si le disque manque (code 1) |
| 3. Transfert | manuel, vers un espace **privé** (Drive, dataset Kaggle privé, serveur) | décision humaine |
| 4. Environnement | `scripts/check_environment.py --require-gpu --min-disk-gb 8` | le notebook s'arrête sans GPU utilisable par CUDA |
| 5. Dépendances | `pip install -e ".[remote]"` (ultralytics 8.4.218, mlflow 3.18.0) | torch/CUDA de la plateforme réutilisés |
| 6. Persistance | `runs/` et `mlflow.db` liés au stockage persistant | les checkpoints survivent à une déconnexion |
| 7. Plan d'entraînement | `train_yolo --dry-run` | aucun calcul |
| 8. Entraînement | `train_yolo --experiment <nom> --mode smoke|full --resume` | `--resume` repart de `last.pt` ; refus d'écraser un run existant sans lui |
| 9. Évaluation | `evaluate_yolo --partition dev` | partition `test` refusée ; `benchmark` réservé à l'évaluation finale |
| 10. Export | archive de `runs/` + `mlflow.db` | — |

## Poids pré-entraînés
`train_yolo` cherche les poids dans `models/pretrained/`. Sans eux, il s'arrête, sauf si l'option `--allow-weights-download` (variable `ALLOW_WEIGHTS_DOWNLOAD` du notebook) est explicitement activée **après acceptation de leur licence (AGPL-3.0)**.

## Ordre recommandé
1. Smoke test (1 époque, 16 + 8 radiographies, imgsz 320) pour valider la chaîne.
2. `yolo11n-baseline` complet (50 époques, patience 10, imgsz 640).
3. `yolo11s-comparison` ; `yolo11m-conditional` seulement avec un GPU d'au moins 15 Go (sinon refus explicite).
4. Résolution : `yolo11n-1024`, puis `yolo11s-1024` (batch 8 sur un T4).

## Plateformes
| Plateforme | Chemin du paquet | Stockage persistant | Remarque |
|---|---|---|---|
| Google Colab | `/content/drive/MyDrive/dentvision/...` | Google Drive | sessions et GPU non garantis |
| Kaggle | `/kaggle/input/<dataset privé>/...` | `/kaggle/working` | dataset **privé** obligatoire |
| Serveur NVIDIA | chemin local | disque du serveur | vérifier pilotes et CUDA avec `check_environment.py` |

## Reprise après interruption
Relancer le notebook avec les mêmes paramètres : `--resume` reprend `runs/dentvision/<run>/weights/last.pt`. Les métriques par époque reprennent dans MLflow sous un nouveau run, relié par le même `run_name`.
