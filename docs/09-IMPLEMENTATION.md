# DentVision AI — Implementation initiale

## Statut honnete
Etat au 28/12/2026. Ce depot fournit un pipeline de donnees DVC, des entrainements suivis dans MLflow (DagsHub), une API qui sert un modele tabulaire et un detecteur YOLO, un reentrainement Prefect, un deploiement Blue/Green, un monitoring et un controle de derive. Docker, Prefect et Blue/Green ont ete testes en local, pas sur un serveur.

Il **ne fournit pas** de modele dentaire valide, de predictions cliniques, ni de donnees DENTEX ou de poids dans Git. Les modeles servis ont le statut `candidate` ; sans eux, `/predict` et `/detect` renvoient volontairement HTTP 503. YOLO n'atteint pas l'ambition initiale du projet (mAP50 0,80) : 0,478 sur la validation officielle, evaluee une seule fois.

- **Sujet** : valide par l'enseignant.
- **Dataset** : conformite aux criteres du guide non etablie (voir `docs/01-VALIDATION-DATASET.md`).
- **Clinique** : aucune validation ; pas un dispositif medical.

## Installation Linux
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,serving]'
pytest
uvicorn src.api.main:app --reload
```
Puis ouvrir http://127.0.0.1:8000/docs et http://127.0.0.1:8000/health.

## Audit de DENTEX
1. Telecharger manuellement la version autorisee depuis https://zenodo.org/records/7812323 ; verifier licence, fichiers et partitions.
2. Deposer les archives **sans les extraire** dans `data/raw/dentex/` : `validation_data.zip`, `validation_triple.json`, `test_data.zip`, et `training_data.zip` s'il est disponible (audité automatiquement). Ne jamais pousser les images dans Git.
3. Executer :
```bash
python -m src.data.audit_dentex --root data/raw/dentex \
  --json reports/dentex_audit.json --markdown reports/dentex_audit.md
python -m src.data.visualize_annotations --split validation --image val_15.png
```
4. Lire `reports/dentex_audit.md` : formats, classes, controles d'integrite et avertissements. Le script ne prouve pas la conformite du dataset (licence, patients et fuite restent a verifier).

## Preparation des donnees (Mission 2A)
```bash
python -m src.data.build_inventory      # reports/dataset_inventory.csv, annotation_statistics.csv, class_distribution.png
python -m src.data.convert_to_yolo      # data/processed/yolo_validation/ : labels/, class_mapping.json, manifest.csv, conversion_report.json
```
- `build_inventory` : une ligne par image (split, tailles PNG et declarees, nombre d'annotations, etiquettes verbatim, format, version de l'outil). Aucun identifiant patient ni metadonnee d'acquisition n'est invente.
- `convert_to_yolo` : 4 classes verifiees (id YOLO = id source), une ligne par annotation (plusieurs diagnostics sur une dent restent separes), images sans annotation exclues et listees, coordonnees malformees / classes inconnues / noms de fichiers dangereux / tailles JSON != PNG rejetes et rapportes (code de sortie 1). Sortie identique octet pour octet d'une execution a l'autre ; refuse un dossier de sortie non vide. Option `--copy-images` pour copier les PNG depuis le ZIP.
- **La conversion de la validation sert uniquement a verifier le pipeline : ne jamais entrainer sur ces images.**
- Entrainement : les 4 sous-ensembles de `training_data.zip` reutilisent les memes noms (`train_0.png`...). Le convertisseur refuse un nom ambigu ; `--images-prefix` choisit le dossier. `--exclude-identical-to` retire les images identiques octet pour octet a une image d'evaluation.
```bash
python -c "import zipfile; open('data/raw/dentex/train_quadrant_enumeration_disease.json', 'wb').write(zipfile.ZipFile('data/raw/dentex/training_data.zip').read('training_data/quadrant-enumeration-disease/train_quadrant_enumeration_disease.json'))"
python -m src.data.convert_to_yolo \
  --annotations data/raw/dentex/train_quadrant_enumeration_disease.json \
  --images-zip data/raw/dentex/training_data.zip \
  --images-prefix training_data/quadrant-enumeration-disease/xrays/ \
  --exclude-identical-to data/raw/dentex/validation_data.zip \
  --exclude-identical-to data/raw/dentex/test_data.zip \
  --output data/processed/yolo_train
```
  Resultat : 3 521/3 529 annotations, 677 fichiers d'etiquettes, 28 images exclues (27 sans annotation, `train_332.png` identique a `test_181.png`).
- Les taxonomies validation / test sont documentees dans `docs/10-DATASET-TAXONOMY.md`.

## Volet tabulaire
`src/models/tabular_baseline.py` est une regression logistique pour un CSV **reellement annote**, pas pour des donnees generees artificiellement. Les lignes issues d'une meme radiographie doivent rester du meme cote du split :
```bash
python -m src.models.tabular_baseline --dentex --mlflow   # table DENTEX, regles du projet
python -m src.models.tabular_baseline --csv data/processed/features.csv --target label --group file_name
```
`--dentex` : identifiants et partition exclus des variables, partition Train / Dev du projet, 71 dents a plusieurs diagnostics exclues, `roi_std_intensity` retiree (redondante), classes ponderees, modele enregistre dans `models/tabular/model.joblib`.

Resultats du 27/12/2026 sur Dev (739 lignes, 140 radiographies) ; la validation officielle n'a pas ete utilisee :

| Modele | Accuracy | Macro-F1 | Balanced accuracy | ROC-AUC macro (OvR) |
|---|---|---|---|---|
| Toujours repondre « Caries » | 0,667 | 0,200 | 0,250 | 0,500 |
| Regression logistique | 0,627 | 0,556 | 0,717 | 0,854 |

F1 par classe (regression logistique) : Impacted 0,81 ; Caries 0,69 ; Deep Caries 0,43 ; Periapical Lesion 0,29 (rappel 0,80 mais precision 0,18, sur 25 cas).

### Comparaison avec un Random Forest (27/12/2026)
`python -m src.models.compare_tabular --mlflow` choisit le modele par validation croisee sur Train seulement (5 plis, groupes par radiographie, macro-F1 moyen), puis mesure chaque modele sur Dev :

| Modele | Macro-F1 CV (moyenne ± ecart-type) | Macro-F1 Dev | Balanced accuracy Dev | Accuracy Dev | ROC-AUC Dev |
|---|---|---|---|---|---|
| Regression logistique | 0,510 ± 0,010 | 0,556 | **0,717** | 0,627 | **0,854** |
| Random Forest, feuille 1 | 0,543 ± 0,043 | 0,517 | 0,541 | **0,771** | 0,845 |
| **Random Forest, feuille 5 (retenu)** | **0,554 ± 0,039** | **0,586** | 0,630 | 0,740 | 0,848 |
| Random Forest, feuille 10 | 0,532 ± 0,036 | 0,572 | 0,666 | 0,705 | 0,843 |
| Random Forest, feuille 20 | 0,509 ± 0,033 | 0,537 | 0,663 | 0,650 | 0,836 |

L'ecart est faible au regard de l'ecart-type. Le Random Forest retenu donne moins de fausses alertes, mais son rappel sur Periapical Lesion est de 0,40 contre 0,80 pour la regression logistique (25 cas seulement). Si manquer une lesion est juge plus grave qu'une fausse alerte, la regression logistique reste preferable : critere a trancher par l'equipe.

Sans `--group`, le split est stratifie par ligne et n'est valable que pour des lignes independantes. Les caracteristiques reellement disponibles et leurs limites sont listees dans `docs/01-VALIDATION-DATASET.md`. Les tests utilisent uniquement des donnees synthetiques.

## Champion tabulaire dans MLflow
`src/models/champion.py` verifie le modele servi sur Dev avec les conditions de `configs/tabular_champion.yaml`, puis l'inscrit dans le registre MLflow avec l'alias `champion`.

| Condition | Regression logistique | Random Forest (leaf5) |
|---|---|---|
| macro-F1 >= 0,50 | 0,556 | 0,586 |
| rappel des lesions periapicales >= 0,70 | 0,80 | 0,40 |
| **Decision** | **peut etre champion** | **refuse** |

```bash
python -m src.models.champion check                               # n'ecrit rien
python -m src.models.champion promote --approved-by "Prenom Nom"  # decision humaine
```

Sans la variable `MLFLOW_TRACKING_URI`, l'inscription se fait dans `mlflow.db`, sur la machine locale. Le tag `model_id` de la version est l'identifiant affiche par `/health` : il permet de verifier que l'API sert bien le champion.

**Limites.** Les conditions ont ete proposees apres avoir vu les resultats sur Dev : l'enseignant les a acceptees (D020), et le rapport doit le preciser. Le rappel de 0,80 repose sur 25 lesions seulement. Champion signifie « retenu par l'equipe pour ce projet », pas « valide cliniquement » : l'API garde donc le statut `candidate`. 

**Promu le 28/12/2026** sur DagsHub par Alaa Eddine Zamouri : `dentvision-tabular` version 1 (`model_id` `e8c6bbd08701`).

### Champion YOLO
Le detecteur est deja dans le registre (version 5) : la promotion ne fait que lui donner l'alias `champion`. **Promu le 28/12/2026** par Alaa Eddine Zamouri. Conditions de `configs/yolo_champion.yaml` (D022), soit 75 % des meilleurs scores publies sur DENTEX :

| Condition (Dev) | yolo11s, 1024 px |
|---|---|
| mAP50 >= 0,45 | 0,474 |
| mAP50-95 >= 0,28 | 0,304 |

```bash
python -m src.models.champion --config configs/yolo_champion.yaml check
python -m src.models.champion --config configs/yolo_champion.yaml promote --approved-by "Prenom Nom"
```

**Limites.** Le seuil a ete fixe apres avoir vu les resultats sur Dev. L'ecart est du meme ordre que la variation entre deux entrainements identiques (0,453 et 0,471 pour yolo11s a 640 px). L'ambition initiale du projet (mAP50 0,80) n'est pas atteinte.

### Evaluation finale sur la validation officielle (28/12/2026)
Une seule execution, sur Kaggle, avec `models/yolo/best.pt` (yolo11s-1024, champion deja promu) : 46 radiographies, 182 annotations, jamais utilisees pour entrainer ou choisir un modele. Fichier : `reports/evaluation_benchmark_yolo11s-1024.json` (hors Git).

| Mesure | Dev | Validation officielle |
|---|---|---|
| mAP50 | 0,474 | 0,478 |
| mAP50-95 | 0,304 | 0,305 |
| Precision | 0,495 | 0,488 |
| Rappel | 0,522 | 0,534 |

| Classe | Annotations | Precision | Rappel | AP50 |
|---|---|---|---|---|
| Impacted | 40 | 0,718 | 0,900 | 0,810 |
| Caries | 101 | 0,385 | 0,396 | 0,378 |
| Deep Caries | 32 | 0,559 | 0,562 | 0,443 |
| Periapical Lesion | 9 | 0,291 | 0,277 | 0,280 |

Les resultats globaux sont proches de ceux de Dev : pas de signe de surapprentissage du choix de modele sur Dev. Les seuils de promotion (mAP50 0,45 ; mAP50-95 0,28) sont respectes, mais pas l'ambition initiale (mAP50 0,80). Le chiffre des lesions periapicales repose sur 9 cas seulement : il est tres incertain. Ce modele n'est plus modifie ni reevalue sur cette partition.

## Partage des modeles avec DVC
Les deux modeles servis sont versionnes par DVC : Git garde `models/tabular/model.joblib.dvc` et `models/yolo/best.pt.dvc`, DagsHub garde les fichiers.

- **Recuperer** : `dvc pull models/tabular/model.joblib models/yolo/best.pt`, avec l'acces DagsHub decrit dans le README.
- **Publier une nouvelle version**, apres accord de l'equipe : `dvc add <fichier>`, commit du fichier `.dvc`, puis `dvc push <fichier>`.
- **Revenir a une ancienne version** : `git checkout <commit> -- <fichier>.dvc`, puis `dvc checkout <fichier>.dvc`.

Un reentrainement local ecrase `models/tabular/model.joblib` : `dvc status` le signale, et `dvc checkout --force models/tabular/model.joblib.dvc` remet la version partagee. Charger un fichier `.joblib` ou `.pt` peut executer du code : n'utiliser que ceux de l'equipe.

## Predictions par lot (`/predict/batch`)
Envoie de 1 a 1 000 dents en une requete : `{"items": [{"features": {...}}, {"features": {...}}]}`, avec les memes variables que `/predict`. Les reponses sont dans le meme ordre. Si une dent est invalide, tout le lot est refuse (HTTP 422) avec le numero (a partir de 0) et les erreurs de chaque dent concernee : aucune reponse partielle ne passe inapercue.

## Site web
L'API sert cinq pages (`src/api/web/` : HTML, CSS et JavaScript, sans dependance a installer) :
- http://localhost:8000/ presente l'idee et l'equipe ;
- http://localhost:8000/projet presente les donnees, les modeles, les resultats et les limites ;
- http://localhost:8000/deep-learning explique les trois reseaux (YOLO11 anomalies, YOLO11 dents, VAE), leurs resultats et la suite ;
- http://localhost:8000/presentation raconte le projet en 25 etapes animees ; la radio y est dessinee, aucune image DENTEX n'est publiee ;
- http://localhost:8000/app/ est l'espace dentiste.

Dans l'espace dentiste :

1. Importer une radiographie : la page appelle `/detect` et affiche les boites, avec un seuil de confiance reglable.
2. Verifier le numero FDI propose pour chaque anomalie ; un clic sur la bonne dent le corrige (decision D023).
3. La page appelle `/second-opinion` : l'API mesure la region avec le code qui a produit la table d'entrainement, puis interroge le modele tabulaire. Controle du 28/12/2026 sur 40 regions de Dev : memes probabilites qu'avec les lignes de la table.
4. Confirmer ou ecarter la detection, puis imprimer la synthese ou l'enregistrer en PDF.

La dentition 3D est un modele generique, pas une reconstruction du patient. Rien n'est enregistre : fermer ou recharger la page efface les avis. Le second avis a ete evalue sur des boites annotees a la main, pas sur celles de YOLO : sa qualite peut etre plus faible dans la page.

## Numerotation des dents
Le detecteur d'anomalies ne connait que 4 classes. Un second YOLO (`yolo11s-teeth-1024`, 32 classes FDI) trouve et numerote les dents ; `/detect` donne a chaque anomalie le numero de la dent qui la recouvre le mieux.

- **Donnees** : sous-ensemble `quadrant_enumeration` de DENTEX, ou toutes les dents sont annotees. Commande : `python -m src.data.teeth_dataset --bundle build/teeth_dataset.zip`.
- **Fuite evitee** : 103 radiographies identiques ou presque a la validation ou au test officiels sont exclues ; celles de notre Dev vont dans Dev. Reste 462 radiographies Train (13 167 dents) et 58 Dev (1 673 dents).
- **Regle d'association** verifiee avec les annotations expertes : 97,2 % de bons numeros sur 1 299 anomalies (260 radiographies communes). C'est un plafond, obtenu avec des boites de dents parfaites.
- **Entrainement** (28/12/2026, Kaggle, run MLflow `d10f720a`, version 1 de `dentvision-tooth-detector`, statut candidat) : 27 epoques, meilleure a la 17e. Sur les 58 radiographies Dev : mAP50 0,949, precision 0,915, rappel 0,925. Ces radiographies ont aussi servi a choisir l'epoque.
- **Numero donne aux anomalies detectees sur Dev** : 358 justes sur 393 (91,1 %) ; sur les 82 radiographies jamais vues par ce modele, **214 sur 238 (89,9 %)**. L'erreur courante est la dent voisine (37 au lieu de 38). Les fausses alertes ne sont pas comptees, faute de numero de reference.
- **Fausses alertes hors des dents** : une anomalie qui ne touche aucune dent est masquee, et leur nombre est affiche. Sur Dev, cette regle ne retire aucune des 393 detections placees sur une vraie anomalie, et 1 fausse alerte sur 148 : elle sert surtout sur des images differentes de DENTEX.
- **Modeles en desaccord** : la page affiche les deux noms et « a verifier ». Sur Dev (seuil 0,25), quand les deux modeles sont d'accord, la detection est juste 214 fois sur 344 (62 %) ; sinon 100 fois sur 189 (53 %), et le second avis 27 fois (14 %).
- **Image inhabituelle** : les 537 radiographies Train ont un rapport largeur / hauteur de 1,60 a 2,33, et aucune des 140 de Dev n'en sort. En dehors, `/detect` renvoie `unusual_image: true` et la page avertit le lecteur. Le [VAE](#radiographies-inhabituelles--vae-experimental) complete ce controle quand son fichier est present.
- **Corrections testees et rejetees** (detections justes sur Dev, sur 541, au lieu de 324) : prendre « dent incluse » quand le second avis en est sur a 50 %, 310 ; prendre toujours le second avis, 241 ; ne garder qu'un nom par zone, 315 (il reste 521 detections). Analyser aussi l'image en miroir donne 331 bonnes detections sur 541, pour un temps double.
- **Consequence** : le numero est une proposition, modifiable dans la page. Un mauvais numero peut changer le second avis.
- **Sans les poids** (`dvc pull models/yolo_teeth/best.pt`), `/detect` fonctionne et la dent se choisit a la main.

Mesure reproductible :
```bash
docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -e PYTHONPATH=/app -v "$PWD:/app" -w /app --entrypoint python dentvision-api \
  scripts/evaluate_tooth_numbers.py --output reports/tooth_numbers_dev.json
```

## API de detection (`/detect`)
Recoit une radiographie (PNG ou JPEG 8 bits, 20 Mo et 16 millions de pixels au plus), renvoie les anomalies avec leur boite en pixels. L'image est decodee en memoire et jamais enregistree. Une seule analyse a la fois, pour limiter la memoire : les demandes suivantes attendent leur tour. `min_confidence` (0,25 par defaut) regle le compromis entre oublis et fausses alertes.

1. Installer YOLO sur CPU : `pip install --extra-index-url https://download.pytorch.org/whl/cpu -e '.[serving,cv-cpu]'`.
2. Recuperer les poids : `dvc pull models/yolo/best.pt` (run MLflow `fc0e8bbf`), ou definir `DENTVISION_YOLO_WEIGHTS` pour en utiliser d'autres.
3. Relancer l'API : `/health` doit indiquer `"detector_status": "candidate"`.

L'image Docker installe Ultralytics et PyTorch en version CPU. Les modeles n'y sont pas inclus : il faut monter le dossier `models/` (commande dans le README), sinon `/predict` et `/detect` renvoient HTTP 503. L'image occupe environ 3 Go : prevoir au moins 8 Go libres sur le disque de Docker pour la construction.

Mesures sur Dev (140 radiographies) enregistrees dans MLflow, meilleur entrainement de chaque configuration ; aucun objectif du projet (mAP50 0,80) n'est atteint :

| Modele | Run | mAP50 | mAP50-95 | Precision | Rappel |
|---|---|---|---|---|---|
| yolo11n, 640 px | `57f5d232` | 0,444 | 0,281 | 0,465 | 0,490 |
| yolo11n, 1024 px | `c37ec5d3` | 0,466 | 0,294 | 0,461 | 0,520 |
| yolo11s, 640 px | `fcdbbe85` | 0,471 | 0,286 | **0,511** | **0,555** |
| yolo11m, 640 px | `e01e9a3a` | 0,463 | 0,278 | 0,495 | 0,492 |
| **yolo11s, 1024 px (utilise)** | `fc0e8bbf` | **0,474** | **0,304** | 0,495 | 0,523 |

Les ecarts sont faibles : deux entrainements de yolo11s a 640 px donnent 0,453 et 0,471. L'alias `candidate` du registre designe le dernier entrainement inscrit, pas forcement le meilleur.

### Essai : demarrer du modele des dents (29/12/2026, rejete)
Hypothese : le detecteur d'anomalies apprend mieux s'il part de notre modele qui numerote les dents, au lieu de poids appris sur des photos ordinaires. Memes reglages, 3 graines par version, entrainement sur Kaggle (`notebooks/02_kaggle_yolo_depuis_dents.ipynb`). Moyenne ± ecart-type sur Dev :

| Mesure | yolo11s-1024 | depart du modele des dents |
|---|---|---|
| mAP50 | 0,493 ± 0,015 | 0,487 ± 0,010 |
| mAP50-95 | 0,319 ± 0,009 | 0,309 ± 0,008 |
| AP50 Impacted | 0,863 ± 0,009 | 0,854 ± 0,017 |
| AP50 Caries | 0,468 ± 0,017 | 0,437 ± 0,014 |
| AP50 Deep Caries | 0,409 ± 0,033 | 0,438 ± 0,029 |
| AP50 Periapical Lesion | 0,232 ± 0,041 | 0,218 ± 0,013 |

**Decision : rejete.** La regle, ecrite avant les resultats, demandait +0,02 de mAP50 sans baisse sur les lesions periapicales ; l'essai donne -0,006 et -0,014. Avec 3 graines, ces ecarts restent de l'ordre de la variation entre entrainements : l'essai ne montre pas de gain, il ne prouve pas que ce depart est moins bon. Le champion ne change pas, et la validation officielle n'a pas ete reutilisee.

## Monitoring de l'API
`/metrics` publie des compteurs (src/monitoring/metrics.py), Prometheus les lit toutes les 10 s et Grafana les affiche. Aucune radiographie, aucun nom de fichier et aucune valeur de feature n'y figure.

1. `docker build -t dentvision-api .` puis `docker compose up -d` (avec les modeles dans `models/`).
2. Tableau de bord : http://localhost:3000, sans mot de passe et en lecture seule. Prometheus : http://localhost:9090.
3. `docker compose down` arrete tout et garde l'historique (15 jours) ; `docker compose down -v` l'efface.

Le tableau de bord montre l'etat de l'API et des modeles, les requetes par minute, le temps de reponse (95e centile), les refus et erreurs, les anomalies par type, le nombre moyen d'anomalies par radio et la confiance moyenne de YOLO. Ces deux derniers graphiques donnent un premier signal de changement, pas un test statistique de derive (section suivante). Les totaux sont estimes par Prometheus et peuvent differer de quelques unites du nombre exact.

Les ports ne sont ouverts que sur la machine locale. Avant tout deploiement partage, ajouter une authentification a Grafana et ne pas exposer `/metrics`. Il n'y a pas encore d'alerte automatique.

Le tableau de bord se modifie dans `infra/grafana/dashboards/dentvision-api.json`, puis `docker compose restart grafana`.

## Derive des donnees
`src/monitoring/drift.py` compare de nouvelles donnees a la partition Train et ecrit `drift.json` (decision) et `drift.html` (rapport) dans `reports/drift/`.

| Commande `python -m src.monitoring.drift ...` | Donnees comparees |
|---|---|
| sans option | partition Dev, 18 variables |
| `--images <dossier>` | nouvelles radiographies sans annotation, 7 variables d'image |
| `--images <dossier> --simulate dark` (ou `blur`) | derive simulee pour la demonstration |

**Methode.** KS sur les variables numeriques, avec une seule valeur par radiographie (moyenne de ses lignes), car les annotations d'une meme radiographie ne sont pas independantes. Chi2 sur le quadrant, le numero de dent et le diagnostic. PSI sur toutes les variables (deciles de Train). Une variable derive si p corrigee (Bonferroni) < 0,05 **et** PSI >= 0,2 ; l'alerte globale demande au moins 30 % des variables et 50 radiographies.

**Resultats.**

| Donnees | Variables en derive | Alerte globale |
|---|---|---|
| Dev (140 radiographies) | 0 sur 18 | non |
| Dev assombri de 40 % (simulation) | 4 sur 7 | **oui** |
| Dev flou (simulation) | 1 sur 7 (nettete) | non |

Controle des fausses alertes : sur 200 comparaisons entre radiographies de Train tirees au hasard (100 groupes de 50, 100 groupes de 140), aucune alerte globale ; au moins une variable signalee dans 4 cas, tous avec 50 radiographies.

**Limites.** Le flou seul ne declenche pas l'alerte globale : regarder aussi les variables signalees. Le Chi2 traite les annotations comme independantes, ce qui est approximatif. Les variables et la regle d'alerte ont ete acceptees par l'enseignant (D021). L'API n'enregistre aucune radiographie : le controle se fait sur un dossier fourni. Une derive ne prouve pas que le modele est moins bon.

SciPy est utilise plutot qu'Evidently : les trois tests demandes tiennent en peu de code, sans 28 paquets supplementaires.

## Radiographies inhabituelles : VAE (experimental)
`src/models/vae.py` entraine un auto-encodeur variationnel sur les 537 radiographies Train (256 x 128 px, 32 variables latentes, processeur suffisant, environ 2 min). Il repere une image differente des donnees d'entrainement ; il ne detecte pas de maladie, et n'ameliore pas YOLO.

```bash
python -m src.models.vae train --mlflow
python -m src.models.vae check --images <dossier>
```

Une image est signalee si l'erreur de reconstruction, la distance dans l'espace latent ou cinq statistiques simples (luminosite, contraste, ecart-type, entropie, nettete) depassent leur limite. Limites fixees sur 107 radiographies Train gardees a part, qui servent aussi a choisir l'epoque : les trois scores reunis en signalent au plus 5 %.

Images signalees parmi les 140 de Dev, selon la modification :

| Images | VAE seul | Statistiques seules | Ensemble |
|---|---|---|---|
| Dev sans modification (fausses alertes) | 6 % | 3 % | 7 % |
| Assombrie de 40 % | 11 % | 100 % | 100 % |
| Eclaircie de 50 % | 96 % | 100 % | 100 % |
| Contraste reduit | 0 % | 100 % | 100 % |
| Floue | 6 % | 29 % | 31 % |
| Bruitee | 4 % | 100 % | 100 % |
| En negatif | 100 % | 45 % | 100 % |
| A l'envers | 98 % | 3 % | 98 % |
| Recadree (60 % du centre) | 73 % | 79 % | 97 % |
| Tournee de 15 degres | 100 % | 6 % | 100 % |

**Lecture.** Les deux methodes se completent : les statistiques voient les changements d'exposition et de nettete, le VAE voit les changements de contenu. Le VAE seul ne suffirait pas.

**Choix des limites.** Avec une limite par score (premiere version), 10 % des images normales de Dev etaient signalees (14 sur 140). La limite commune descend a 7 % (10 sur 140), au prix du flou, repere dans 31 % des cas au lieu de 85 %. L'objectif de 5 % a ete fixe avant la mesure et n'a pas ete retouche apres avoir vu Dev.

**Dans l'API.** `/detect` renvoie `unusual_image` et `unusual_reasons` : `proportions`, `content` (VAE) ou `exposure` (statistiques). La page affiche l'avertissement avec la raison ; les detections restent affichees. Le compteur Prometheus `dentvision_unusual_images_total` les compte par raison. Le modele est facultatif : sans `models/vae/vae.pt` (ou `DENTVISION_VAE_WEIGHTS`), seules les proportions sont controlees et `/health` indique `"unusual_check": "proportions_only"` au lieu de `"vae"`. Recuperer le modele : `dvc pull models/vae/vae.pt`.

**Limites.** Modifications simulees seulement : aucune radiographie d'une autre source n'a ete testee. Le modele surapprend apres environ 18 epoques (537 images). Ce n'est pas un modele champion : il avertit, il ne bloque rien.

## Reentrainement avec Prefect
`flows/retraining.py` enchaine : compter les radiographies de `data/incoming` -> controler la derive -> reentrainer le modele tabulaire (selection par validation croisee sur Train) -> comparer au modele actuel sur les memes lignes de Dev. La decision est ecrite dans `reports/retraining/decision.json`.

| Resultat | Signification |
|---|---|
| `not_enough_data` | moins de 50 radiographies, rien n'est fait |
| `no_drift` | pas de derive globale, rien n'est entraine |
| `challenger_rejected` | nouveau modele refuse, avec les raisons |
| `challenger_ready` | nouveau modele accepte, enregistre dans `models/tabular/challenger.joblib` |

**Controle qualite** (`src/models/retrain.py`) : gain de macro-F1 d'au moins 0,01 et aucune baisse de rappel de plus de 0,05 sur un diagnostic. Le flow ne remplace jamais le modele servi : la mise en service reste une decision humaine.

**Installation** dans un environnement separe, car Prefect impose une version plus ancienne de FastAPI (PowerShell) :
```powershell
python -m venv .venv-prefect
.venv-prefect\Scripts\python -m pip install -e ".[orchestration]" "mlflow==3.18.0" pytest
.venv-prefect\Scripts\python -m pytest tests/test_flow.py
.venv-prefect\Scripts\python -m flows.retraining --images data/processed/yolo_dataset/images/dev --simulate dark
```

**Programmation** chaque lundi a 8 h (`prefect.yaml`). Dans un premier terminal :
```powershell
.venv-prefect\Scripts\prefect server start
```
Dans un second, puis tableau de bord sur http://127.0.0.1:4200 :
```powershell
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
$env:DENTVISION_HOME = (Get-Location).Path
$env:PYTHONUTF8 = "1"
.venv-prefect\Scripts\prefect work-pool create dentvision-local --type process
.venv-prefect\Scripts\prefect --no-prompt deploy --all
.venv-prefect\Scripts\prefect worker start --pool dentvision-local
```
Le serveur et le worker doivent rester ouverts pour que la programmation fonctionne.

**Essais du 27/12/2026** (derive simulee `dark` sur Dev) :

| Modele actuel | Macro-F1 actuel -> nouveau | Decision |
|---|---|---|
| Regression logistique, memes donnees | 0,556 -> 0,586 | refuse : rappel des lesions periapicales 0,80 -> 0,40, des caries profondes 0,51 -> 0,33 |
| Random Forest entraine sur 1 radiographie de Train sur 5 | 0,552 -> 0,586 | accepte |

**Limites.** Une derive ne fournit pas de nouvelles annotations : reentrainer n'est utile qu'apres avoir ajoute des radiographies annotees par un expert a la table. Sinon la decision signale que les donnees sont identiques. Dev sert a chaque controle : a force de repetitions, ses scores deviennent optimistes. YOLO n'est pas reentraine ici, faute de GPU.

## Deploiement Blue/Green
Deux versions identiques de l'API tournent en permanence, `blue` et `green`. Un proxy nginx envoie les utilisateurs (http://localhost:8000) vers la version active. Seul le modele tabulaire change d'une version a l'autre ; les poids YOLO sont communs.

| Commande `python -m src.deployment.blue_green ...` | Effet |
|---|---|
| `status` | montre les deux versions et celle qui est active |
| `deploy` | installe `models/tabular/challenger.joblib` (ou `--model <fichier>`) dans la version inactive et la teste ; les utilisateurs ne voient rien |
| `switch --approved-by "Prenom Nom"` | envoie les utilisateurs vers cette version |
| `rollback` | revient a l'autre version, toujours en marche |

**Controles avant bascule** : la version repond, elle sert exactement le fichier deploye (empreinte SHA-256), `/predict` donne des probabilites valides et `/detect` est dans le meme etat que l'autre version. Si le proxy n'atteint pas la nouvelle version, l'ancienne est remise. Chaque action est notee dans `models/deployment/history.jsonl`.

**Essai du 27/12/2026** : 2 607 requetes envoyees en continu pendant un deploiement, deux bascules, un retour arriere et le deploiement volontaire d'un modele casse : aucune erreur pour l'utilisateur. Bascule et retour arriere en 1 a 2 s.

**Adresses** : 8000 proxy, 8001 blue, 8002 green (tests directs). L'en-tete `X-DentVision-Color` indique la version qui a repondu. `/metrics` n'est pas accessible par le proxy.

**Limites.** Tout tourne sur une seule machine : si elle s'arrete, les deux versions s'arretent. Le code et l'image Docker sont les memes pour les deux versions. L'approbateur est un nom saisi, pas une identite verifiee. Basculer n'est pas promouvoir : le modele reste `candidate`. Sous Linux, creer `models/deployment/proxy` avant le premier `docker compose up`, sinon Docker le cree en root.

**Depuis l'ancienne version de compose.yaml** : `docker compose down --remove-orphans`, reconstruire l'image, puis `docker compose up -d`.

## Rapport CML sur les pull requests
A chaque pull request, la CI publie un commentaire, mis a jour a chaque commit : resultat des tests, couverture, et metriques Dev des modeles servis comparees a la branche cible (`scripts/cml_report.py`).

**Limite.** La CI n'a ni DENTEX ni les poids : elle ne recalcule pas les metriques des modeles, elle lit `metrics/dev_metrics.json`. Quand un fichier `.dvc` de modele change, mettre a jour ce fichier (metriques et `dvc_md5`) ; sinon un test echoue. Aucun fichier n'est envoye au serveur d'images de CML (`--publish=false`).

## Priorites suivantes
Voir [tasks/plan.md](../tasks/plan.md).

## Mission 3A (24/11/2026)
| Étape | Commande | Sortie |
|---|---|---|
| Partition | `python -m src.data.split_dataset` | `data/splits/` (manifestes, `split_report.*`, `leakage_report.json`, `dataset_fingerprint.json`, `class_distribution.*`) |
| Matérialisation | `python -m src.data.materialize_yolo [--smoke] [--dry-run]` | `data/processed/yolo_dataset/` ou `yolo_smoke/` ; refus si le disque manque |
| Entraînement | `python -m src.models.train_yolo --experiment <nom> --mode smoke\|full [--resume] [--dry-run]` | `runs/dentvision/<run>/` + MLflow (`sqlite:///mlflow.db`) |
| Évaluation | `python -m src.models.evaluate_yolo --weights <best.pt> --partition dev\|benchmark` | `reports/evaluation_<partition>.json` |
| Environnement | `python scripts/check_environment.py [--require-gpu]` | code 1 si une exigence manque |
| Paquet distant | `python scripts/prepare_remote_training.py [--smoke] [--write --licence-reviewed]` | `build/dentvision_remote_bundle_*.zip` |
| Tabulaire | `python -m src.data.tabular_features` | `data/processed/tabular/annotation_features.csv`, `reports/tabular_feasibility.json` |

Ultralytics et MLflow ne sont importés qu'à l'exécution réelle ; les tests utilisent des substituts, sans téléchargement ni entraînement.

## Mission 3B.1 (24/11/2026)
```bash
python scripts/run_smoke_test.py                       # dry-run : 10 étapes vérifiées ou planifiées, rien d'écrit hors reports/
python scripts/lock_dependencies.py --extras smoke-cpu --python /usr/bin/python3.12
pytest                                                 # tests unitaires (intégration désactivée par défaut)
pytest -m integration                                  # tests d'intégration réels (après installation)
pytest -m "integration or slow"                        # + entraînement d'une époque (poids locaux requis)
pytest -m gpu                                          # sur un hôte CUDA
```
