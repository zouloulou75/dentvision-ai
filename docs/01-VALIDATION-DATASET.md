# 01 — Validation du dataset (bloquant)

## Trois statuts à ne pas confondre (24/11/2026)
| Question | Statut | Preuve |
|---|---|---|
| Sujet DentVision AI approuvé ? | **Oui**, validé par l'enseignant | décision D001 (`docs/08`) |
| DENTEX conforme aux critères dataset du guide ? | **Non établi** : volume tabulaire atteint (3 529 lignes d'entraînement + 182 de validation) mais lignes non indépendantes et aucune métadonnée d'acquisition ; licence vérifiée (CC BY-NC-SA 4.0, `docs/14-LICENCES.md`) | `reports/dentex_audit.md`, `reports/dataset_inventory.csv` |
| Validation clinique ? | **Aucune** : prototype de recherche, pas un dispositif médical ; aucune performance clinique revendiquée | — |

L'approbation du sujet ne vaut ni conformité du dataset ni validation clinique.

## Ce que dit le guide (page 5)
- 2 000 à 200 000 lignes ; idéalement 5 000–50 000 ; fichier <100 Mo recommandé.
- Au moins **5 variables numériques** et **2 variables catégorielles**.
- Cible de classification (binaire/multiclasse) ou régression, liée à une décision métier.
- Scénario réaliste de dérive et licence ouverte.

## DENTEX : état actuel
- **Type** : radiographies + annotations de localisation / catégories.
- **Incompatibilité apparente** : images, et non dataset tabulaire directement conforme.
- **À auditer** : nombre d'images et d'instances par split, classes, format des annotations, identifiants patients, licence, restrictions.
- **Ne pas faire** : convertir artificiellement les pixels en colonnes et prétendre satisfaire l'exigence ; compter des crops issus d'une même image comme observations indépendantes.

## Questions à envoyer à l'enseignant
1. Un dataset d'imagerie annotée tel que DENTEX est-il admissible malgré le critère tabulaire ?
2. Une tâche de **détection d'objets** est-elle acceptée comme variante de classification multiclasse ?
3. Une table d'observations dérivées d'images, comportant au moins 5 features numériques et 2 catégorielles **réelles**, est-elle recevable ?
4. Quel protocole de KS / Chi² / PSI sur ces caractéristiques serait jugé conforme ?
5. Le poids total du dataset (>100 Mo possible) est-il toléré si les workflows CI utilisent un échantillon léger ?

## Deux parcours
- **A — Validation accordée** : projet DentVision complet, documenter précisément les exceptions acceptées.
- **B — Validation refusée** : sélectionner un dataset tabulaire médical conforme pour le projet noté ; réaliser éventuellement une démo de vision séparée.

## Checklist d'audit après téléchargement
- [x] Vérifier licence et citation obligatoire — CC BY-NC-SA 4.0, deux articles à citer (`docs/14-LICENCES.md`, D014)
- [x] Inspecter structure des archives
- [x] Compter images et annotations par split (entraînement, validation, test)
- [x] Mesurer distribution des classes
- [x] Vérifier disponibilité des identifiants de regroupement — **aucun identifiant patient**
- [x] Construire un inventaire CSV sans le confondre avec le dataset ML demandé — `reports/dataset_inventory.csv` (`python -m src.data.build_inventory`)
- [x] Documenter les éventuelles métadonnées catégorielles réellement disponibles — uniquement quadrant, numéro de dent et classe ; aucune métadonnée d'acquisition (appareil, âge, sexe)

## Résultats de l'audit du 24/11/2026 (`python -m src.data.audit_dentex`)
| Split | Images | Annotations | Format | Classes |
|---|---|---|---|---|
| entraînement (`quadrant-enumeration-disease`) | 705 | 3 529 | même schéma que la validation | Caries 2 189, Impacted 604, Deep Caries 578, Periapical Lesion 158 |
| validation | 50 | 182 | COCO à 3 niveaux (`categories_1/2/3`), polygone + bbox | Caries 101, Impacted 40, Deep Caries 32, Periapical Lesion 9 |
| test | 250 | 1 600 polygones | LabelMe 4.5.5, un JSON par image, `<code>-<nom turc>-<dent FDI>` | 1-çürük 747, 2-küretaj 265, 6-gömülü 221, 3-kanal 161, 0-saglam 91, 7-lezyon 75, 5-çekim 29, 8-kırık 11 |

- **Taxonomies incompatibles** : le test contient 8 étiquettes, dont des traitements (curetage, canal, extraction) et des dents saines ; « Deep Caries » n'y a pas d'équivalent direct. Traductions indicatives à confirmer ; aucune correspondance n'est supposée par le code. Détail : [10-DATASET-TAXONOMY.md](10-DATASET-TAXONOMY.md).
- **Intégrité** : 0 annotation orpheline, 0 boîte ou polygone hors image, 0 incohérence de taille JSON/PNG, 0 étiquette mal formée ; 4 images de validation sans annotation ; 1 copie `.ipynb_checkpoints/val_0-checkpoint.png` identique à `val_0.png`.
- **Fuite entre splits** : `train_332.png` est identique à `test_181.png` (exclue de la conversion). Les sous-ensembles `quadrant` et `quadrant_enumeration` contiennent 18 images identiques à la validation et 85 à 93 au test : ne pas les utiliser sans filtrage. Détection par octets identiques seulement (les quasi-doublons ré-encodés ne sont pas détectés).
- **Plusieurs étiquettes sur une même dent** : 144 annotations en entraînement, 6 en validation, 112 en test — à traiter lors de la conversion vers le format du détecteur.
- **Volet tabulaire** : 3 529 annotations d'entraînement + 182 de validation partagent la taxonomie à 4 classes, soit plus des 2 000 lignes exigées ; les limites ci-dessous restent à présenter.
- **Entraînement** : uniquement sur `training_data/quadrant-enumeration-disease` (705 images) ; validation et test restent réservés à l'évaluation.

## Volet tabulaire : caractéristiques réellement disponibles
Unité d'observation possible : **une annotation** (une zone annotée sur une dent). Aucune ligne n'est une observation patient indépendante.

| Caractéristique | Type | Origine | Entraînement, validation | Test |
|---|---|---|---|---|
| Largeur, hauteur de l'image (px) | numérique | en-tête PNG | oui | oui |
| Largeur, hauteur de la boîte (px) | numérique | bbox / extrémités du polygone | oui | oui |
| Centre x, y normalisé | numérique | dérivé de la boîte | oui | oui |
| Surface relative de la boîte | numérique | dérivée | oui | oui |
| Surface du polygone (px²) | numérique | dérivée (formule du lacet) | oui | oui |
| Nombre de sommets du polygone | numérique | annotation — artefact de l'outil, pas anatomique | oui | oui |
| Quadrant (1–4) | catégorielle | `categories_1` / code FDI | oui | oui |
| Numéro de dent (1–8), dent FDI | catégorielle | `categories_2` / code FDI | oui | oui |
| Arcade (haut/bas), côté (droit/gauche du patient) | catégorielle | dérivés du quadrant FDI | oui | oui |
| Version de l'outil d'annotation | catégorielle (provenance) | champ LabelMe `version` | — | oui |
| Étiquette | cible candidate | `categories_3` / étiquette LabelMe | 4 classes | 8 étiquettes, autre taxonomie |

**Non disponibles, à ne pas inventer** : identifiant patient, âge, sexe, appareil ou fabricant, date et site d'acquisition, résolution physique (mm/pixel), antécédents cliniques.

**Limites à présenter avec le volet tabulaire :**
- **Volume** : 3 529 lignes d'entraînement (705 images) + 182 de validation pour l'évaluation : le seuil de 2 000 lignes est atteint. Les 1 600 lignes du test (autre taxonomie) ne peuvent pas être fusionnées.
- **Usage** : seules les lignes d'entraînement servent à entraîner ; validation et test servent à l'évaluation.
- **Indépendance** : plusieurs lignes par image et patients inconnus. Le split doit être groupé par image (`--group file_name` dans `src/models/tabular_baseline.py`), et un même patient pourrait malgré tout figurer sur plusieurs images.
- **Disponibilité à l'inférence** : la géométrie vient des annotations expertes ; en production elle viendrait des boîtes du détecteur, avec leurs erreurs.
- **Biais de sélection** : une ligne n'existe que si un expert a annoté une anomalie. La table permet au mieux de distinguer des classes déjà annotées, pas de détecter une anomalie.
- **Dérive (KS / PSI / Chi²)** : candidats honnêtes, non cliniques — dimensions et intensité des images (luminosité, contraste calculés sur les pixels), distribution des quadrants, des dents et des étiquettes.

`src/models/tabular_baseline.py --dentex` entraîne une régression logistique sur la table réelle ; les résultats sur Dev sont dans `docs/09-IMPLEMENTATION.md`. La recevabilité du volet reste à valider par l'enseignant.
