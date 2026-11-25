# 12 — Faisabilité d'un dataset tabulaire dérivé des radiographies

> Mesures réelles du 24/11/2026 : `python -m src.data.tabular_features` (`reports/tabular_feasibility.json`, table `data/processed/tabular/annotation_features.csv`). **Aucun modèle n'a été entraîné.** Le dataset n'est **pas** déclaré conforme aux exigences du guide.

## Conclusion : **FAISABLE SOUS CONDITIONS**
Le volume brut dépasse 2 000 lignes et les familles de variables demandées existent. En revanche, les unités indépendantes ne sont que 677. Les variables propres à la dent ne sont disponibles en production qu'avec un mécanisme d'obtention indépendant de la vérité terrain. Les caractéristiques globales seules ne permettent pas de prédire un diagnostic par dent.

## 1. Construction étudiée
Une ligne par annotation (un diagnostic sur une dent), uniquement sur les 677 radiographies d'entraînement retenues (partitions train / dev de `data/splits/`) :
- **globales** (identiques pour toutes les lignes d'une radiographie) : `image_width`, `image_height`, `img_mean_intensity`, `img_std_intensity`, `img_entropy`, `img_contrast` (percentiles 5–95), `img_sharpness` (variance du laplacien) ;
- **région annotée** (boîte de vérité terrain) : mêmes statistiques préfixées `roi_` ;
- **géométrie** : largeur, hauteur et centre relatifs de la boîte ;
- **catégorielles** : `quadrant` (1–4), `tooth_number` (1–8) ;
- **cible** : `diagnosis` (4 classes) ; **groupe** : `file_name`.

## 2. Résultats mesurés
| Critère | Valeur | Lecture |
|---|---|---|
| Lignes | 3 521 (train 2 752, dev 769) | ≥ 2 000 en volume brut |
| Radiographies (unités indépendantes) | **677** (train 537, dev 140) | < 2 000 ; aucun identifiant patient |
| Lignes par radiographie | min 1, médiane 5, max 23 | forte dépendance intra-image |
| Dents / dents à plusieurs diagnostics | 3 448 / **71** (144 lignes) | mêmes variables, cibles différentes |
| Classes | Caries 2 184, Impacted 604, Deep Caries 575, Periapical Lesion 158 | déséquilibre **13,8 : 1** |
| Valeurs manquantes | aucune | — |
| Corrélations ≥ 0,8 | `roi_entropy`–`roi_std_intensity` 0,87 ; `roi_contrast`–`roi_std_intensity` 0,81 | redondance : garder une seule de ces variables |
| Part de variance entre radiographies | globales 0,89 à 1,0 ; ROI 0,53 à 0,86 ; géométrie 0,27 à 0,53 | les globales ne varient qu'entre images |
| Variables numériques / catégorielles | 16 / 2 | effectifs du guide atteints *sur le papier* |

## 3. Analyse des contraintes
- **Indépendance.** Les 3 521 lignes ne sont pas 3 521 observations indépendantes. Le partitionnement doit être groupé par radiographie (déjà le cas : partitions de `data/splits/`, option `--group file_name` de `tabular_baseline.py`). L'effectif statistique réel se rapproche de 677.
- **Target leakage et disponibilité à l'inférence.**
  - Les variables globales sont disponibles en production, sans vérité terrain.
  - Les variables `roi_*`, la géométrie, `quadrant` et `tooth_number` proviennent des **annotations expertes**. Elles ne sont légitimes en production qu'avec un mécanisme indépendant : (a) les boîtes et numéros fournis par un détecteur et un modèle de numérotation, avec leurs erreurs ; ou (b) une région et un numéro de dent **saisis par le praticien** (mode « second avis sur la dent sélectionnée »).
  - Sans (a) ni (b), il ne reste que les 7 variables globales et **aucune catégorielle** : critère des 2 catégorielles non satisfait.
- **Caractéristiques globales répétées par dent.** Elles sont constantes au sein d'une image : elles ne distinguent pas deux diagnostics d'une même radiographie. Ce n'est **pas** une représentation pertinente pour un diagnostic par dent. Elles restent utiles pour surveiller la dérive d'acquisition (KS / PSI).
- **Dents à plusieurs diagnostics.** 71 dents ont des variables identiques et des cibles différentes. Pour un modèle multiclasse, il faut les exclure (3 377 lignes restantes) ou passer à une formulation multi-label ; aucune fusion silencieuse.
- **Biais de sélection.** Une ligne n'existe que si un expert a annoté une anomalie ; il n'y a pas de classe « saine ». Le modèle ne peut que départager les 4 diagnostics d'une anomalie déjà localisée.
- **Déséquilibre.** Imposer des métriques macro (macro-F1, balanced accuracy, ROC-AUC multiclasse one-vs-rest) et une pondération des classes.

## 4. Conditions pour déclarer le volet tabulaire recevable
1. Accord explicite de l'enseignant sur l'unité d'observation (annotation, groupée par radiographie) malgré 677 unités indépendantes.
2. Choix et documentation du mécanisme d'obtention des variables de dent à l'inférence (détecteur ou saisie du praticien).
3. Exclusion ou traitement multi-label des 71 dents à plusieurs diagnostics.
4. Partitionnement groupé par radiographie, évaluation finale sur la validation officielle (182 annotations, 4 classes).
5. Retrait des variables redondantes (`roi_entropy` ou `roi_contrast`).

## 5. Modèles et métriques prévus (Mission 3B, non exécutés)
- Logistic Regression et Random Forest : disponibles (scikit-learn installé).
- XGBoost et LightGBM : **non installés** ; ils nécessitent une autorisation d'installation.
- Métriques : macro-F1, balanced accuracy, ROC-AUC multiclasse, précision et rappel par classe, sur un split groupé.

## 6. Mission 3B.1 — comparaison de trois approches (mesures du 24/11/2026)
| Critère | A. Caractéristiques globales | B. Régions dentaires obtenues indépendamment | C. Deux étapes : localisation puis classification |
|---|---|---|---|
| Observations étiquetées | 677 radiographies (cible image) ; 3 521 lignes par dent, mais seulement 677 vecteurs distincts | 3 377 dents à diagnostic unique (3 448 dents − 71 multi-diagnostics) | identiques à B pour l'entraînement ; à l'inférence, chaque détection devient une ligne |
| Radiographies sources | 677 | 677 | 677 (+ 634 du sous-ensemble `quadrant_enumeration` pour la numérotation) |
| Variables numériques | 7 globales | 16 : ROI (5) + géométrie (4) + globales (7), dont 2 redondantes | 16, calculées sur les boîtes prédites |
| Variables catégorielles | **0** réellement disponible | `quadrant`, `tooth_number` (2) | `quadrant`, `tooth_number` issus d'un modèle de numérotation |
| Disponibles en production | oui | oui, **si** la région et le numéro viennent du praticien (saisie) ou d'un modèle indépendant | oui, entièrement automatique une fois les modèles entraînés |
| Risque de target leakage | faible | moyen : entraînement sur boîtes de vérité terrain, inférence sur boîtes saisies ou détectées (décalage à mesurer) | faible si l'évaluation se fait sur les boîtes détectées ; le modèle de numérotation ne doit pas voir les 249 radiographies communes de dev/benchmark ni les doublons validation/test (18/85) |
| Diagnostics multiples | non représentables par dent | 71 dents exclues ou multi-label | chaque détection classée séparément ; ambiguïté de la vérité terrain inchangée |
| Complexité | faible | moyenne (formulaire de saisie) à élevée (modèle de numérotation) | élevée ; dépend des résultats YOLO (Mission 3B) |
| Conformité académique potentielle | **non** (677 observations, 0 catégorielle) | **possible** : ≥ 2 000 lignes, 16 numériques, 2 catégorielles, si l'enseignant accepte des observations groupées par radiographie | même condition que B, plus cohérente avec le volet vision |

### Recommandation à soumettre à l'enseignant
1. **Retenir B en mode « second avis sur une dent sélectionnée »** : le praticien sélectionne la région et indique le numéro de dent. Les 2 variables catégorielles sont alors légitimement disponibles à l'inférence, et 3 377 observations étiquetées (677 radiographies) sont exploitables sans données inventées.
2. **Faire évoluer vers C** après la Mission 3B, quand les boîtes YOLO pourront remplacer la sélection manuelle, et évaluer sur des boîtes détectées.
3. **Questions à poser** : des observations groupées par radiographie (677 unités indépendantes) sont-elles acceptées au regard du seuil de 2 000 lignes ? L'exclusion des 71 dents multi-diagnostics est-elle acceptable ?
4. **Plan B** en cas de refus : un jeu tabulaire distinct, conforme et documenté, en gardant DENTEX pour le volet vision.
