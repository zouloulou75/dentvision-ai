# 10 — Taxonomies DENTEX : validation et test

> Document de traçabilité, sans affirmation clinique. **Aucune correspondance entre les étiquettes de test et les classes de validation n'est validée.** Chiffres issus de `python -m src.data.build_inventory` (24/11/2026).

## 1. Validation : 4 classes de diagnostic (vérifiées dans les fichiers)
Source : `categories_3` de `validation_triple.json` (format COCO à 3 niveaux).

| id | Classe | Annotations | Images |
|---|---|---|---|
| 0 | Impacted | 40 | 16 |
| 1 | Caries | 101 | 37 |
| 2 | Periapical Lesion | 9 | 7 |
| 3 | Deep Caries | 32 | 20 |

- Chaque annotation porte aussi un quadrant (`categories_1`, 1–4) et un numéro de dent (`categories_2`, 1–8), soit une dent en numérotation FDI.
- 3 dents portent deux diagnostics différents (val_14 dent 37, val_18 dent 46, val_28 dent 36) : les deux annotations sont conservées.
- 4 images n'ont aucune annotation (val_17, val_23, val_26, val_29) : cela ne signifie pas « dents saines ».
- Le split d'entraînement (`quadrant-enumeration-disease`, 705 images, 3 529 annotations) utilise exactement ces 4 classes : entraînement et validation sont comparables, le test ne l'est pas.

## 2. Test : 8 étiquettes en turc (LabelMe)
Format `<code>-<nom>-<dent FDI>` ; le code 4 n'apparaît jamais. 247 fichiers LabelMe 4.5.5 et 3 fichiers 3.16.7.

| Code | Étiquette | Traduction littérale (non vérifiée) | Nature apparente (hypothèse) | Annotations | Images |
|---|---|---|---|---|---|
| 0 | saglam | sain | état, absence de pathologie | 91 | 3 |
| 1 | çürük | carie | pathologie | 747 | 226 |
| 2 | küretaj | curetage | acte thérapeutique | 265 | 81 |
| 3 | kanal | (traitement de) canal | acte thérapeutique | 161 | 88 |
| 5 | çekim | extraction | acte ou indication (ambigu) | 29 | 21 |
| 6 | gömülü | incluse / enclavée | position ou pathologie | 221 | 91 |
| 7 | lezyon | lésion | pathologie, localisation non précisée | 75 | 55 |
| 8 | kırık | fracture | pathologie ou état | 11 | 11 |

Plusieurs étiquettes sur une même dent : 55 dents (112 annotations). Combinaisons les plus fréquentes : `3-kanal + 7-lezyon` (18 dents), `1-çürük + 2-küretaj` (12), `1-çürük + 3-kanal` (6), `5-çekim + 7-lezyon` (6). Deux dents portent deux fois `1-çürük` (doublon possible, à vérifier).

## 3. Équivalences : aucune n'est vérifiée
Les candidats ci-dessous sont des **hypothèses à soumettre à un expert**, pas une correspondance utilisée par le code.

| Étiquette test | Candidat éventuel en validation | Statut | Raison |
|---|---|---|---|
| 1-çürük | Caries **ou** Deep Caries | non vérifié | la validation distingue la profondeur, le test non |
| 6-gömülü | Impacted | non vérifié | traduction plausible, définition d'annotation inconnue |
| 7-lezyon | Periapical Lesion | non vérifié | « lésion » est générique ; la localisation périapicale n'est pas indiquée |
| 0-saglam | aucun | sans équivalent | DENTEX n'annote pas les dents saines |
| 2-küretaj | aucun | sans équivalent | acte thérapeutique, pas un diagnostic DENTEX |
| 3-kanal | aucun | sans équivalent | acte thérapeutique, pas un diagnostic DENTEX |
| 5-çekim | aucun | sans équivalent | acte ou indication d'extraction |
| 8-kırık | aucun | sans équivalent | fracture absente de la taxonomie DENTEX |

En sens inverse, **Deep Caries** n'a pas d'étiquette dédiée dans le test.
**Conclusion : aucune des 8 étiquettes de test n'a d'équivalent vérifié.**

## 4. Pourquoi une évaluation directe est actuellement invalide
1. **Espaces d'étiquettes différents** (4 contre 8) : un modèle à 4 classes ne peut pas prédire « canal », « curetage » ou « sain », et 5 étiquettes de test n'ont aucun candidat.
2. **Granularité différente** : une prédiction « Deep Caries » face à une vérité « çürük » ne peut être jugée juste ou fausse sans règle validée.
3. **Sémantique différente** : le test mêle diagnostics, actes thérapeutiques et dents saines, souvent sur la même dent (ex. `3-kanal + 7-lezyon`).
4. **Couverture incomplète** : `0-saglam` ne couvre que 3 images ; une dent non annotée n'est pas pour autant saine, donc les faux positifs ne peuvent pas être comptés de façon fiable.
5. **Protocole inconnu** : provenance, guide d'annotation, annotateurs et sens du code 4 absent ne figurent pas dans les fichiers.
6. **Résultat non interprétable** : une mAP ou un rappel calculés au travers d'une correspondance non validée mesureraient autant la correspondance que le modèle.

## 5. Validation experte nécessaire avant toute évaluation croisée
1. Obtenir de la source du jeu de test sa provenance, son protocole d'annotation et la définition de chaque code, y compris le code 4 absent.
2. Faire traduire et définir les 8 étiquettes par un(e) chirurgien(ne)-dentiste lisant le turc.
3. Faire rédiger et signer une table de correspondance par au moins un(e) chirurgien(ne)-dentiste ou radiologue dentaire. Pour chaque étiquette : équivalent complet, partiel ou aucun.
4. Fixer une règle explicite pour `çürük` face à Caries / Deep Caries, ou réannoter.
5. Réannoter un échantillon du test selon le protocole DENTEX par deux experts indépendants et mesurer leur accord (kappa de Cohen, F1 inter-annotateurs) avant d'en faire une référence.
6. Consigner la décision dans `docs/08-RISQUES-DECISIONS.md`.

Jusque-là, le jeu de test sert uniquement à l'audit, à l'inventaire et à la démonstration du pipeline : **aucune métrique de performance n'est calculée dessus**.

## 6. Ce que fait le code
- `src/data/convert_to_yolo.py` n'accepte que les 4 classes vérifiées et refuse tout fichier dont `categories_3` diffère.
- `src/data/audit_dentex.py` et `src/data/build_inventory.py` conservent les étiquettes de test telles quelles. Les traductions de `TURKISH_GLOSSARY` sont indicatives, affichées dans l'audit et jamais utilisées pour convertir une étiquette.
- Les graphiques affichent les lettres turques sans diacritiques (limite de la police), sans changer l'étiquette.
