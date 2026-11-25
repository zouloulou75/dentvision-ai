# 04 — Protocole scientifique et évaluation

## Hypothèse
Un modèle de vision peut localiser certaines anomalies annotées sur radiographies panoramiques. **Cette hypothèse ne garantit aucune utilité clinique**.

## Comparaison
- Baseline : détecteur léger pré-entraîné puis fine-tuné si les données le permettent.
- Challenger : autre configuration/architecture ou stratégie d'augmentation.
- Mesures : mAP@0.5, mAP@0.5:0.95, rappel et précision par classe, faux positifs par image, latence.

## Prévenir la fuite de données
- Respecter les splits officiels quand ils existent.
- Si identifiants patients disponibles, séparer les patients entre train/val/test.
- Ne jamais faire passer des crops ou augmentations de la même radiographie entre train et test.
- Ne pas utiliser le jeu de test pour sélectionner les hyperparamètres.
- Ne pas présumer qu'une dent sans annotation est saine.

## Analyse d'erreurs
- Cas faux positifs / faux négatifs.
- Performances par catégorie, taille de lésion, qualité d'image si mesurable.
- Vérification de l'impact des transformations de luminosité/contraste.

## Explicabilité
Les bounding boxes montrent les prédictions, pas les raisons causales. Grad-CAM ne convient pas automatiquement à tous les détecteurs ; choisir une méthode adaptée et en expliciter les limites.

## Livrable
`reports/model_card.md` : provenance, limites, métriques, biais connus, usages interdits.

## Mission 3A — stratégie de partition et d'expérimentation
- **Unité** : la radiographie, jamais l'annotation. Training 537 / développement 140 (cible indicative 542 / 135 ; écart dû à la priorité donnée à l'équilibre des classes). Seed 42.
- **Stratification** multilabel itérative (Sechidis 2011) sur la présence des 4 classes ; part de chaque classe en développement entre 19,8 et 20,1 % des radiographies concernées.
- **Doublons** : exacts (CRC32 + taille) et quasi-doublons (dHash 256 bits, distance de Hamming ≤ 12) regroupés dans une même partition, jamais supprimés.
- **Calibration du seuil** sur des radiographies réelles : ré-encodage JPEG, redimensionnement 50 %, luminosité ± 10 %, contraste ± 15 % → distance ≤ 5 ; deux radiographies distinctes → ≥ 37 ; recadrage 2 % ou rotation 2° → jusqu'à 34 (non détectés, limite documentée).
- **Évaluation** : partition dev pour le réglage ; validation officielle (46 radiographies annotées, 182 annotations) une seule fois en fin de projet ; test officiel inutilisé.
- **Patients** : aucun identifiant ; la séparation par patient n'est pas garantie.
- **Augmentations** retenues (`configs/yolo_baseline.yaml`) : luminosité ± 20 %, rotation ± 3°, translation 5 %, échelle ± 20 %. **Refusées par le code** : retournement vertical, mosaic, mixup, copy-paste (anatomie altérée). Le retournement horizontal est désactivé : il inverse la latéralité FDI et les marqueurs R/L.
- **Expériences** : YOLO11n (baseline), YOLO11s (comparaison), YOLO11m (seulement avec un GPU d'au moins 15 Go) ; imgsz 640, 50 époques, patience 10.
- **Métriques** préparées : précision, rappel, F1, mAP@50, mAP@50:95, AP par classe, matrice de confusion, courbes PR, courbes d'apprentissage, latence moyenne et p95. **Objectifs académiques, non des résultats** : mAP@50 ≥ 0,80 ; mAP@50:95 ≥ 0,50 ; rappel ≥ 0,85 ; précision ≥ 0,80.
