# 08 — Registre des risques et décisions

| Risque | Gravité | Mesure |
|---|---|---|
| Ambiguïté sur la portée de la validation | Élevée | Documenter si images + table dérivée répondent aux critères |
| Licence ou restrictions de réutilisation | Critique | Lire les licences exactes avant diffusion |
| Données trop lourdes pour GitHub Actions | Élevée | CI sur fixtures légères, entraînement sur serveur |
| Classes déséquilibrées | Élevée | Métriques par classe, validation indépendante |
| Fuite train/test | Critique | Split par patient/image selon métadonnées |
| Drift image mal mesuré | Élevée | Features justifiées, suivi séparé de qualité image |
| Modèle utilisé comme diagnostic clinique | Critique | Avertissement, contrôle humain, pas d'usage médical |
| Délais MLOps dépassés | Élevée | Baseline et chaîne DVC/CI dès S2 |

## Journal de décisions
- **D001** — Sujet DentVision AI : validé par l’enseignant selon l’équipe le 24/11/2026.
- **D002** — Dataset candidat : DENTEX ; statut : audit et licence en attente.
- **D003** — Méthode de dérive : KS/Chi²/PSI sur caractéristiques à définir ; statut : en attente.

- **D004** — Deux volets retenus : vision radiographique et analyse tabulaire, avec audit de conformité restant à réaliser.
- **D005** (24/11/2026) — Archives DENTEX conservées compressées dans `data/raw/dentex/` et auditées en lecture seule (`src/data/audit_dentex.py`). La copie extraite `src/data/raw/` (1,2 Go) est ignorée par Git et Docker et peut être supprimée.
- **D006** (24/11/2026) — Aucun entraînement tant que le split d'entraînement officiel n'est pas disponible et que la correspondance entre les taxonomies de validation (4 classes) et de test (8 étiquettes) n'est pas validée.
- **D007** (24/11/2026) — Conversion COCO → YOLO : uniquement les 4 classes de diagnostic vérifiées ; une ligne par annotation (plusieurs diagnostics sur une dent conservés, jamais fusionnés) ; images sans annotation exclues car une absence d'étiquette n'est pas une preuve de dent saine ; toute annotation invalide est rejetée et rapportée, jamais corrigée. La conversion de la validation sert uniquement à vérifier le pipeline.
- **D008** (24/11/2026) — Aucune correspondance automatique entre les étiquettes turques du test et les classes DENTEX ; validation experte requise (`docs/10-DATASET-TAXONOMY.md`).
- **D009** (24/11/2026) — Split d'entraînement reçu (`training_data.zip`). Entraînement uniquement sur `quadrant-enumeration-disease` (705 images, seules à porter des diagnostics) ; images identiques à la validation ou au test exclues (`--exclude-identical-to`, 1 image : `train_332.png`) ; sous-ensembles `quadrant`, `quadrant_enumeration` et `unlabelled` non utilisés (ils contiennent des images de validation et de test). D006 est levée pour la disponibilité des données ; la taxonomie du test reste non validée.
- **D010** (24/11/2026) — Environnement ML recommandé : Python 3.12 dans un venv dédié (Python système inchangé) ; pile résolue identique sur 3.12, 3.13 et 3.14 ; Python 3.11 inutile. Installation lourde en attente d'autorisation.
- **D011** (24/11/2026) — Partition 537 / 140 par radiographie, stratification multilabel, seed 42 ; quasi-doublons au seuil dHash 12 (calibré) ; validation officielle = benchmark final uniquement.
- **D012** (24/11/2026) — Augmentations anatomiquement sûres uniquement ; flipud, mosaic, mixup et copy-paste refusés par la validation de configuration.
- **D013** (24/11/2026) — MLflow : alias `candidate` à l'enregistrement ; `champion` uniquement avec un approbateur nommé et des objectifs atteints ; aucune promotion automatique.
- **D014** (24/11/2026) — Licence DENTEX retenue : CC BY-NC-SA 4.0 (la plus restrictive des deux sources officielles). Transfert vers une plateforme tierce et licence des poids YOLO : décisions humaines en attente.
- **D015** (24/11/2026) — Volet tabulaire jugé « faisable sous conditions » (677 unités indépendantes, variables de dent à obtenir indépendamment à l'inférence).
- **D016** (24/11/2026) — Dépôt Git local initialisé (`main`), sans commit ni remote ; présentation `.pptx` exclue de Git car elle contient une radiographie DENTEX.
- **D017** (24/11/2026) — Couple figé torch 2.14.1 + torchvision 0.29.1 (CPU) ; profils de dépendances séparés ; verrouillage par empreintes (`requirements/smoke-cpu.lock.txt`).
- **D018** (24/11/2026) — Seuil disque : aucune opération ne doit laisser moins de 3 Go libres.
- **D019** (24/11/2026) — Recommandation tabulaire : approche B (région et numéro de dent saisis par le praticien), évolution vers C ; à valider par l'enseignant.
- **D020** (27/12/2026, **proposition à valider par l'enseignant**) — Champion tabulaire : macro-F1 ≥ 0,50 et rappel des lésions périapicales ≥ 0,70 sur Dev, plus un approbateur nommé (D013). Seuils proposés après lecture des résultats Dev. Objectifs YOLO inchangés et non atteints : pas de champion YOLO.
