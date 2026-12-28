# 14 — Licences et conditions d'utilisation (vérifiées le 24/11/2026)

> Relevé à partir des sources officielles consultées le 24/11/2026. Ce document n'est pas un avis juridique ; toute autorisation non confirmée est marquée **non vérifiée**.

## 1. Dataset DENTEX
| Source officielle | Ce qu'elle indique |
|---|---|
| Zenodo, dépôt 7812323 (DOI 10.5281/zenodo.7812323), « DENTEX CHALLENGE 2023 », version unique du 09/04/2023, accès ouvert ; fichiers `training_data.zip` (10,93 Go) et `validation_data.zip` (0,15 Go) | licence des métadonnées : **CC BY 4.0** |
| Dépôt GitHub officiel `ibrahimethemhamamci/DENTEX`, section *License* du README | « The data is provided under the **CC BY-NC-SA 4.0** License, allowing non-commercial use, sharing, and adaptation with attribution and the same license for derivative works. » Le code du dépôt est sous MIT. |

**Contradiction entre les deux sources officielles.** Par précaution, le projet applique la plus restrictive : **CC BY-NC-SA 4.0**.

| Question | Réponse retenue | Statut |
|---|---|---|
| Usage académique non commercial | autorisé par les deux licences | vérifié |
| Réutilisation des radiographies (entraînement, adaptations) | autorisée avec attribution ; adaptations sous la même licence (NC-SA) | vérifié (licence) |
| Attribution | citer les deux articles du README (Hamamci et al., 2023 : arXiv:2305.19112 et MICCAI 2023) | vérifié |
| Redistribution (dataset, labels YOLO, table tabulaire dérivés) | seulement sous CC BY-NC-SA 4.0, non commerciale, avec attribution | vérifié (licence) |
| Transfert vers Colab, Kaggle ou un serveur tiers | copie non commerciale permise par la licence ; un dataset Kaggle **public** serait une redistribution ; les conditions de la plateforme et les règles de l'établissement ne sont pas couvertes | **non vérifié** : décision humaine |
| Anonymisation et consentement des patients | non documentés dans les sources consultées | **non vérifié** |
| `test_data.zip` (LabelMe, étiquettes en turc) | absent du dépôt Zenodo 7812323 : provenance et licence inconnues | **non vérifié** |

## 2. Ultralytics (YOLO11)
| Source officielle | Ce qu'elle indique |
|---|---|
| Fichier `LICENSE` du dépôt `ultralytics/ultralytics` | GNU **AGPL-3.0** |
| README du dépôt, section *License* | deux options : AGPL-3.0 (étudiants, chercheurs) ou **Ultralytics Enterprise License** pour intégrer « Ultralytics software and AI models » dans des produits ou services sans les obligations de l'AGPL |
| PyPI, `ultralytics` 8.4.218 | `AGPL-3.0`, classifieur AGPLv3+ |

## 3. Poids pré-entraînés YOLO11 (`yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt`)
- Le README range les « AI models » sous le même double régime (AGPL-3.0 ou Enterprise).
- La licence propre aux fichiers de poids publiés n'a pas été consultée : **non vérifiée**.
- Aucun poids n'a été téléchargé pendant la Mission 3A (`allow_weights_download: false`).

## 4. Conséquences pour un déploiement futur
- **AGPL-3.0, article 13 (usage en réseau)** : servir un modèle Ultralytics via l'API FastAPI à des utilisateurs distants oblige à leur proposer le code source complet du service sous AGPL-3.0, sauf licence Enterprise. Le dépôt est sous **AGPL-3.0** depuis le 28/12/2026 ([LICENSE](../LICENSE)), et chaque page du site donne le lien vers le code source.
- **CC BY-NC-SA 4.0** : aucun usage commercial des données ni des dérivés. Le statut juridique des poids entraînés vis-à-vis du « share-alike » n'est pas tranché : **non vérifié**.
- **Clinique** : prototype académique, **pas un dispositif médical** ; aucun usage diagnostique.
- MLflow, DVC et Prefect sont sous Apache-2.0 selon leurs dépôts (non revérifié dans cette mission).

## 5. Actions humaines requises
1. Fait le 28/12/2026 : le dépôt est sous AGPL-3.0, la licence d'Ultralytics.
2. Valider avec l'enseignant ou l'établissement le transfert des radiographies vers une plateforme tierce, dans un espace **privé**.
3. Déterminer la provenance et la licence de `test_data.zip`.
4. Accepter la licence des poids avant de passer `allow_weights_download` à `true`.

## 6. Approfondissement (Mission 3B.1)
### Fichiers et licences, vérifiés par empreinte
| Fichier local | Zenodo 7812323 (CC BY 4.0) | Hugging Face `ibrahimhamamci/DENTEX` (CC BY-NC-SA 4.0, public, non restreint) |
|---|---|---|
| `training_data.zip` (10 927 391 529 o) | **identique** (MD5 `eba0c44f…`) | **identique** (SHA-256 `18b2a2db…`) |
| `validation_data.zip` (149 512 256 o) | **identique** (MD5 `b2a13267…`) | **identique** (SHA-256 `6370bb4f…`) |
| `test_data.zip` (764 834 414 o) | absent | **identique** (SHA-256 `ed396d6d…`) : **provenance établie** |
| `validation_triple.json` (64 409 o) | absent | présent, même taille (empreinte non publiée par l'API) |

- **Les mêmes octets sont publiés sous deux licences différentes** : CC BY 4.0 (Zenodo) et CC BY-NC-SA 4.0 (Hugging Face et README GitHub). Faute de clarification des auteurs, le projet applique la plus restrictive, **CC BY-NC-SA 4.0**, à tous les fichiers. Seul `test_data.zip` ne relève que de CC BY-NC-SA 4.0.
- **Poids YOLO11** : `yolo11n.pt` est publié dans la release v8.3.0 du dépôt `ultralytics/assets`, dont le `LICENSE` est l'**AGPL-3.0**. La release n'indique aucune licence distincte : les poids suivent donc la licence du dépôt qui les héberge. Ce rattachement est une lecture des documents, pas une confirmation explicite.

### AGPL-3.0 : lecture prudente
- **Usage local académique** (entraînement, évaluation, démonstration sur la machine de l'équipe, sans distribution) : l'AGPL ne crée pas d'obligation de publication ; ses obligations naissent de la **distribution** (« conveying ») ou de l'**article 13**.
- **Article 13** : il vise une version **modifiée** du programme, mise à disposition d'utilisateurs par le réseau ; il impose de leur offrir le code source correspondant. Savoir si une API FastAPI qui importe Ultralytics sans le modifier constitue une version modifiée ou une œuvre dérivée est une **question d'interprétation**, non tranchée ici.
- **Position d'Ultralytics** (README) : intégrer leurs logiciels et modèles à un produit ou service suppose soit le respect de l'AGPL-3.0, soit la licence Enterprise. C'est la position de l'éditeur, pas une conclusion juridique.
- **Option choisie par l'équipe** (28/12/2026) : publier le dépôt sous AGPL-3.0. Options écartées : limiter l'API à une démonstration non exposée publiquement ; remplacer le détecteur par une implémentation sous licence permissive.
