# 16 — Mise en ligne sur un serveur

> État au 28/12/2026 : le site est installé sur le serveur. Chaque fusion dans `main` le met à jour, et le retour arrière a été essayé en réel.

L'application s'ajoute à un serveur qui héberge déjà d'autres sites derrière `nginx-proxy` et `acme-companion`. Ces sites ne sont ni modifiés ni redémarrés. Le site est en HTTPS et ouvert à tous, sans mot de passe, avec des [limites par visiteur](#un-site-ouvert-à-tous).

## Ce qu'il faut
- Linux x86-64, Docker avec Compose, 2 processeurs, 10 Go de disque libres.
- 1,5 Go de mémoire libre en usage normal. Chaque version de l'API est limitée à 1,2 Go.
- Un nom de domaine qui mène au serveur (enregistrement DNS de type A).

## Installation
**1. Sur le PC**, envoyer les trois modèles et le VAE facultatif, qui signale les radiographies inhabituelles (42 Mo). Ils ne sont pas dans Git, et `dvc pull` demanderait un jeton DagsHub sur le serveur.

```bash
tar czf /tmp/modeles.tar.gz models/yolo/best.pt models/yolo_teeth/best.pt models/tabular/model.joblib models/vae/vae.pt
scp /tmp/modeles.tar.gz ubuntu@dentvision.example.com:
```

**2. Sur le serveur**, dans le dossier qui a reçu l'archive :

```bash
git clone https://github.com/zouloulou75/dentvision-ai.git
cd dentvision-ai
tar xzf ../modeles.tar.gz
sudo infra/server/deploy.sh dentvision.example.com
```

Sur un serveur déjà installé, copier `models/vae/vae.pt` au même endroit avant une mise en ligne : il est lu au démarrage de l'API. Sans lui, l'application fonctionne et ne contrôle que les proportions.

Le script vérifie d'abord les trois modèles, `nginx-proxy` et le nom de domaine, et s'arrête sans rien changer si l'un manque. Il construit ensuite l'image, démarre l'application et attend le certificat HTTPS.

## Un site ouvert à tous
| Protection | Réglage |
|---|---|
| Radiographies | 30 par minute et par visiteur, ce que le serveur peut analyser, dont 15 d'un coup ([limits.conf](../infra/proxy/limits.conf)) |
| Seconds avis | 120 par minute et par visiteur, dont 60 d'un coup |
| Mémoire | une seule analyse à la fois, les autres attendent leur tour (20 au plus) ; images de 16 millions de pixels et 20 Mo au plus (la plus grande radiographie DENTEX a 4,7 millions de pixels) |
| Prédictions en JSON (`/predict`) | 1 Mo au plus (1 000 dents en font 0,4), comptées avec les radiographies : un seul message de 24 Mo arrêtait l'application, faute de mémoire |
| Pages | jamais limitées, et rapides même quand des analyses attendent |
| `/metrics`, Prometheus, Grafana | fermés au public |

Au-delà, la page affiche « Trop de demandes en ce moment ». Les personnes connectées au même réseau Wi-Fi ont la même adresse et partagent ces limites : c'est à savoir pour une démonstration en salle.

## Mise en ligne automatique
Une fois le serveur installé, chaque fusion dans `main` met l'application en ligne sans intervention.

```mermaid
flowchart LR
    M[Fusion<br/>dans main] --> T[Lint et tests] --> I[Image Docker<br/>publiée sur GHCR] --> S[Nouvelle version<br/>démarrée à côté]
    S --> E{Modèles chargés,<br/>image analysée ?}
    E -->|oui| B[Les visiteurs passent<br/>à la nouvelle version]
    E -->|non| R[Les visiteurs gardent<br/>l'ancienne, GitHub alerte]
```

- **Sans coupure** : la nouvelle version démarre dans la couleur inactive (Blue/Green). L'ancienne continue de tourner.
- **Retour arrière** en quelques secondes : sur GitHub, Actions > Deployment > Run workflow > `rollback`.
- **Le modèle ne change jamais avec le code.** Changer de modèle demande toujours une approbation humaine ([docs/09](09-IMPLEMENTATION.md)).
- **La configuration du serveur** (Compose, nginx, scripts) ne change pas seule non plus, pour protéger les autres sites : `git pull`, puis relancer `deploy.sh`.

| Réglage sur GitHub | Emplacement | Valeur |
|---|---|---|
| `DEPLOY_KEY` | secret de l'environnement `production` | clé SSH privée, dont la partie publique est [github.pub](../infra/server/github.pub) |
| `DEPLOY_KNOWN_HOST` | variable de l'environnement `production` | résultat de `ssh-keyscan -t ed25519 dentvision.example.com` |
| `DEPLOY_HOST` | variable du dépôt, à créer **après** l'installation | le nom de domaine ; sans elle, l'image est publiée mais rien n'est mis en ligne |

L'environnement `production` n'accepte que la branche `main`. Sur le serveur, cette clé ne peut demander que deux choses : mettre en ligne une version ou revenir en arrière ([release.sh](../infra/server/release.sh)). Elle n'ouvre ni terminal, ni Docker, ni les autres sites.

## Ensuite
| Besoin | Commande, dans `dentvision-ai` |
|---|---|
| Mettre à jour l'application | rien : une fusion dans `main` suffit |
| Appliquer un changement de `infra/proxy/` (coupure d'environ 1 seconde) | `git pull && sudo docker compose up -d --force-recreate proxy` |
| Tout réinstaller, par exemple après un changement de Compose (coupure d'environ 15 secondes) | `git pull && sudo infra/server/deploy.sh dentvision.example.com` |
| Voir l'état | `docker compose ps`, ou l'adresse `/health` |
| Voir les erreurs | `docker compose logs --tail 50` |
| Arrêter et retirer | `docker compose down` |

Relancer aussi le script si `nginx-proxy` a été recréé : il peut perdre le réglage qui autorise les fichiers de plus de 1 Mo.

Grafana et Prometheus ne sont pas démarrés sur le serveur, pour économiser environ 400 Mo. Au besoin : `sudo docker compose up -d prometheus grafana`, puis, depuis le PC, `ssh -L 3000:localhost:3000 ubuntu@dentvision.example.com` et http://localhost:3000.

## Essais du 28/12/2026
**Sur le serveur**, avec un visiteur permanent : mise en ligne depuis GitHub en 2 minutes (181 visites sur 181 réussies), retour arrière en 10 secondes (38 sur 38).

**En local**, avec un vrai `nginx-proxy` et un autre site à côté :

| Essai | Résultat |
|---|---|
| Autre site pendant l'installation | 105 visites sur 105 réussies |
| Radiographie de 3,7 Mo | dents 38, 28 et 18 trouvées |
| Vingt-cinq visiteurs qui importent une radiographie en même temps | 21 servis, le dixième après 25 secondes et le dernier après 47 ; 4 invités aussitôt à réessayer ; pages toujours rapides |
| Huit images de 16 millions de pixels et quatre radiographies en même temps | toutes analysées, sans arrêt |
| Vingt imports d'un coup par un visiteur | 16 acceptés, 4 refusés ; il ouvre encore les pages, et un autre visiteur n'est pas gêné |
| Visiteur limité qui envoie une fausse adresse | toujours refusé |
| Message JSON de 24 Mo | refusé aussitôt, pages toujours rapides |
| Bascule Blue/Green et retour arrière | réussis |
| Trois mises en ligne ou retours arrière et cinq versions en panne, avec un visiteur permanent | 260 visites sur 260 réussies |
| Version qui ne démarre pas, n'a pas ses modèles ou n'analyse plus d'image | jamais mise en ligne |
| Modèle en attente d'approbation pendant une mise en ligne | pas mis en ligne |
| Autres ordres avec la clé de GitHub : commande, tunnel, Docker | refusés |

## Limites
- **Pas de compte** : tout le monde a les mêmes droits. Les limites protègent d'un visiteur trop gourmand, pas d'une attaque organisée depuis de nombreuses adresses.
- **Radiographies de patients** : ne pas en envoyer avec un nom. L'image est analysée puis effacée, jamais enregistrée, mais ce prototype n'a pas été vérifié pour des données de santé réelles, et ce n'est pas un dispositif médical.
- **Licence** : un service public qui utilise YOLO doit respecter l'AGPL-3.0. Le code est sous cette licence, et chaque page donne le lien vers le code source ([docs/14](14-LICENCES.md)).
- **Retour arrière d'une seule version** : pour revenir plus loin, annuler le commit dans `main` (`git revert`).
- **Une seule machine** : si elle s'arrête, l'application s'arrête.
