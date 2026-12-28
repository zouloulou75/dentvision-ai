# 16 — Mise en ligne sur un serveur

> État au 28/12/2026 : installation et mise en ligne automatique testées en local (vrais `nginx-proxy`, SSH et registre d'images), pas encore exécutées sur le serveur.

L'application s'ajoute à un serveur qui héberge déjà d'autres sites derrière `nginx-proxy` et `acme-companion`. Ces sites ne sont ni modifiés ni redémarrés. La page est réservée à l'équipe et à l'enseignant : HTTPS et mot de passe.

## Ce qu'il faut
- Linux x86-64, Docker avec Compose, 2 processeurs, 10 Go de disque libres.
- 1,5 Go de mémoire libre en usage normal. Chaque version de l'API est limitée à 1,2 Go.
- Un nom de domaine qui mène au serveur (enregistrement DNS de type A).

## Installation
**1. Sur le PC**, envoyer les trois modèles (34 Mo). Ils ne sont pas dans Git, et `dvc pull` demanderait un jeton DagsHub sur le serveur.

```bash
tar czf /tmp/modeles.tar.gz models/yolo/best.pt models/yolo_teeth/best.pt models/tabular/model.joblib
scp /tmp/modeles.tar.gz ubuntu@dentvision.example.com:
```

**2. Sur le serveur**, dans le dossier qui a reçu l'archive :

```bash
git clone https://github.com/zouloulou75/dentvision-ai.git
cd dentvision-ai
tar xzf ../modeles.tar.gz
sudo infra/server/deploy.sh dentvision.example.com
```

Le script vérifie d'abord les modèles, `nginx-proxy` et le nom de domaine, et s'arrête sans rien changer si l'un manque. Il demande ensuite un nom d'utilisateur et un mot de passe, construit l'image, démarre l'application et attend le certificat HTTPS. Si la page s'ouvre sans mot de passe, il la ferme.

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
| Mettre à jour à la main, ou après un changement de configuration (coupure de quelques secondes) | `git pull && sudo infra/server/deploy.sh dentvision.example.com` |
| Changer le mot de passe | supprimer `infra/proxy/htpasswd`, puis la commande ci-dessus |
| Voir l'état | `docker compose ps`, ou l'adresse `/health` |
| Voir les erreurs | `docker compose logs --tail 50` |
| Arrêter et retirer | `docker compose down` |

Relancer aussi le script si `nginx-proxy` a été recréé : il peut perdre le réglage qui autorise les fichiers de plus de 1 Mo.

Grafana et Prometheus ne sont pas démarrés sur le serveur, pour économiser environ 400 Mo. Au besoin : `docker compose up -d prometheus grafana`, puis, depuis le PC, `ssh -L 3000:localhost:3000 ubuntu@dentvision.example.com` et http://localhost:3000.

## Essai local du 28/12/2026
Un `nginx-proxy` et un autre site tournaient à côté, comme sur le serveur.

| Essai | Résultat |
|---|---|
| Autre site pendant l'installation | 105 visites sur 105 réussies |
| Page et `/detect` sans mot de passe, ou avec un mauvais | refusés (401) |
| Radiographie de 3,7 Mo avec le mot de passe | dents 38, 28 et 18 trouvées |
| Quatre images de 40 millions de pixels en même temps | l'API manque de mémoire et redémarre seule en 4 s ; autre site : 47 visites sur 47 réussies |
| Bascule Blue/Green et retour arrière | réussis |
| Trois mises en ligne ou retours arrière et cinq versions en panne, avec un visiteur permanent | 260 visites sur 260 réussies |
| Version qui ne démarre pas, n'a pas ses modèles ou n'analyse plus d'image | jamais mise en ligne |
| Modèle en attente d'approbation pendant une mise en ligne | pas mis en ligne |
| Autres ordres avec la clé de GitHub : commande, tunnel, Docker | refusés |

## Limites
- **Un seul mot de passe partagé** : pas de compte par personne, pas de blocage après plusieurs essais. Le choisir long.
- **Radiographies de patients** : ne pas en envoyer. L'image est traitée en mémoire et n'est pas enregistrée, mais ce prototype n'a pas été vérifié pour des données de santé réelles, et ce n'est pas un dispositif médical.
- **Licence** : l'accès réservé suit l'option « démonstration non exposée publiquement » de [docs/14](14-LICENCES.md). L'ouvrir à tous demande d'abord de choisir la licence du dépôt.
- **Retour arrière d'une seule version** : pour revenir plus loin, annuler le commit dans `main` (`git revert`).
- **Une seule machine** : si elle s'arrête, l'application s'arrête.
