# 16 — Mise en ligne sur un serveur

> État au 28/12/2026 : configuration testée en local avec un vrai `nginx-proxy`, pas encore exécutée sur le serveur.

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

## Ensuite
| Besoin | Commande, dans `dentvision-ai` |
|---|---|
| Mettre à jour | `git pull && sudo infra/server/deploy.sh dentvision.example.com` |
| Changer le mot de passe | supprimer `infra/proxy/htpasswd`, puis relancer le script |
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

## Limites
- **Un seul mot de passe partagé** : pas de compte par personne, pas de blocage après plusieurs essais. Le choisir long.
- **Radiographies de patients** : ne pas en envoyer. L'image est traitée en mémoire et n'est pas enregistrée, mais ce prototype n'a pas été vérifié pour des données de santé réelles, et ce n'est pas un dispositif médical.
- **Licence** : l'accès réservé suit l'option « démonstration non exposée publiquement » de [docs/14](14-LICENCES.md). L'ouvrir à tous demande d'abord de choisir la licence du dépôt.
- **Une seule machine** : si elle s'arrête, l'application s'arrête.
