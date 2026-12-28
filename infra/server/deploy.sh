#!/usr/bin/env bash
# Publishes DentVision AI on a server where nginx-proxy and acme-companion already
# serve other sites, without changing these sites. Run it again after "git pull",
# or when nginx-proxy has been recreated. Steps and limits: docs/16-DEPLOIEMENT.md
# Afterwards GitHub Actions puts each new version online by itself (release.sh).
#
#   sudo infra/server/deploy.sh dentvision.example.com
set -euo pipefail
cd "$(dirname "$0")/../.."

host=${1:?usage: deploy.sh <nom de domaine>}
host=${host,,}
front=${NGINX_PROXY:-nginx-proxy}
stop() {
  echo "Arrêt : $*" >&2
  exit 1
}

# ---- checks: nothing has been changed yet if one of them fails
[ "$(id -u)" = 0 ] || stop "lancez ce script avec sudo."
for file in yolo/best.pt yolo_teeth/best.pt tabular/model.joblib; do
  [ -f "models/$file" ] || stop "models/$file manque. Copiez les modèles depuis le PC."
done
[ "$(docker inspect -f '{{.State.Running}}' "$front" 2>/dev/null)" = true ] ||
  stop "le conteneur $front ne tourne pas."
# Let's Encrypt blocks for a while a name that does not lead to the server
address=$(getent ahostsv4 "$host" | awk 'NR == 1 {print $1}' || true)
hostname -I | tr ' ' '\n' | grep -qxF "${address:-absent}" ||
  stop "$host ne mène pas à ce serveur (DNS)."

# This script rebuilds the application from this folder: never an older version than
# the one GitHub Actions has put online
online=$(curl -s --max-time 5 "http://127.0.0.1:${DENTVISION_PROXY_PORT:-8000}/health" |
  grep -oE '"version":"[0-9a-f]{40}"' | cut -d '"' -f 4 || true)
[ -z "$online" ] || git merge-base --is-ancestor "$online" HEAD 2> /dev/null ||
  stop "la version en ligne est plus récente que ce dossier. Faites d'abord : git pull"

# ---- password, asked once
if [ ! -s infra/proxy/htpasswd ]; then
  read -rp "Nom d'utilisateur pour ouvrir la page : " user
  [[ $user =~ ^[A-Za-z0-9._-]+$ ]] || stop "utilisez seulement des lettres et des chiffres."
  echo "Mot de passe, deux fois (rien ne s'affiche, c'est normal) :"
  hash=$(openssl passwd -apr1)
  printf '%s:%s\n' "$user" "$hash" > infra/proxy/htpasswd
fi

# ---- nginx-proxy: one more site
# It refuses files over 1 MB unless the site says otherwise
docker exec "$front" sh -c 'mkdir -p /etc/nginx/vhost.d && f="/etc/nginx/vhost.d/$1" &&
  { grep -qs client_max_body_size "$f" || echo "client_max_body_size 25m;" >> "$f"; }' \
  sh "$host"
# Our proxy joins its network. The default "bridge" cannot be shared by name: then
# nginx-proxy joins a new network, without a restart.
network=$(docker inspect -f '{{range $name, $_ := .NetworkSettings.Networks}}{{println $name}}{{end}}' \
  "$front" | grep -vxE 'bridge|host|none|' | head -n 1 || true)
if [ -z "$network" ]; then
  network=dentvision-web
  docker network inspect "$network" > /dev/null 2>&1 || docker network create "$network" > /dev/null
  docker network connect "$network" "$front"
fi

# ---- DentVision AI
touch .env
sed -i -E '/^(COMPOSE_FILE|DENTVISION_HOST|DENTVISION_NETWORK)=/d' .env
cat >> .env <<EOF
COMPOSE_FILE=compose.yaml:compose.server.yaml
DENTVISION_HOST=$host
DENTVISION_NETWORK=$network
EOF
mkdir -p models/deployment/proxy
docker build --build-arg "VERSION=$(git rev-parse HEAD 2> /dev/null || echo local)" \
  --tag dentvision-api:blue --tag dentvision-api:green .
docker compose up -d --wait --no-build blue green
docker compose up -d --force-recreate proxy # reads its configuration and password again

# ---- GitHub Actions: an account that can only ask for a release
id dentvision > /dev/null 2>&1 || useradd --create-home --shell /bin/sh dentvision
printf '#!/bin/sh\nexec "%s/infra/server/release.sh" "$@"\n' "$PWD" > /usr/local/bin/dentvision-release
chmod 755 /usr/local/bin/dentvision-release
echo 'dentvision ALL=(root) NOPASSWD: /usr/local/bin/dentvision-release' > /etc/sudoers.d/dentvision
chmod 440 /etc/sudoers.d/dentvision
install -d -m 700 -o dentvision -g dentvision /home/dentvision/.ssh
printf 'restrict,command="sudo /usr/local/bin/dentvision-release \\"$SSH_ORIGINAL_COMMAND\\"" %s\n' \
  "$(cat infra/server/github.pub)" > /home/dentvision/.ssh/authorized_keys

# ---- verification
code() { curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$1" || true; }
state=$(curl -s "http://127.0.0.1:${DENTVISION_BLUE_PORT:-8001}/health" || true)
case $state in
  "" | *not_available* | *not_trained*) stop "un modèle n'est pas chargé : $state" ;;
esac
sleep 3
if [ "$(code "http://127.0.0.1:${DENTVISION_PROXY_PORT:-8000}/app/")" != 401 ]; then
  docker compose stop proxy
  stop "la page ne demande pas de mot de passe : elle a été fermée."
fi
echo "Attente du certificat HTTPS (3 minutes au plus)..."
for _ in $(seq 36); do
  if [ "$(code "https://$host/app/")" = 401 ]; then
    echo "En ligne : https://$host (avec le mot de passe)"
    exit 0
  fi
  sleep 5
done
stop "https://$host ne répond pas encore. Voir : docker logs --tail 30 nginx-proxy-acme"
