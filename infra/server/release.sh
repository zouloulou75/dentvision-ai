#!/usr/bin/env bash
# Puts a version online without interruption. GitHub Actions calls it over SSH after
# each merge into main (.github/workflows/deploy.yml); its key can run nothing else.
# The users stay on the current version until the new one has passed the tests. The
# previous version keeps running: "rollback" sends them back to it.
#
#   release.sh "release <commit>"    # registry token on standard input
#   release.sh rollback
set -euo pipefail
cd "$(dirname "$0")/../.."
source .env

source_url=https://github.com/zouloulou75/dentvision-ai
image=${DENTVISION_IMAGE:-ghcr.io/zouloulou75/dentvision-ai}
conf=models/deployment/proxy/active.conf
stop() {
  echo "Arrêt : $*. Les utilisateurs gardent la version actuelle." >&2
  exit 1
}
refuse() { # GitHub shows the reason, found in the log of this version
  docker compose logs --tail 20 "$next" >&2 || true
  stop "$*"
}

active=$(grep -oE 'blue|green' "$conf" 2> /dev/null || echo blue)
if [ "$active" = blue ]; then
  next=green port=${DENTVISION_GREEN_PORT:-8002}
else
  next=blue port=${DENTVISION_BLUE_PORT:-8001}
fi

read -r order commit <<< "${1:-}"
case $order in
  release)
    [[ $commit =~ ^[0-9a-f]{40}$ ]] || stop "numéro de version invalide"
    # Separate login folder: those of the other projects are left alone
    login=$(mktemp -d)
    trap 'rm -rf "$login"' EXIT
    docker --config "$login" login "${image%%/*}" --username github --password-stdin
    docker --config "$login" pull --quiet "$image:$commit"
    docker tag "$image:$commit" "dentvision-api:$next"
    docker image rm "$image:$commit" > /dev/null # only this name, not the image
    # New code, same model: one that waits for an approval in the inactive version
    # (src/deployment/blue_green.py) must not go online with it
    rm -f "models/deployment/$next/model.joblib"
    if [ -f "models/deployment/$active/model.joblib" ]; then
      install -D -m 644 "models/deployment/$active/model.joblib" "models/deployment/$next/model.joblib"
    fi
    if ! docker compose up -d --wait --wait-timeout 120 --no-deps --no-build --force-recreate "$next"; then
      docker compose stop "$next"
      refuse "la nouvelle version ne démarre pas"
    fi
    ;;
  rollback) ;;
  *) stop "ordre inconnu" ;;
esac

# ---- test of the version that will receive the users
health=$(curl -s --max-time 10 "http://127.0.0.1:$port/health" || true)
case $health in
  "" | *not_available* | *not_trained*) refuse "la version $next ne répond pas ou n'a pas ses modèles" ;;
esac
curl -fs --max-time 60 -o /dev/null -F file=@src/api/web/mark.png \
  "http://127.0.0.1:$port/detect" || refuse "la version $next n'analyse pas une image"

# ---- switch, undone if the proxy does not follow
point_to() {
  echo "set \$active $1;" > "$conf"
  docker compose exec -T proxy nginx -s reload
}
point_to "$next"
for _ in $(seq 15); do
  answer=$(curl -si --max-time 5 "http://127.0.0.1:${DENTVISION_PROXY_PORT:-8000}/health" || true)
  if grep -qi "^x-dentvision-color: $next" <<< "$answer"; then
    # Images that no version uses any more, of this project only
    docker image prune --force --filter "label=org.opencontainers.image.source=$source_url" > /dev/null
    echo "En ligne : $next $health"
    exit 0
  fi
  sleep 1
done
point_to "$active"
stop "le proxy n'atteint pas la version $next"
