#!/usr/bin/env bash
# SOLGUARD on Azure Container Apps (scaling plan, Phase 2a): website + engine + heat-simulation workers that start
# only when there is work + AI settings assistant + web search. Re-runnable: each step skips what already exists.
#
#   az login                         (you sign in; this script never asks for a password)
#   deploy/azure/deploy.sh plan      what would be created, and the monthly cost estimate; creates nothing
#   deploy/azure/deploy.sh up        create / update everything
#   deploy/azure/deploy.sh data      copy the sites, accounts and models to the cloud share
#   deploy/azure/deploy.sh status    addresses, replicas, queue sizes
#   deploy/azure/deploy.sh down      delete everything (asks first)
#
# Spending: budget alert at 80 % / 100 % of BUDGET_USD; the hard limits are the replica caps below (workers max
# MAX_WORKERS, engine and website one each) and the log cap (0.1 GB/day).
set -euo pipefail

LOCATION=${LOCATION:-uaenorth}
RG=${RG:-rg-solguard}
BUDGET_USD=${BUDGET_USD:-100}
MAX_WORKERS=${MAX_WORKERS:-4}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
NAMES="$ROOT/deploy/azure/.names"          # globally unique names, made once and kept
[ -f "$NAMES" ] || printf 'SUFFIX=%s\n' "$(openssl rand -hex 3)" > "$NAMES"
# shellcheck disable=SC1090
. "$NAMES"
ACR=solguard$SUFFIX
SA=solguard$SUFFIX
ENVN=solguard-env
LAW=solguard-logs
SHARE=data
TAG=${TAG:-$(date +%Y%m%d%H%M)}

say() { printf '\n== %s\n' "$*"; }
exists() { "$@" >/dev/null 2>&1; }

plan() {
  cat <<EOF
Region $LOCATION, resource group $RG
  Container registry  $ACR (Basic)                       about \$5 / month
  Storage             $SA, file share '$SHARE' 100 GB    about \$7 / month
  Logs                $LAW, capped at 0.1 GB / day       about \$7 / month at most
  Container Apps environment $ENVN (consumption)
    web       0.25 CPU / 0.5 GB, always on                about \$12 / month
    engine    1 CPU / 2 GB, always on                     about \$50 / month
    searxng   0.25 CPU / 0.5 GB, starts when used         a few cents
    jobs-worker 2 CPU / 4 GB, 0 to $MAX_WORKERS, one per waiting simulation    about 1 cent per simulation
  Budget alert at 80 % and 100 % of \$$BUDGET_USD / month
Fixed part about \$80 / month before the free monthly grant; the rest grows only with use.
Images are built inside Azure (az acr build): nothing large is built on this computer.
EOF
}

up() {
  az account show --query '{subscription:name, user:user.name}' -o table
  say "providers"
  for p in Microsoft.App Microsoft.OperationalInsights Microsoft.ContainerRegistry Microsoft.Storage Microsoft.Consumption; do
    az provider register -n "$p" --wait >/dev/null
  done
  az extension add -n containerapp --upgrade -y >/dev/null 2>&1 || true

  say "resource group $RG ($LOCATION)"
  exists az group show -n "$RG" || az group create -n "$RG" -l "$LOCATION" -o none

  say "registry $ACR"
  exists az acr show -n "$ACR" -g "$RG" || az acr create -n "$ACR" -g "$RG" --sku Basic --admin-enabled true -o none
  if [ -n "${SKIP_BUILD:-}" ]; then  # images already pushed (build_on_vm.sh), TAG given
    az acr repository show -n "$ACR" --image "engine:$TAG" -o none && az acr repository show -n "$ACR" --image "web:$TAG" -o none
  else
    say "building images in Azure (engine: QGIS + UMEP, about 15 min the first time)"
    az acr build -r "$ACR" -t "engine:$TAG" -f docker/engine/Dockerfile "$ROOT" --no-logs -o none
    az acr build -r "$ACR" -t "web:$TAG" -f docker/web/Dockerfile "$ROOT" --no-logs -o none
  fi
  ACR_PW=$(az acr credential show -n "$ACR" --query 'passwords[0].value' -o tsv)

  say "storage $SA, share $SHARE"
  exists az storage account show -n "$SA" -g "$RG" || \
    az storage account create -n "$SA" -g "$RG" -l "$LOCATION" --sku Standard_LRS --kind StorageV2 --min-tls-version TLS1_2 -o none
  SA_KEY=$(az storage account keys list -n "$SA" -g "$RG" --query '[0].value' -o tsv)
  exists az storage share-rm show --storage-account "$SA" -g "$RG" -n "$SHARE" || \
    az storage share-rm create --storage-account "$SA" -g "$RG" -n "$SHARE" --quota 100 -o none  # an error here must stop the script

  say "logs $LAW (0.1 GB/day cap)"
  exists az monitor log-analytics workspace show -n "$LAW" -g "$RG" || \
    az monitor log-analytics workspace create -n "$LAW" -g "$RG" -l "$LOCATION" -o none
  az monitor log-analytics workspace update -n "$LAW" -g "$RG" --quota 0.1 -o none
  LAW_ID=$(az monitor log-analytics workspace show -n "$LAW" -g "$RG" --query customerId -o tsv)
  LAW_KEY=$(az monitor log-analytics workspace get-shared-keys -n "$LAW" -g "$RG" --query primarySharedKey -o tsv)

  say "Container Apps environment $ENVN"
  exists az containerapp env show -n "$ENVN" -g "$RG" || \
    az containerapp env create -n "$ENVN" -g "$RG" -l "$LOCATION" --logs-workspace-id "$LAW_ID" --logs-workspace-key "$LAW_KEY" -o none
  az containerapp env storage set -n "$ENVN" -g "$RG" --storage-name data --azure-file-account-name "$SA" \
    --azure-file-account-key "$SA_KEY" --azure-file-share-name "$SHARE" --access-mode ReadWrite -o none
  ENV_ID=$(az containerapp env show -n "$ENVN" -g "$RG" --query id -o tsv)

  # secrets for the AI settings assistant: read from engine/.env (AGENT5_*), never printed
  AGENT5_BASE_URL=${AGENT5_CLOUD_URL:-https://ollama.com/v1}
  AGENT5_API_KEY=$(grep -E '^AGENT5_CLOUD_KEY=' "$ROOT/engine/.env" 2>/dev/null | tail -1 | cut -d= -f2- || true)
  if [ -z "$AGENT5_API_KEY" ]; then  # else the main key, when it is a real Ollama key (the local app's placeholder is "ollama")
    k=$(grep -E '^AGENT5_API_KEY=' "$ROOT/engine/.env" 2>/dev/null | tail -1 | cut -d= -f2- || true)
    [ -n "$k" ] && [ "$k" != ollama ] && AGENT5_API_KEY=$k
  fi
  AGENT5_MODEL=$(grep -E '^AGENT5_CLOUD_MODEL=' "$ROOT/engine/.env" 2>/dev/null | cut -d= -f2- || echo deepseek-v4-pro)
  SEARX_SECRET=$(openssl rand -hex 16)

  say "apps"
  TMP=$(mktemp -d)
  ENGINE_LOAD_URL="https://engine.internal.$(az containerapp env show -n "$ENVN" -g "$RG" --query properties.defaultDomain -o tsv)/jobs/load"
  AGENT5_API_KEY=${AGENT5_API_KEY:-unset}
  export LOCATION ENV_ID ACR ACR_PW TAG MAX_WORKERS AGENT5_BASE_URL AGENT5_API_KEY AGENT5_MODEL SEARX_SECRET ENGINE_LOAD_URL
  VARS='${LOCATION} ${ENV_ID} ${ACR} ${ACR_PW} ${TAG} ${MAX_WORKERS} ${AGENT5_BASE_URL} ${AGENT5_API_KEY} ${AGENT5_MODEL} ${SEARX_SECRET} ${ENGINE_LOAD_URL}'
  for app in searxng engine web jobs-worker; do
    envsubst "$VARS" < "$ROOT/deploy/azure/apps/$app.yaml" > "$TMP/$app.yaml"
    if exists az containerapp show -n "$app" -g "$RG"; then
      az containerapp update -n "$app" -g "$RG" --yaml "$TMP/$app.yaml" -o none
    elif [ "$app" = web ]; then  # az CLI 2.93: creating a public app from YAML fails validation ("System.Boolean"); options work
      az containerapp create -n web -g "$RG" --environment "$ENVN" --image "$ACR.azurecr.io/web:$TAG" --registry-server "$ACR.azurecr.io" \
        --registry-username "$ACR" --registry-password "$ACR_PW" --ingress external --target-port 80 --cpu 0.25 --memory 0.5Gi \
        --min-replicas 1 --max-replicas 1 --env-vars ENGINE_URL=http://engine -o none
    else
      az containerapp create -n "$app" -g "$RG" --yaml "$TMP/$app.yaml" -o none
    fi
  done
  rm -rf "$TMP"

  say "budget alert (\$$BUDGET_USD / month)"
  if [ -n "${BUDGET_EMAIL:-}" ]; then  # e-mail at 80 % and 100 % of actual spend and when the forecast reaches 100 %
    SUB=$(az account show --query id -o tsv)
    BODY=$(mktemp)
    cat > "$BODY" <<EOB
{"properties": {"category": "Cost", "amount": $BUDGET_USD, "timeGrain": "Monthly",
  "timePeriod": {"startDate": "$(date -u +%Y-%m-01T00:00:00Z)", "endDate": "2030-12-31T00:00:00Z"},
  "notifications": {
    "actual80": {"enabled": true, "operator": "GreaterThanOrEqualTo", "threshold": 80, "thresholdType": "Actual", "contactEmails": ["$BUDGET_EMAIL"]},
    "actual100": {"enabled": true, "operator": "GreaterThanOrEqualTo", "threshold": 100, "thresholdType": "Actual", "contactEmails": ["$BUDGET_EMAIL"]},
    "forecast100": {"enabled": true, "operator": "GreaterThanOrEqualTo", "threshold": 100, "thresholdType": "Forecasted", "contactEmails": ["$BUDGET_EMAIL"]}}}}
EOB
    az rest --method put --body @"$BODY" -o none \
      --url "https://management.azure.com/subscriptions/$SUB/resourceGroups/$RG/providers/Microsoft.Consumption/budgets/solguard-monthly?api-version=2023-11-01"
    rm -f "$BODY"
  else
    echo "BUDGET_EMAIL not set: budget alert left as it is."
  fi
  status
}

data() {
  # AzCopy: skips files already up to date, copes with large files (the az CLI upload timed out on them)
  command -v azcopy >/dev/null || { echo "install AzCopy first: brew install azcopy"; exit 1; }
  SA_KEY=$(az storage account keys list -n "$SA" -g "$RG" --query '[0].value' -o tsv)
  EXP=$(date -u -v+4H +%Y-%m-%dT%H:%MZ 2>/dev/null || date -u -d '+4 hours' +%Y-%m-%dT%H:%MZ)
  SAS=$(az storage share generate-sas --account-name "$SA" --account-key "$SA_KEY" -n "$SHARE" --permissions rcwdl --expiry "$EXP" -o tsv)
  URL="https://$SA.file.core.windows.net/$SHARE"
  say "copying sites, accounts, models and missions to the cloud share (not research datasets, old uploads or sessions)"
  cd "$ROOT/engine/data"
  for d in analyses auth models missions webodm_photos sitl; do
    [ -e "$d" ] || continue
    # a site whose folders link to another site's gets real copies (Azure Files keeps no links)
    azcopy copy "$d" "$URL?$SAS" --recursive --follow-symlinks --overwrite ifSourceNewer \
      --exclude-pattern 'sessions.json;.daily-done' --log-level ERROR --output-level essential  # copy (sync cannot follow links)
  done
  # sites whose folders link to another site (e.g. a replay): AzCopy skips linked folders, so upload a resolved clone
  for site in analyses/*/; do
    if [ -n "$(find "$site" -maxdepth 1 -type l | head -1)" ]; then
      tmp=$(mktemp -d)
      cp -cRL "$site" "$tmp/" 2>/dev/null || cp -RL "$site" "$tmp/"
      azcopy copy "$tmp/$(basename "$site")" "$URL/analyses?$SAS" --recursive --overwrite ifSourceNewer --log-level ERROR --output-level essential
      rm -rf "$tmp"
    fi
  done
  for f in heatsim.db agent5_usage.jsonl lifecycle_state.json; do
    [ -e "$f" ] && azcopy copy "$f" "$URL/$f?$SAS" --overwrite ifSourceNewer --log-level ERROR --output-level essential
  done
  azcopy copy "$ROOT/deploy/searxng/settings.yml" "$URL/searxng/settings.yml?$SAS" --log-level ERROR --output-level essential
}

status() {
  echo "Dashboard: https://$(az containerapp show -n web -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)"
  az containerapp list -g "$RG" --query '[].{app:name, replicas:properties.template.scale.minReplicas, max:properties.template.scale.maxReplicas, state:properties.runningStatus}' -o table
}

down() {
  read -r -p "Delete resource group $RG and everything in it (sites in the cloud share included)? Type the group name: " x
  [ "$x" = "$RG" ] && az group delete -n "$RG" --yes --no-wait && echo "Deleting $RG."
}

case "${1:-plan}" in
  plan) plan ;; up) up ;; data) data ;; status) status ;; down) down ;;
  *) echo "usage: $0 plan|up|data|status|down"; exit 1 ;;
esac
