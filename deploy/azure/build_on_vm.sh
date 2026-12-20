#!/usr/bin/env bash
# Build the engine and web images on a temporary Azure VM and push them to the registry, for subscriptions where
# ACR Tasks (az acr build) are not allowed. The VM lives in its own resource group, deleted at the end (also on error).
#
#   deploy/azure/build_on_vm.sh            prints the image tag it pushed (use: TAG=<tag> deploy/azure/deploy.sh up)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
. "$ROOT/deploy/azure/.names"
LOCATION=${LOCATION:-uaenorth}
RG=${RG:-rg-solguard}
RGB=rg-solguard-build-$(date +%H%M%S)  # unique: an earlier build's cleanup may still be deleting the old group
ACR=solguard$SUFFIX
TAG=${TAG:-$(date +%Y%m%d%H%M)}
ONLY=${ONLY:-}              # ONLY=web ENGINE_TAG=<tag>: rebuild the website image only
BUILD_LOCATION=${BUILD_LOCATION:-swedencentral}  # this subscription: no VM sizes in UAE North, West Europe closed to new customers; any region can push
SIZES=${SIZES:-"Standard_D4s_v5 Standard_D4s_v6 Standard_D2s_v5 Standard_D2s_v6"}
WORK=$(mktemp -d)
KEY="$WORK/id"

cleanup() {
  echo "== deleting the build machine (resource group $RGB)"
  az group delete -n "$RGB" --yes --no-wait >/dev/null 2>&1 || true
  rm -rf "$WORK"
}
trap cleanup EXIT

echo "== packing the source (same exclusions as .dockerignore; no .env, no data)"
tar -C "$ROOT" -czf "$WORK/src.tgz" \
  --exclude='./engine/data' --exclude='./engine/validation/data' --exclude='*/.venv' --exclude='*/.venv-*' \
  --exclude='*/node_modules' --exclude='./web/dist' --exclude='./tools/WebODM' --exclude='./docs/validation/archive' \
  --exclude='./engine/workload/kaggle' --exclude='./engine/mlartifacts' --exclude='./engine/catboost_info' \
  --exclude='./engine/spikes' --exclude='*/__pycache__' --exclude='*.log' --exclude='*/.env' --exclude='./.env' \
  --exclude='./deploy/azure/.names' --exclude='*/.git' --exclude='*/.ruff_cache' --exclude='*/.pytest_cache' .
du -h "$WORK/src.tgz"

ssh-keygen -q -t ed25519 -N '' -f "$KEY"
MYIP=$(curl -s https://api.ipify.org)
az group create -n "$RGB" -l "$BUILD_LOCATION" -o none
IP=""
for size in $SIZES; do
  echo "== creating build VM ($size)"
  if az vm create -g "$RGB" -n builder -l "$BUILD_LOCATION" --image Ubuntu2204 --size "$size" --os-disk-size-gb 64 --admin-username azureuser \
       --ssh-key-values "$KEY.pub" --public-ip-sku Standard --nsg-rule NONE -o none 2>"$WORK/err"; then
    IP=$(az vm show -d -g "$RGB" -n builder --query publicIps -o tsv)
    break
  fi
  grep -v SyntaxWarning "$WORK/err" | tail -2
done
[ -n "$IP" ] || { echo "no VM size available"; exit 1; }
az network nsg rule create -g "$RGB" --nsg-name builderNSG -n ssh-from-here --priority 100 --source-address-prefixes "$MYIP/32" \
  --destination-port-ranges 22 --access Allow --protocol Tcp -o none
SSH="ssh -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10 azureuser@$IP"
for i in $(seq 1 30); do $SSH true 2>/dev/null && break; sleep 10; done

echo "== installing Docker on the VM"
$SSH 'sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io >/dev/null && sudo usermod -aG docker azureuser'
scp -i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "$WORK/src.tgz" "azureuser@$IP:src.tgz"
az acr credential show -n "$ACR" --query 'passwords[0].value' -o tsv | \
  $SSH "sudo docker login $ACR.azurecr.io -u $ACR --password-stdin >/dev/null && echo logged in to registry"

echo "== building and pushing (engine about 20-30 min)"
$SSH "set -e; mkdir -p src; tar -xzf src.tgz -C src; cd src
  if [ \"$ONLY\" != web ]; then sudo docker build -q -f docker/engine/Dockerfile -t $ACR.azurecr.io/engine:$TAG .; sudo docker push -q $ACR.azurecr.io/engine:$TAG; fi
  sudo docker build -q -f docker/web/Dockerfile -t $ACR.azurecr.io/web:$TAG .
  sudo docker push -q $ACR.azurecr.io/web:$TAG"  # one command per line: set -e stops at the first failure
if [ "$ONLY" = web ]; then  # keep the engine image: give it the new tag inside the registry (no rebuild)
  az acr import -n "$ACR" --source "$ACR.azurecr.io/engine:$ENGINE_TAG" -t "engine:$TAG" --force -o none
fi
echo "PUSHED TAG=$TAG"
