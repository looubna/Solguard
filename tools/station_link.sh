#!/bin/bash
# Give the weather stations a public HTTPS address for this computer's engine (for testing with a real station).
# Starts the station gateway (port 8100: only /s/<code> links, nothing else of the engine) and a Cloudflare quick
# tunnel to it (no account needed; the address changes each time). The dashboard then shows the public links.
# Stop with Ctrl+C: the tunnel closes and the dashboard goes back to "this computer only".
#   Needs: brew install cloudflared       Run: tools/station_link.sh
set -e
root="$(cd "$(dirname "$0")/.." && pwd)"
data="${HEATSIM_DATA:-$root/engine/data}"
command -v cloudflared >/dev/null || { echo "cloudflared is not installed: brew install cloudflared"; exit 1; }
if ! curl -s -o /dev/null http://127.0.0.1:8100/; then
  (cd "$root/engine" && .venv/bin/uvicorn heatsim.station_gateway:app --port 8100 --log-level warning) &
  gw=$!
  sleep 2
fi
log="$(mktemp)"
cleanup() { rm -f "$data/public_url" "$log"; [ -n "$gw" ] && kill "$gw" 2>/dev/null; kill "$tun" 2>/dev/null; echo; echo "Tunnel closed."; }
trap cleanup EXIT INT TERM
cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8100 >"$log" 2>&1 &
tun=$!
for _ in $(seq 60); do
  url=$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$log" | head -1)
  [ -n "$url" ] && break
  sleep 1
done
[ -z "$url" ] && { echo "No tunnel address (see $log)"; exit 1; }
echo "$url" > "$data/public_url"
echo "Public address for the stations: $url"
echo "Station links now look like $url/s/XXXXXXXXXX (make a new link in the dashboard: Details > Weather stations > 🔗)."
echo "Only /s/<code> is reachable from the internet. Ctrl+C to close."
wait "$tun"
