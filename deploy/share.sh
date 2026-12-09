#!/usr/bin/env bash
# Free: run the app on this machine and give it a public https:// address through a Cloudflare quick tunnel
# (no Cloudflare account needed). The address changes each time and works while this machine is on.
#   brew install cloudflared   # once
#   deploy/share.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8080}"
set -a; . ./.env; set +a
.venv/bin/python3 -m backend.app --port "$PORT" > /tmp/founder-app-$PORT.log 2>&1 &
APP=$!
trap 'kill $APP 2>/dev/null' EXIT
until curl -sf "http://127.0.0.1:$PORT/healthz" > /dev/null; do sleep 2; done
echo "App ready. Invite code: ${INVITE_CODE:-<set INVITE_CODE in .env>}"
# http2 instead of QUIC: many office and home networks block the UDP that QUIC uses.
cloudflared tunnel --no-autoupdate --protocol http2 --url "http://127.0.0.1:$PORT" > /tmp/cloudflared-$PORT.log 2>&1 &
TUNNEL=$!
trap 'kill $APP $TUNNEL 2>/dev/null' EXIT
until URL=$(grep -a -o "https://[a-z0-9-]*\.trycloudflare\.com" /tmp/cloudflared-$PORT.log | head -1) && [ -n "$URL" ]; do
  sleep 1
done
echo "Open: $URL   (Ctrl+C to stop)"
wait $APP $TUNNEL
