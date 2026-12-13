#!/usr/bin/env bash
# Serve the fine-tuned model from a Colab T4 for the demo app (docs/app.md).
#
#   scripts/colab_serve.sh            # adapter huggingface.co/$HF_OWNER/advai-full
#   scripts/colab_serve.sh c1-all28   # or a comparison run
#
# Starts a GPU session, loads the model (~3 min), opens a Cloudflare quick tunnel and writes its URL to
# .env as MODEL_URL, so `uvicorn app.server:app` finds it. Keep this terminal open; Ctrl-C stops the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN=${1:-full}
COLAB=$(command -v colab || echo "$HOME/.local/bin/colab")
S=serve-$RUN

[ -f .env ] && { set -a; . ./.env; set +a; }
[ -n "${HF_TOKEN:-}" ] && [ -n "${HF_OWNER:-}" ] || { echo "STOP: HF_TOKEN and HF_OWNER are not set in .env (docs/training_plan.md, 1.5)."; exit 1; }
curl -sf -o /dev/null -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/whoami-v2 \
  || { echo "STOP: Hugging Face rejected HF_TOKEN, or there is no internet."; exit 1; }
if [ -z "${MODEL_KEY:-}" ]; then  # shared secret between the app and the model server
  MODEL_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')
  printf '\nMODEL_KEY=%s\n' "$MODEL_KEY" >> .env
  echo "Added a new MODEL_KEY to .env"
fi
ADAPTER=$HF_OWNER/advai-$RUN

"$COLAB" stop -s "$S" >/dev/null 2>&1 || true
"$COLAB" new -s "$S" --gpu T4
trap '"$COLAB" stop -s "$S" >/dev/null 2>&1 || true; echo "GPU session $S stopped."' EXIT

"$COLAB" install -s "$S" bitsandbytes fastapi uvicorn
"$COLAB" upload -s "$S" app/model_server.py /content/model_server.py
echo "Loading $ADAPTER on the GPU and opening the tunnel..."
# Start both with subprocess.Popen in their own session: an IPython "!cmd &" cell can wait for the
# background job, so exec times out and the EXIT trap stops the GPU (same fix as colab_train.sh).
cat <<'EOF' | "$COLAB" exec -s "$S" --timeout 180 --env "HF_TOKEN=$HF_TOKEN" --env "MODEL_KEY=$MODEL_KEY" --env "ADAPTER=$ADAPTER"
import subprocess
def bg(cmd, log):
    subprocess.Popen(['sh', '-c', f'{cmd} > {log} 2>&1'], cwd='/content', stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
bg('python -m uvicorn model_server:app --host 127.0.0.1 --port 8001', '/content/server.log')
subprocess.run('wget -q -O /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /content/cloudflared', shell=True, check=True)
bg('/content/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8001', '/content/tunnel.log')
print('server and tunnel launched')
EOF

URL=""
for _ in $(seq 1 30); do
  URL=$(echo "!grep -o 'https://[a-z0-9-]*[.]trycloudflare[.]com' /content/tunnel.log | head -1" | "$COLAB" exec -s "$S" | grep -o 'https://[a-z0-9-]*[.]trycloudflare[.]com' | head -1 || true)
  [ -n "$URL" ] && break
  sleep 5
done
[ -n "$URL" ] || { echo "STOP: no tunnel URL. Tunnel log:"; echo '!tail -20 /content/tunnel.log' | "$COLAB" exec -s "$S"; exit 1; }

echo "Tunnel: $URL. Waiting for the model to load..."
for _ in $(seq 1 60); do
  curl -sf -o /dev/null -H "X-Model-Key: $MODEL_KEY" "$URL/health" && break
  if echo '!grep -c Traceback /content/server.log' | "$COLAB" exec -s "$S" | grep -q '^[1-9]'; then
    echo "STOP: the model server crashed:"; echo '!tail -25 /content/server.log' | "$COLAB" exec -s "$S"; exit 1
  fi
  sleep 10
done
curl -sf -o /dev/null -H "X-Model-Key: $MODEL_KEY" "$URL/health" || { echo "STOP: model not ready after 10 min."; exit 1; }

TMP=$(mktemp); grep -v '^MODEL_URL=' .env > "$TMP" || true; cat "$TMP" > .env; rm -f "$TMP"
printf 'MODEL_URL=%s\n' "$URL" >> .env
echo "Model online at $URL (saved to .env as MODEL_URL)."
echo "Now, in another terminal: conda activate advai-news && uvicorn app.server:app --port 8000, then open http://localhost:8000"
echo "Keep this terminal open. Ctrl-C stops the GPU."
while true; do  # keep the session busy so Colab does not recycle it; report if the server dies
  sleep 120
  echo '!true' | "$COLAB" exec -s "$S" >/dev/null 2>&1 || echo "$(date +%H:%M) warning: Colab session not answering"
  curl -sf -o /dev/null -H "X-Model-Key: $MODEL_KEY" "$URL/health" || echo "$(date +%H:%M) warning: model server not answering"
done
