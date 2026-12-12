#!/usr/bin/env bash
# Run one training configuration on a free Colab T4 GPU, from your own laptop.
#
#   scripts/colab_train.sh c1          # c1 | c2 | c3 | c4 (see docs/training_plan.md)
#   scripts/colab_train.sh full --top-layers 7 --targets all    # final run, settings of the winner
#
# Checkpoints go to your Google Drive (MyDrive/advai/adapters/<run>/). If the session dies,
# run the SAME command again: it resumes from the last checkpoint.
# At the end it downloads reports/training_runs/<run>.json (the numbers we compare) and stops the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${1:?usage: scripts/colab_train.sh c1|c2|c3|c4|full [extra train_qlora.py args]}
shift
SAMPLE="--n-train 2000 --save-steps 25 --eval-steps 50 --eval-n 200"
case $CONFIG in
  c1)   RUN=c1-all28;      ARGS="--top-layers 0  --targets all  $SAMPLE" ;;
  c2)   RUN=c2-top14;      ARGS="--top-layers 14 --targets all  $SAMPLE" ;;
  c3)   RUN=c3-top7;       ARGS="--top-layers 7  --targets all  $SAMPLE" ;;
  c4)   RUN=c4-all28-attn; ARGS="--top-layers 0  --targets attn $SAMPLE" ;;
  full) RUN=full;          ARGS="--save-steps 50 --eval-steps 100" ;;
  *)    echo "unknown config: $CONFIG"; exit 1 ;;
esac

COLAB=$(command -v colab || echo "$HOME/.local/bin/colab")
# Hugging Face is REQUIRED: every checkpoint and the final adapter also go to the private repo
# HF_OWNER/advai-<run>, so the model survives even if Drive or the Colab session fails.
# Put HF_TOKEN (a WRITE token) and HF_OWNER in the project's .env file (git-ignored). See docs/training_plan.md.
[ -f .env ] && { set -a; . ./.env; set +a; }
if [ -z "${HF_TOKEN:-}" ] || [ -z "${HF_OWNER:-}" ]; then
  echo "STOP: HF_TOKEN and HF_OWNER are not set in .env. Training without the Hugging Face backup is not allowed."
  echo "Follow docs/training_plan.md, section 1.5, then run this again."
  exit 1
fi
WHO=$(curl -s -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/whoami-v2) || { echo "STOP: could not reach Hugging Face (no internet?). Check the connection and run again."; exit 1; }
python3 - "$WHO" "$HF_OWNER" <<'PY' || exit 1
import json, sys
try:
    w = json.loads(sys.argv[1])
except ValueError:
    sys.exit('STOP: could not reach Hugging Face to check the token.')
if 'name' not in w:
    sys.exit('STOP: HF_TOKEN is not a valid Hugging Face token. Create a new one (docs/training_plan.md, 1.5).')
role = w.get('auth', {}).get('accessToken', {}).get('role')
if role == 'read':
    sys.exit('STOP: HF_TOKEN is read-only. Create a token of type Write.')
owners = {w['name']} | {o['name'] for o in w.get('orgs', [])}
if sys.argv[2] not in owners:
    sys.exit(f'STOP: HF_OWNER={sys.argv[2]} is not you ({w["name"]}) or one of your organizations {sorted(owners - {w["name"]})}. Accept the org invite first.')
print(f'Hugging Face OK: signed in as {w["name"]}, saving to {sys.argv[2]}')
PY
HUB="--hub-repo $HF_OWNER/advai-$RUN"; ENVARG="--env HF_TOKEN=$HF_TOKEN"
echo "Checkpoints go to https://huggingface.co/$HF_OWNER/advai-$RUN (private), and to Google Drive if it mounts"
S=train-$CONFIG
OUT=/content/drive/MyDrive/advai/adapters

for f in data/processed/train.jsonl data/processed/valid.jsonl; do
  [ -f "$f" ] || { echo "missing $f: get train.jsonl and valid.jsonl from Gonzalo (see docs/training_plan.md)"; exit 1; }
done

"$COLAB" stop -s "$S" >/dev/null 2>&1 || true
"$COLAB" new -s "$S" --gpu T4
trap '"$COLAB" stop -s "$S" >/dev/null 2>&1 || true; echo "GPU session $S stopped."' EXIT

"$COLAB" install -s "$S" bitsandbytes
# First time: approve in the browser with the SAME Google account. If it fails (e.g. nobody there to approve),
# carry on: checkpoints then live on the Colab VM and on Hugging Face, which is enough to resume.
"$COLAB" drivemount -s "$S" </dev/null || true
# drivemount can report success without mounting, so check the folder itself.
if ! echo '!test -d /content/drive/MyDrive && echo MOUNTED' | "$COLAB" exec -s "$S" | grep -q MOUNTED; then
  OUT=/content/adapters
  echo "Google Drive not mounted: checkpoints go to Hugging Face (and the Colab VM) only."
fi
echo '!mkdir -p /content/data' | "$COLAB" exec -s "$S"
"$COLAB" upload -s "$S" scripts/train_qlora.py /content/train_qlora.py
"$COLAB" upload -s "$S" data/processed/train.jsonl /content/data/train.jsonl
"$COLAB" upload -s "$S" data/processed/valid.jsonl /content/data/valid.jsonl

echo "Training $RUN. This takes about 40 min for c1-c4 and about 3 h for full. Leave this terminal open."
# Run detached on the VM: if this laptop loses the connection, training keeps going and we reconnect.
# Launch with subprocess.Popen in its own session: an IPython "!cmd &" cell can wait for the background job,
# so exec times out and the EXIT trap stops the GPU mid-training.
CMD="cd /content && python train_qlora.py --data /content/data --out $OUT --run $RUN $ARGS $HUB $* > /content/log.txt 2>&1; cp /content/log.txt $OUT/$RUN.log; echo done > /content/done.txt"
printf 'import os, subprocess\nif os.path.exists("/content/done.txt"): os.remove("/content/done.txt")\nsubprocess.Popen(["sh", "-c", %s], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\nprint("training launched")\n' \
  "$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$CMD")" \
  | "$COLAB" exec -s "$S" --timeout 120 $ENVARG
FAILS=0
while true; do
  sleep 120
  if STATE=$(echo "!test -f /content/done.txt && echo FINISHED; grep -a -o '[0-9]*/[0-9]* [[]' /content/log.txt | tail -1" | "$COLAB" exec -s "$S" 2>/dev/null); then
    FAILS=0
    echo "$(date +%H:%M) step $(echo "$STATE" | grep -o '[0-9]*/[0-9]*' | tail -1)"
    echo "$STATE" | grep -q FINISHED && break
  else
    FAILS=$((FAILS + 1))
    echo "$(date +%H:%M) could not reach the session ($FAILS/10); training continues on Colab"
    [ "$FAILS" -ge 10 ] && { echo "STOP: session unreachable for 20 min. Run the same command again: it resumes from Hugging Face."; exit 1; }
  fi
done
echo "!grep -a -o -E '[A-Za-z]*Error: .*' /content/log.txt | cut -c1-300 | tail -3; cat $OUT/$RUN/summary.json" | "$COLAB" exec -s "$S"

mkdir -p reports/training_runs
"$COLAB" download -s "$S" "$OUT/$RUN/summary.json" "reports/training_runs/$RUN.json"
echo "Done. Commit reports/training_runs/$RUN.json and push (see docs/training_plan.md, step 4)."
