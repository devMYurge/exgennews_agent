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
# Second copy on Hugging Face (private repo HF_OWNER/advai-<run>) when both are set in your shell:
#   export HF_TOKEN=hf_...   (a WRITE token)   export HF_OWNER=<your HF user or the team org>
HUB=""; ENVARG=""
if [ -n "${HF_TOKEN:-}" ] && [ -n "${HF_OWNER:-}" ]; then
  HUB="--hub-repo $HF_OWNER/advai-$RUN"; ENVARG="--env HF_TOKEN=$HF_TOKEN"
  echo "Checkpoints also go to https://huggingface.co/$HF_OWNER/advai-$RUN (private)"
else
  echo "HF_TOKEN / HF_OWNER not set: checkpoints go to Google Drive only"
fi
S=train-$CONFIG
OUT=/content/drive/MyDrive/advai/adapters

for f in data/processed/train.jsonl data/processed/valid.jsonl; do
  [ -f "$f" ] || { echo "missing $f: get train.jsonl and valid.jsonl from Gonzalo (see docs/training_plan.md)"; exit 1; }
done

"$COLAB" stop -s "$S" >/dev/null 2>&1 || true
"$COLAB" new -s "$S" --gpu T4
trap '"$COLAB" stop -s "$S" >/dev/null 2>&1 || true; echo "GPU session $S stopped."' EXIT

"$COLAB" install -s "$S" bitsandbytes
"$COLAB" drivemount -s "$S"          # first time: approve in the browser with the SAME Google account
echo '!mkdir -p /content/data' | "$COLAB" exec -s "$S"
"$COLAB" upload -s "$S" scripts/train_qlora.py /content/train_qlora.py
"$COLAB" upload -s "$S" data/processed/train.jsonl /content/data/train.jsonl
"$COLAB" upload -s "$S" data/processed/valid.jsonl /content/data/valid.jsonl

echo "Training $RUN. This takes about 40 min for c1-c4 and about 3 h for full. Leave this terminal open."
echo "!cd /content && python train_qlora.py --data /content/data --out $OUT --run $RUN $ARGS $HUB $* > /content/log.txt 2>&1; cp /content/log.txt $OUT/$RUN.log; grep -a -o -E '[A-Za-z]*Error: .*' /content/log.txt | cut -c1-300 | tail -3; cat $OUT/$RUN/summary.json" \
  | "$COLAB" exec -s "$S" --timeout 0 $ENVARG

mkdir -p reports/training_runs
"$COLAB" download -s "$S" "$OUT/$RUN/summary.json" "reports/training_runs/$RUN.json"
echo "Done. Commit reports/training_runs/$RUN.json and push (see docs/training_plan.md, step 4)."
