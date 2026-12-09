#!/usr/bin/env bash
# Generate the evaluation articles on a free Colab T4: base model vs the trained adapter.
#
#   scripts/colab_eval.sh                 # adapter of the full run: MyDrive/advai/adapters/full/final
#   scripts/colab_eval.sh c3-top7/final   # or any other run on YOUR Drive (e.g. a comparison config)
#
# Run it with the Google account that trained the adapter (the adapter is on that account's Drive).
# Takes about 30 minutes. Downloads reports/eval/<run>/generations.jsonl and perplexity.json, then stops the GPU.
# Then, on your laptop:  python scripts/score_eval.py --eval-dir reports/eval/<run>
set -euo pipefail
cd "$(dirname "$0")/.."

ADAPTER=${1:-full/final}
RUN=${ADAPTER%%/*}
COLAB=$(command -v colab || echo "$HOME/.local/bin/colab")
S=eval-$RUN
DRIVE=/content/drive/MyDrive/advai

[ -f data/processed/test.jsonl ] || { echo "missing data/processed/test.jsonl: get it from Gonzalo"; exit 1; }

"$COLAB" stop -s "$S" >/dev/null 2>&1 || true
"$COLAB" new -s "$S" --gpu T4
trap '"$COLAB" stop -s "$S" >/dev/null 2>&1 || true; echo "GPU session $S stopped."' EXIT

"$COLAB" install -s "$S" bitsandbytes
"$COLAB" drivemount -s "$S"
echo '!mkdir -p /content/data' | "$COLAB" exec -s "$S"
"$COLAB" upload -s "$S" scripts/generate_eval.py /content/generate_eval.py
"$COLAB" upload -s "$S" data/processed/test.jsonl /content/data/test.jsonl

echo "Generating with $DRIVE/adapters/$ADAPTER (about 30 min). Leave this terminal open."
echo "!cd /content && python generate_eval.py --adapter $DRIVE/adapters/$ADAPTER --data /content/data --out $DRIVE/eval/$RUN > /content/eval_log.txt 2>&1; cp /content/eval_log.txt $DRIVE/eval/$RUN.log; grep -a -o -E '[A-Za-z]*Error: .*' /content/eval_log.txt | cut -c1-300 | tail -3; cat $DRIVE/eval/$RUN/perplexity.json" \
  | "$COLAB" exec -s "$S" --timeout 0

mkdir -p "reports/eval/$RUN"
"$COLAB" download -s "$S" "$DRIVE/eval/$RUN/generations.jsonl" "reports/eval/$RUN/generations.jsonl"
"$COLAB" download -s "$S" "$DRIVE/eval/$RUN/perplexity.json" "reports/eval/$RUN/perplexity.json"
echo "Done. Next: python scripts/score_eval.py --eval-dir reports/eval/$RUN"
