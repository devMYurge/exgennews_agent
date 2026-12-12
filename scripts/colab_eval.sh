#!/usr/bin/env bash
# Generate the evaluation articles on a free Colab T4: base model vs a trained adapter.
#
#   scripts/colab_eval.sh            # the full run: adapter from huggingface.co/$HF_OWNER/advai-full
#   scripts/colab_eval.sh c1-all28   # or a comparison run (c1-all28, c2-top14, c3-top7, c4-all28-attn)
#   scripts/colab_eval.sh full full-t07-rp11 --temperature 0.7 --repetition-penalty 1.1
#                                    # other sampling settings, saved under reports/eval/<second argument>
#
# The adapter is downloaded from the team's private Hugging Face repo, so any teammate can run this.
# Needs HF_TOKEN and HF_OWNER in .env (docs/training_plan.md, 1.5). Takes about 30 minutes.
# Downloads reports/eval/<run>/generations.jsonl and perplexity.json, then stops the GPU.
# Then, on your laptop:  python scripts/score_eval.py --eval-dir reports/eval/<run>
set -euo pipefail
cd "$(dirname "$0")/.."

RUN=${1:-full}
NAME=${2:-$RUN}           # folder name under reports/eval/
EXTRA="${*:3}"            # anything else goes to generate_eval.py (sampling settings)
COLAB=$(command -v colab || echo "$HOME/.local/bin/colab")
S=eval-$NAME
OUT=/content/eval/$NAME

[ -f .env ] && { set -a; . ./.env; set +a; }
[ -n "${HF_TOKEN:-}" ] && [ -n "${HF_OWNER:-}" ] || { echo "STOP: HF_TOKEN and HF_OWNER are not set in .env (docs/training_plan.md, 1.5)."; exit 1; }
[ -f data/processed/test.jsonl ] || { echo "missing data/processed/test.jsonl: see docs/training_plan.md, 1.4"; exit 1; }
ADAPTER=$HF_OWNER/advai-$RUN

"$COLAB" stop -s "$S" >/dev/null 2>&1 || true
"$COLAB" new -s "$S" --gpu T4
trap '"$COLAB" stop -s "$S" >/dev/null 2>&1 || true; echo "GPU session $S stopped."' EXIT

"$COLAB" install -s "$S" bitsandbytes
echo '!mkdir -p /content/data' | "$COLAB" exec -s "$S"
"$COLAB" upload -s "$S" scripts/generate_eval.py /content/generate_eval.py
"$COLAB" upload -s "$S" data/processed/test.jsonl /content/data/test.jsonl

echo "Generating with $ADAPTER (about 30 min). Leave this terminal open."
echo "!cd /content && python generate_eval.py --adapter $ADAPTER --data /content/data --out $OUT $EXTRA > /content/eval_log.txt 2>&1; grep -a -o -E '[A-Za-z]*Error: .*' /content/eval_log.txt | cut -c1-300 | tail -3; cat $OUT/perplexity.json" \
  | "$COLAB" exec -s "$S" --timeout 0 --env "HF_TOKEN=$HF_TOKEN"

mkdir -p "reports/eval/$NAME"
"$COLAB" download -s "$S" "$OUT/generations.jsonl" "reports/eval/$NAME/generations.jsonl"
"$COLAB" download -s "$S" "$OUT/perplexity.json" "reports/eval/$NAME/perplexity.json"
"$COLAB" download -s "$S" "$OUT/settings.json" "reports/eval/$NAME/settings.json"
"$COLAB" download -s "$S" /content/eval_log.txt "reports/eval/$NAME/eval_log.txt"
echo "Done. Next: python scripts/score_eval.py --eval-dir reports/eval/$NAME"
