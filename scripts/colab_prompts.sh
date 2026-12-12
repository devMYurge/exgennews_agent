#!/usr/bin/env bash
# The prompt-style experiment on a free Colab T4: P0 (base and our adapter) and P1-P5 (Qwen3-1.7B instruct),
# with BM25 sources and the NLI fact-check. See docs/prompt_engineering.md.
#
#   scripts/colab_prompts.sh                 # adapter from huggingface.co/$HF_OWNER/advai-full
#   scripts/colab_prompts.sh full --per-outlet 3   # anything after the run name goes to run_prompts.py
#
# Needs HF_TOKEN and HF_OWNER in .env (docs/training_plan.md, 1.5) and data/processed/{train,valid,test}.jsonl.
# Takes about 45 minutes. Downloads reports/prompts/generations.jsonl and retrieval.json, then stops the GPU.
# Then, on your laptop:  python scripts/score_prompts.py --eval-dir reports/prompts
set -euo pipefail
cd "$(dirname "$0")/.."

RUN=${1:-full}
EXTRA="${*:2}"
COLAB=$(command -v colab || echo "$HOME/.local/bin/colab")
S=prompts-$RUN
OUT=/content/prompts

[ -f .env ] && { set -a; . ./.env; set +a; }
[ -n "${HF_TOKEN:-}" ] && [ -n "${HF_OWNER:-}" ] || { echo "STOP: HF_TOKEN and HF_OWNER are not set in .env (docs/training_plan.md, 1.5)."; exit 1; }
for f in train valid test; do
  [ -f "data/processed/$f.jsonl" ] || { echo "missing data/processed/$f.jsonl: see docs/training_plan.md, 1.4"; exit 1; }
done
ADAPTER=$HF_OWNER/advai-$RUN

"$COLAB" stop -s "$S" >/dev/null 2>&1 || true
"$COLAB" new -s "$S" --gpu T4
trap '"$COLAB" stop -s "$S" >/dev/null 2>&1 || true; echo "GPU session $S stopped."' EXIT

"$COLAB" install -s "$S" bitsandbytes
echo '!mkdir -p /content/data /content/code' | "$COLAB" exec -s "$S"
for f in run_prompts.py prompting.py retrieval.py factcheck.py; do
  "$COLAB" upload -s "$S" "scripts/$f" "/content/code/$f"
done
for f in train valid test; do
  "$COLAB" upload -s "$S" "data/processed/$f.jsonl" "/content/data/$f.jsonl"
done

echo "Generating with $ADAPTER and Qwen3-1.7B (about 45 min). Leave this terminal open."
echo "!cd /content/code && python run_prompts.py --adapter $ADAPTER --data /content/data --out $OUT $EXTRA > /content/prompts_log.txt 2>&1; grep -a -o -E '[A-Za-z]*Error: .*' /content/prompts_log.txt | cut -c1-300 | tail -3; tail -2 /content/prompts_log.txt" \
  | "$COLAB" exec -s "$S" --timeout 0 --env "HF_TOKEN=$HF_TOKEN"

mkdir -p reports/prompts
"$COLAB" download -s "$S" "$OUT/generations.jsonl" reports/prompts/generations.jsonl
"$COLAB" download -s "$S" "$OUT/retrieval.json" reports/prompts/retrieval.json
"$COLAB" download -s "$S" /content/prompts_log.txt reports/prompts/run_log.txt
echo "Done. Next: python scripts/score_prompts.py --eval-dir reports/prompts"
