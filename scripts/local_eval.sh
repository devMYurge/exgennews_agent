#!/usr/bin/env bash
# Run the evaluation on your own laptop (no Colab, no GPU needed), in the shared conda environment:
#   conda env update -f environment.yml --prune && conda activate advai-news
#   scripts/local_eval.sh c1-all28            # small test: 6 prompts, 10 articles for perplexity
#   scripts/local_eval.sh c1-all28 --per-outlet 20 --ppl-n 300 --max-new-tokens 700   # full size (slow on a laptop)
# Real numbers come from scripts/colab_eval.sh on a T4; these use few articles and short generations.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:-full}
[ -f .env ] && { set -a; . ./.env; set +a; }
[ -n "${HF_TOKEN:-}" ] && [ -n "${HF_OWNER:-}" ] || { echo "STOP: HF_TOKEN and HF_OWNER are not set in .env (docs/training_plan.md, 1.5)."; exit 1; }
python scripts/generate_eval.py \
  --adapter "$HF_OWNER/advai-$RUN" --data data/processed --out "reports/eval-smoke/$RUN" \
  --per-outlet 1 --ppl-n 10 --max-new-tokens 200 --batch 2 "${@:2}"
