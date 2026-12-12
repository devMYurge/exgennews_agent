# Where the models, checkpoints and results are

Everything is on the team's private Hugging Face organization `advai-news-team` (members need a **Write** token in `.env`, see `docs/training_plan.md` 1.5), in W&B, and in this repo.

## Models (one Hugging Face repo per run)

| Run | Repo | Adapted layers | Train articles | Eval loss | Eval gates |
|---|---|---|---|---|---|
| c1 | `advai-news-team/advai-c1-all28` | all 28, attention + MLP | 2,000 | 2.505 | 4/7 |
| c2 | `advai-news-team/advai-c2-top14` | top 14, attention + MLP | 2,000 | 2.527 | 4/7 |
| c3 | `advai-news-team/advai-c3-top7` | top 7, attention + MLP | 2,000 | 2.544 | 4/7 |
| c4 | `advai-news-team/advai-c4-all28-attn` | all 28, attention only | 2,000 | 2.525 | 5/7 |
| **full** | `advai-news-team/advai-full` | all 28, attention + MLP | all 8,776 | **2.443** | 6/7; **7/7** with temperature 0.7 and repetition penalty 1.1 (`reports/eval/full-t07-rp11`) |

Each repo has:
- the **final adapter** and tokenizer at the root (load with `PeftModel.from_pretrained`, see its model card)
- `last-checkpoint/`: **resumable** checkpoint with optimizer state. `scripts/colab_train.sh <config>` continues from it
- `training_summary.json`: hyperparameters and final numbers
- `eval/`: `report.md`, `perplexity.json`, `generations.jsonl`, `scores_per_article.csv` (when evaluated)
- `README.md`: model card with how to load, resume and evaluate

## Data and results

- `advai-news-team/advai-news-data` (dataset): `processed/` train/valid/test, `interim/` cleaned corpus, and `results/` (copy of `reports/training_runs/` and `reports/eval/`, without the blind rating key)
- Git: `reports/training_runs/*.json`, `reports/eval/<run>/` (each with `settings.json`: the sampling it used), the blind human rating sheets in `reports/eval/full-t07-rp11/human/` (don't open `key.csv` until everyone has rated), and the prompt-style experiment in `reports/prompts/`
- W&B: team `adv-ai`, project `adv-ai` (https://forge.coreweave.com/wandb/adv-ai/adv-ai): configs, loss and learning-rate curves, evaluation metrics, sample generations, comparison table. Update with `scripts/log_wandb.py` (`--runs <run>` for one run)

## Common tasks

```bash
scripts/colab_train.sh full --top-layers 0 --targets all   # resume/extend the full run (from last-checkpoint/)
scripts/colab_eval.sh c4-all28-attn                         # evaluate a run on a Colab T4 (~45 min)
python scripts/score_eval.py --eval-dir reports/eval/c4-all28-attn
python scripts/log_wandb.py --runs c4-all28-attn            # add it to W&B
```

Not saved: the Colab training logs (`log.txt`) from runs where Google Drive was not mounted, since they lived on the Colab VM only.
