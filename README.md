# News generation conditioned on outlet, topic and date

Advanced AI group project (IE University, autumn 2026). Project I from the course brief: fine-tuning a GPT-style model for automated news generation. Team: Gonzalo, Lucas and Miguel. Presentation: 14 Dec 2026.

We fine-tuned `Qwen/Qwen3-1.7B-Base` with QLoRA so that, given **outlet, topic, date and headline**, it writes the article in that outlet's style. A demo app (News Style Lab) generates the same story for up to three outlets side by side, and Claude places each one on a political compass with quoted bias bullets.

## Status (12 Dec 2026)

| Part | Status | Where |
|---|---|---|
| Data: CC-News, 6 outlets, cleaned and split | done | `notebooks/01`–`02.1`, `scripts/build_training_set.py`, HF dataset `advai-news-team/advai-news-data` |
| Layer-freezing comparison c1–c4 (2,000 articles each) | done, **c1 (all 28 layers) won** | `reports/training_runs/` |
| Full training run (c1 settings, all 8,776 articles) | done, eval loss **2.443** | HF model `advai-news-team/advai-full` |
| Automatic evaluation (gates G1–G7) | done for full, c1, c2, c3; c4 not evaluated | `reports/eval/<run>/report.md` |
| Human evaluation (gates H1–H4) | **pending**: blind rating sheets to fill | `reports/eval/full/human/` |
| Demo app | done; showcase stories still to generate | `app/`, `docs/app.md` |
| Results in W&B | done | team `adv-ai`, project `adv-ai` |

## Results

Base model vs adapter, on 120 test prompts (20 per outlet) from the held-out snapshots 2018-05 and 2018-07, which the model never saw in training. Full tables in `reports/eval/<run>/report.md`; what each gate means is in `docs/evaluation_plan.md`.

| Run | Adapted layers | Train articles | Eval loss | Perplexity (base 13.86) | Style accuracy (base 0.40, real 0.85) | Gates passed |
|---|---|---|---|---|---|---|
| c1-all28 | all 28, attn + MLP | 2,000 | 2.505 | 12.68 | 0.41 | 4/7 |
| c2-top14 | top 14, attn + MLP | 2,000 | 2.527 | 12.90 | 0.46 | 4/7 |
| c3-top7 | top 7, attn + MLP | 2,000 | 2.544 | 13.09 | 0.40 | 4/7 |
| c4-all28-attn | all 28, attn only | 2,000 | 2.525 | | | not evaluated |
| **full** | all 28, attn + MLP | 8,776 | **2.443** | **12.31** | **0.65** | **6/7** |

- The full run passes fluency (G1), style (G2), stylometrics (G3), no copying (G5), no date leakage (G6) and on-headline (G7).
- It **fails G4, degeneration**: 38% of articles loop and 71% end on their own (gate: at most 5% and at least 80%). The base model is worse on both (55% and 26%), so fine-tuning helped, but not enough. This is the main limitation to report.
- The 2,000-article runs only pass G1, G5, G6 and G7: style needs the full data.

## How it works

1. **Data.** CC-News (`stanford-oval/ccnews`), 6 outlets spanning left to right: dailymail.co.uk, express.co.uk, mirror.co.uk, nypost.com, theguardian.com, usatoday.com. Cleaned, deduplicated, cut at a paragraph boundary at 1,100 words. 8,776 train, 600 validation, 900 test articles; test is the two latest snapshots, so evaluation also checks for date leakage.
2. **Training.** QLoRA (4-bit base, rank-16 LoRA adapters, ~1% of the parameters) with `scripts/train_qlora.py`, on free Colab T4 GPUs driven from our laptops with the Colab CLI (`scripts/colab_train.sh`). Prompt: `Outlet | Topic | Date | Headline`, loss on the article only. Every checkpoint is backed up to a private Hugging Face repo. Details: `docs/training_plan.md`.
3. **Evaluation.** `scripts/colab_eval.sh` generates with base and adapter on a T4; `scripts/score_eval.py` scores the gates on a laptop; `scripts/log_wandb.py` logs to W&B. Plan and thresholds (fixed before seeing results): `docs/evaluation_plan.md`.
4. **Demo.** `app/model_server.py` serves the adapter from a Colab T4 behind a Cloudflare quick tunnel (`scripts/colab_serve.sh`); `app/server.py` runs on the laptop and calls Claude for the bias analysis. See `docs/app.md`.

Prompt styles, retrieval and the fact-check step are described in `docs/prompt_engineering.md` and `docs/ethics.md`.

## Quick start

Laptop (data work, scoring, the app): the shared conda environment.

```bash
conda env create -f environment.yml      # once; later: conda env update -f environment.yml --prune
conda activate advai-news
```

GPU work (training, evaluation, serving the model) runs on Google Colab. See **[SETUP.md](SETUP.md)** for the Colab CLI, the Colab web UI and the `.env` file with your Hugging Face token.

| Task | Command |
|---|---|
| Get the data | `set -a; . ./.env; set +a; uvx --from huggingface_hub hf download advai-news-team/advai-news-data --repo-type dataset --include "processed/*" --local-dir data` |
| Train a configuration | `scripts/colab_train.sh c1` (`c1`–`c4`, or `full --top-layers 0 --targets all`) |
| Evaluate a run | `scripts/colab_eval.sh full`, then `python scripts/score_eval.py --eval-dir reports/eval/full` |
| Quick evaluation on a laptop | `scripts/local_eval.sh c1-all28` |
| Run the demo | `scripts/colab_serve.sh` in one terminal, `uvicorn app.server:app --port 8000` in another |
| Tests | `pytest app/test_app.py scripts/test_score_eval.py` |

Rules for the environment:

- Add a dependency by editing `environment.yml` (pinned version), then run `conda env update -f environment.yml --prune`. Don't `pip install` by hand (the app's extra packages in `app/requirements.txt` are the exception).
- `data/`, `adapters/` and `.env` are git-ignored. Never commit a token; see `CLAUDE.md` and `docs/training_plan.md` 1.5.
- `mlx-lm` installs only on Apple Silicon Macs. We did not use it in the end; all training ran on Colab.

## Layout

```
README.md
SETUP.md               Running on Google Colab GPUs: CLI, web UI, secrets, paths, troubleshooting
CLAUDE.md              Rules for Claude Code (Hugging Face backup, never touch tokens)
environment.yml        Shared conda environment (advai-news)
notebooks/
  01_eda_cc_news.ipynb           EDA of CC-News, outlet shortlist
  02_cleaning_pipeline.ipynb     Cleaning and deduplication into data/interim/
  02.1_eda_clean_data.ipynb      EDA of the cleaned corpus, snapshot markers for date leakage
  03_training.ipynb              LoRA fine-tune walkthrough
  04_gpt_agent_finetuning.ipynb  Grounded GPT agent: QLoRA on retrieval-grounded examples
  05_experiments.ipynb           Variants × prompt styles, writes data/generations/
  06_evaluation.ipynb            Evaluation walkthrough
  07_platform.ipynb              Prototype of the Explorer and Generator views
scripts/
  build_training_set.py   Builds train/valid/test from the cleaned corpus
  train_qlora.py          QLoRA training (resumes, backs up to Hugging Face)
  colab_train.sh          Train one configuration on a Colab T4 from the laptop
  generate_eval.py        Generations and perplexity, base vs adapter
  colab_eval.sh           Run generate_eval.py on a Colab T4
  local_eval.sh           Small evaluation on a laptop, no GPU
  score_eval.py           Gates G1–G7 and human ratings into report.md
  log_wandb.py            Training runs and evaluation results to W&B
  colab_serve.sh          Serve the model for the demo from a Colab T4
app/                      News Style Lab: server.py, model_server.py, claude_bias.py, static/, showcase/
reports/
  training_runs/          One JSON per training run (losses, speed, memory)
  eval/<run>/             report.md, perplexity.json, generations.jsonl, scores_per_article.csv
  eval/full/human/        Blind rating sheets (don't open key.csv until everyone has rated)
  figures/                EDA figures
docs/
  training_plan.md        QLoRA layer-freezing comparison and full run
  evaluation_plan.md      Gates and thresholds
  artifacts.md            Where models, checkpoints and results are saved
  app.md                  Demo app: setup, run, demo-day checklist
  prompt_engineering.md   Prompt and retrieval techniques, prompt styles
  ethics.md               Risks, mitigations and the verification pipeline
  research.md             State of the art, data, model, sources
  eval_gonzalo.md         Hand-over notes for the evaluation run
  brief/                  Course brief and kick-off deck
  slides/                 Pitch slides
```

## Deliverables (from the course brief)

1. Written document with codebase, methodology and findings.
2. Code with the implementation (this repository).
3. Presentation of outcomes and learnings.

## Still to do

- Fill the blind human rating sheets (`reports/eval/full/human/ratings_<name>.csv`), then run `python scripts/score_eval.py --eval-dir reports/eval/full` to add gates H1–H4.
- Generate the showcase stories for the demo (`python -m app.make_showcase`, `docs/app.md` section 3) while a model server is online.
- Optional: evaluate c4 (`scripts/colab_eval.sh c4-all28-attn`).
