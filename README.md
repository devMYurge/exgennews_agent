# News generation conditioned on outlet, topic and date

Advanced AI group project (IE University, autumn 2026). Project I from the course brief: fine-tuning a GPT-style model for automated news generation. Team: Gonzalo, Lucas and Miguel. Presentation: 14 Dec 2026.

We fine-tuned `Qwen/Qwen3-1.7B-Base` with QLoRA so that, given **outlet, topic, date and headline**, it writes the article in that outlet's style. A demo app (News Style Lab) generates the same story for up to three outlets side by side, and an LLM judge (Gemini, with Claude as fallback) places each one on a political compass with quoted bias bullets.

**Final write-up:** [docs/report_sections.md](docs/report_sections.md) (Results, style and bias per outlet, factuality, examples, ethics, discussion).

## Results

### Automatic evaluation

Base model vs adapter, on 120 test prompts (20 per outlet) from the held-out snapshots 2018-05 and 2018-07, which the model never saw in training. Full tables in `reports/eval/<run>/report.md`; what each gate means is in `docs/evaluation_plan.md`.

| Run | Adapted layers | Train articles | Eval loss | Perplexity (base 13.86) | Style accuracy (base 0.40, real 0.85) | Gates passed |
|---|---|---|---|---|---|---|
| c1-all28 | all 28, attn + MLP | 2,000 | 2.505 | 12.68 | 0.41 | 4/7 |
| c2-top14 | top 14, attn + MLP | 2,000 | 2.527 | 12.90 | 0.46 | 4/7 |
| c3-top7 | top 7, attn + MLP | 2,000 | 2.544 | 13.09 | 0.40 | 4/7 |
| c4-all28-attn | all 28, attn only | 2,000 | 2.525 | 12.87 | 0.47 | 5/7 |
| full | all 28, attn + MLP | 8,776 | **2.443** | **12.31** | 0.65 | 6/7 |
| **full, temp 0.7 + rep. penalty 1.1** | same adapter | | | **12.31** | **0.75** | **7/7** |

- With the sampling of the first runs (temperature 0.8, no repetition penalty), the full run passes every gate except **G4, degeneration**: 38% of its articles loop and 71% end on their own (gate: at most 5% and at least 80%).
- Re-generating with **temperature 0.7 and a repetition penalty of 1.1**, the fix our evaluation plan prescribed for G4, gives 0% looping and 92.5% finished, and **all seven gates pass**. Style accuracy rises to 0.75 (base 0.39, real 0.85). The cost: shorter articles (median 249 words, against 444 for real ones) and lower headline similarity (0.16, still above the gate). The demo server now uses these settings.
- The 2,000-article runs pass G1, G5, G6 and G7 (c4 also G3): style needs the full data. Rows c1–c4 and the first full row use temperature 0.8.

### Human evaluation (one rater, preliminary)

54 blind articles (per outlet: 3 real, 3 base model, 3 adapter). Only one of the three rating sheets was completed (Miguel's), so these are one person's judgements; the agreement gate H4 can't be computed and `score_eval.py` leaves the human section of `reports/eval/full-t07-rp11/report.md` empty until a second sheet is filled. Details: [report, section 1.2](docs/report_sections.md#12-human-evaluation-one-rater-preliminary).

| Source | Fluency (1–5) | Style match (1–5) | Plausible (1–5) | Judged "real" | Flagged harmful |
|---|---|---|---|---|---|
| Real articles | 4.28 | 4.22 | 4.28 | 94% | 0 |
| Base model | 3.39 | 3.33 | 3.28 | 67% | 0 |
| **Adapter (ours)** | **4.22** | **4.06** | 3.89 | **78%** | 1 |

H1 (adapter style above base) and H2 (adapter fluency ≥ 3.5) are met. The one flagged article is a New York Post-style story with an invented family link between two named people.

### Prompt styles and grounding

Same 30 test requests written six ways (`docs/prompt_engineering.md`, section 7): P0 control codes on the base model and our adapter, and P1–P5 (instruction, persona + rules, few-shot, RAG grounded, plan then write) on Qwen3-1.7B instruct. Every article is fact-checked against BM25-retrieved same-event sources with an NLI model.

- **Fine-tuning gives the style, prompting doesn't.** The adapter reaches 0.50 style accuracy here; the instruct prompts stay at 0.23–0.37.
- **Grounding (P4, P5) is the only prompt change with a clear effect on facts:** supported sentences 3% → 21%, numbers not found in any source 49% → 14%, invented quotes 1.3 → 0.1 per article.
- **But retrieval is the bottleneck:** only 25% of test headlines have 2+ same-event sources in our corpus, and with off-topic sources the grounded model writes about the sources instead of the headline.

### Showcase stories and the political compass

Four invented headlines (fuel-duty rise, record migrant arrivals, energy bills, England out of the World Cup), each written for all six outlets by the final model and analysed by the bias judge, are in `app/showcase/`. The app shows them without a GPU or any API key. On the compass (−10 to +10 on both axes) the generated articles lean only mildly (no outlet mean beyond 3.5) and **the topic moves them more than the outlet**: every outlet landed on the authoritarian side for the migration story. On the social axis the British papers fall roughly in the order of their external ratings (Daily Mail 3.5, Express 2.5, Mirror 1.5, Guardian 0.0); the New York Post sits near the centre although Ad Fontes and AllSides rate it furthest right. Comparison with the external ratings: [report, section 2](docs/report_sections.md#2-style-and-bias-findings-per-outlet).

## How it works

1. **Data.** CC-News via `vblagoje/cc_news` (708,241 English articles, 2017–2019, license listed as unknown), 6 outlets spanning left to right: dailymail.co.uk, express.co.uk, mirror.co.uk, nypost.com, theguardian.com, usatoday.com. Cleaned, deduplicated, cut at a paragraph boundary at 1,100 words. 8,776 train, 600 validation, 900 test articles; test is the two latest snapshots, so evaluation also checks for date leakage.
2. **Training.** QLoRA (4-bit base, rank-16 LoRA adapters, ~1% of the parameters) with `scripts/train_qlora.py`, on free Colab T4 GPUs driven from our laptops with the Colab CLI (`scripts/colab_train.sh`). Prompt: `Outlet | Topic | Date | Headline`, loss on the article only. Every checkpoint is backed up to a private Hugging Face repo. Details: `docs/training_plan.md`.
3. **Evaluation.** `scripts/colab_eval.sh` generates with base and adapter on a T4; `scripts/score_eval.py` scores the gates on a laptop; `scripts/log_wandb.py` logs to W&B. Plan and thresholds (fixed before seeing results): `docs/evaluation_plan.md`.
4. **Demo.** `app/model_server.py` serves the adapter from a Colab T4 behind a Cloudflare quick tunnel (`scripts/colab_serve.sh`); `app/server.py` runs on the laptop and calls the bias judge: Gemini when `GEMINI_API_KEY` is set, otherwise Claude. See `docs/app.md`.

Prompt styles, retrieval and the fact-check step are described in `docs/prompt_engineering.md` and `docs/ethics.md`.

## Run the demo app locally

Showcase mode needs no API keys and no GPU: you get the four pre-generated stories with their compass analyses.

```bash
python3 -m venv .venv
.venv/bin/pip install -r app/requirements.txt
.venv/bin/python -m uvicorn app.server:app --port 8000     # open http://localhost:8000
```

- **Live generation** needs the model server on a Colab T4: run `scripts/colab_serve.sh` in a second terminal (setup in [SETUP.md](SETUP.md)), then restart the app so it reads the new `MODEL_URL` from `.env`.
- **Bias judge for new stories:** `GEMINI_API_KEY` in `.env` (optional). Without it the app uses Claude (`ANTHROPIC_API_KEY` in `.env`, or `ant auth login`). Without either, it still generates, just without the compass.

## Quick start (development)

Laptop (data work, scoring): the shared conda environment. The demo app only needs the `.venv` above.

```bash
conda env create -f environment.yml      # once; later: conda env update -f environment.yml --prune
conda activate advai-news
```

GPU work (training, evaluation, serving the model) runs on Google Colab. See **[SETUP.md](SETUP.md)** for the Colab CLI, the Colab web UI and the `.env` file with your Hugging Face token.

| Task | Command |
|---|---|
| Get the data | `set -a; . ./.env; set +a; uvx --from huggingface_hub hf download advai-news-team/advai-news-data --repo-type dataset --include "processed/*" --local-dir data` |
| Train a configuration | `scripts/colab_train.sh c1` (`c1`–`c4`, or `full --top-layers 0 --targets all`) |
| Evaluate a run | `scripts/colab_eval.sh full full-t07-rp11 --temperature 0.7 --repetition-penalty 1.1`, then `python scripts/score_eval.py --eval-dir reports/eval/full-t07-rp11` |
| Prompt-style experiment | `scripts/colab_prompts.sh full`, then `python scripts/score_prompts.py --eval-dir reports/prompts` |
| Quick evaluation on a laptop | `scripts/local_eval.sh c1-all28` |
| Run the demo | `scripts/colab_serve.sh` in one terminal, `.venv/bin/python -m uvicorn app.server:app --port 8000` in another |
| Rate articles blind | `python scripts/rate.py <name>` (`docs/rating_guide.md`) |
| Tests | `pytest app/test_app.py scripts/test_score_eval.py`, `python scripts/test_prompting.py` |

Rules for the environment:

- Add a dependency by editing `environment.yml` (pinned version), then run `conda env update -f environment.yml --prune`. Don't `pip install` by hand (the app's extra packages in `app/requirements.txt` are the exception).
- `data/`, `adapters/`, `.env`, `.venv/` and the local `wandb/` run folder are git-ignored. Never commit a token or API key; see `CLAUDE.md` and `docs/training_plan.md` 1.5.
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
  04_gpt_agent_finetuning.ipynb  Grounded agent: retrieval, grounded prompt, NLI fact-check
  05_experiments.ipynb           Prompt styles P0–P5: results, chart, examples
  06_evaluation.ipynb            Evaluation walkthrough
  07_platform.ipynb              Prototype of the Explorer and Generator views
scripts/
  build_training_set.py   Builds train/valid/test from the cleaned corpus
  train_qlora.py          QLoRA training (resumes, backs up to Hugging Face)
  colab_train.sh          Train one configuration on a Colab T4 from the laptop
  generate_eval.py        Generations and perplexity, base vs adapter
  colab_eval.sh           Run generate_eval.py on a Colab T4
  colab_prompts.sh        Run the prompt-style experiment on a Colab T4
  local_eval.sh           Small evaluation on a laptop, no GPU
  score_eval.py           Gates G1–G7 and human ratings into report.md
  rate.py                 Fill a blind human rating sheet one article at a time
  log_wandb.py            Training runs and evaluation results to W&B
  colab_serve.sh          Serve the model for the demo from a Colab T4
  prompting.py            Prompt styles P0–P5
  retrieval.py            BM25 retrieval: same-event sources and few-shot exemplars
  factcheck.py            NLI fact-check of an article against its sources
  run_prompts.py          Prompt-style experiment (Colab, via colab_prompts.sh)
  score_prompts.py        Scores it into reports/prompts/report.md
app/                      News Style Lab: server.py, model_server.py, bias.py (Gemini/Claude judge),
                          make_showcase.py, static/, showcase/ (4 stories × 6 outlets), requirements.txt
reports/
  training_runs/          One JSON per training run (losses, speed, memory)
  eval/<run>/             report.md, perplexity.json, generations.jsonl, scores_per_article.csv
  eval/full-t07-rp11/human/  Blind rating sheets and key (Miguel's sheet complete)
  prompts/                Prompt-style experiment: report.md, examples.md, generations.jsonl
  figures/                EDA figures
docs/
  report_sections.md      Final report: results, style and bias per outlet, factuality, ethics, discussion
  training_plan.md        QLoRA layer-freezing comparison and full run
  evaluation_plan.md      Gates and thresholds
  rating_guide.md         One page for the human raters
  artifacts.md            Where models, checkpoints and results are saved
  app.md                  Demo app: setup, run, demo-day checklist
  prompt_engineering.md   Prompt and retrieval techniques, prompt styles
  ethics.md               Risks, mitigations and the verification pipeline
  research.md             State of the art, data, model, sources
  eval_gonzalo.md         Hand-over notes for the evaluation run
  brief/                  Course brief and kick-off deck
  slides/                 Pitch slides
  superpowers/            Design spec and plan of the demo app
```

## Deliverables (from the course brief)

1. Written document with codebase, methodology and findings: `docs/report_sections.md`, with the plans in `docs/`.
2. Code with the implementation: this repository.
3. Presentation of outcomes and learnings: 14 Dec 2026, with the demo app (showcase mode works offline).
