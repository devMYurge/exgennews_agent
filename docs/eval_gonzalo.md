# Gonzalo: run the evaluation (and finish the full training run)

Lucas's Colab account has no GPU left (HTTP 503 on every try since 06:15 on Thu 10 Dec), and his Mac (8 GB) can't hold the model. So **Gonzalo runs the GPU steps on his own Colab account.** Everything is saved on Hugging Face, so nothing has to be copied from Lucas.

## Where things stand (Thu 10 Dec, midday)

| What | Status | Where |
|---|---|---|
| Comparison runs c1–c4 | done; **c1 won** (eval_loss 2.505) | `reports/training_runs/*.json` (branch `qlora-training`), adapters in `advai-news-team/advai-c1-all28` etc. |
| Full run (c1 settings, all data) | **not finished**: an estimated ~200 of ~550 steps saved | checkpoint in `advai-news-team/advai-full` |
| Evaluation | not run yet | this branch (`evaluation`) |

## 0. Setup (once)

Follow `docs/training_plan.md` section 1 (branch `qlora-training`): Colab CLI signed in, `.env` with **your own** `HF_TOKEN` (Write) and `HF_OWNER=advai-news-team`, data downloaded to `data/processed/`. Never share or paste the token.

Shared environment (for scoring):
```bash
conda env update -f environment.yml --prune   # or: conda env create -f environment.yml
conda activate advai-news
```

Keep your laptop **plugged in with sleep off** during every Colab step: if the laptop sleeps, the connection drops and the session stops.

## 1. Finish the full training run (~2 h on a T4)

```bash
git checkout qlora-training && git pull devmyurge qlora-training
scripts/colab_train.sh full --top-layers 0 --targets all
```
It resumes from the checkpoint on Hugging Face. If the connection drops, run the same command again. When it ends, commit `reports/training_runs/full.json` and push.

## 2. Generate the evaluation articles (~30 min on a T4)

```bash
git checkout evaluation && git pull devmyurge evaluation
scripts/colab_eval.sh full        # base model vs the full-run adapter
```
If the full run is not finished yet, test with the c1 adapter first: `scripts/colab_eval.sh c1-all28`.
This writes `reports/eval/<run>/generations.jsonl` and `perplexity.json`.

## 3. Score it and make the blind rating sheets (laptop, ~5 min)

```bash
conda activate advai-news
python scripts/score_eval.py --eval-dir reports/eval/full
git add reports/eval/full && git commit -m "Evaluation of the full run" && git push devmyurge evaluation
```
Then tell the group: everyone rates the articles in `reports/eval/full/human/` **alone** (`docs/evaluation_plan.md`, section 3). Don't open `key.csv`.

## Optional

- Evaluate the comparison adapters too, if GPU time is left: `scripts/colab_eval.sh c4-all28-attn` (and `c2-top14`, `c3-top7`).
- Laptop instead of Colab (needs 16 GB+ RAM, slow): `scripts/local_eval.sh c1-all28` in the conda env. It runs a small test only.

## If something fails

- `STOP: ...` from a script: do what it says (usually `.env`, `docs/training_plan.md` 1.5).
- `HTTP 503 while allocating T4`: your account has no GPU right now. Wait and try again later, or ask Miguel to run the same command.
- Post errors in the group chat with the last lines of the terminal output, or `reports/eval/<run>/eval_log.txt`.
