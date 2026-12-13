# Setup: running on a Google Colab GPU

Laptops handle the data work, scoring and the demo app's web server (see the conda setup in the [README](README.md#quick-start-development)). To just run the demo app, see section 0.1: it needs no GPU. Everything that needs a GPU runs on a free **Colab T4**: QLoRA training, generating the evaluation articles, and serving the model for the demo.

There are two ways to use Colab:

- **A. The Colab CLI (recommended, macOS/Linux).** Our scripts `scripts/colab_train.sh`, `colab_eval.sh` and `colab_serve.sh` start a T4, upload what they need, run, download the results and stop the GPU. You never open the Colab web page. Sections 1–7.
- **B. The Colab web UI (Windows, or when the CLI fails).** Same Python scripts, run from notebook cells. Section 8.

Last checked on 2026-12-13 with `google-colab-cli` 0.8.1 on macOS.

## 0. What runs where

| Step | Where | Command | Time on a T4 |
|---|---|---|---|
| EDA, cleaning, building the training set | laptop (or Colab CPU for the full corpus) | `notebooks/01`–`02.1`, `scripts/build_training_set.py` | |
| Training a comparison run (2,000 articles) | Colab T4 | `scripts/colab_train.sh c1` | ~40 min |
| Full training run (8,776 articles, ~550 steps) | Colab T4 | `scripts/colab_train.sh full --top-layers 0 --targets all` | ~3 h, usually 2 sessions |
| Evaluation generations + perplexity | Colab T4 | `scripts/colab_eval.sh full` | ~30–45 min |
| Scoring the gates, W&B logging | laptop | `python scripts/score_eval.py --eval-dir reports/eval/full` | minutes |
| Demo model server | Colab T4 | `scripts/colab_serve.sh` | ~3 min to load |
| Demo web app | laptop | `.venv/bin/python -m uvicorn app.server:app --port 8000` | |

## 0.1 Run the demo app locally (no GPU)

From the project root, with Python 3.10 or later:

```bash
python3 -m venv .venv                          # once
.venv/bin/pip install -r app/requirements.txt  # once
.venv/bin/python -m uvicorn app.server:app --port 8000
```

Open http://localhost:8000. With no model server the app says "Model offline · showcase mode" and shows the four pre-generated stories in `app/showcase/` with their compass analyses; no API key or GPU is needed for that.

- **Live generation:** start the model server on a Colab T4 with `scripts/colab_serve.sh` (sections 1–6 for the CLI and `.env`). It writes `MODEL_URL` and `MODEL_KEY` to `.env`; restart the app afterwards.
- **Bias judge for new stories:** add `GEMINI_API_KEY=...` to `.env` yourself (key from aistudio.google.com). It is optional: without it the app falls back to Claude (`ANTHROPIC_API_KEY` in `.env`, or `ant auth login`). Without either, articles are generated without the compass.
- `.venv/` is git-ignored. Tests: `.venv/bin/python -m pytest app/test_app.py`.

## 1. Requirements

- **macOS or Linux** for the CLI. Windows: use section 8, or ask a teammate.
- **A Google account.** The free tier is enough: with 0 compute units we got a CPU runtime (about 13 GB RAM) and a Tesla T4 GPU (15 GB). Free GPU time isn't guaranteed, and sessions end after a few hours or when idle.
- **[uv](https://docs.astral.sh/uv/)**, which installs the CLI and the Python it needs (3.12+). On macOS: `brew install uv`, or `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- **A Hugging Face account in the `advai-news-team` organization** and your own **Write** token in `.env` (section 6). The data, every adapter and every checkpoint live there.

## 2. Install the CLI

```bash
uv tool install google-colab-cli
colab version
```

If your shell can't find `colab`, use `~/.local/bin/colab`, or run `uv tool update-shell` once and open a new terminal. Upgrade later with `colab update --install`.

## 3. Sign in (once per machine)

Do this in a normal Terminal window, not inside an editor or a chat, because it asks you to paste a code.

```bash
colab usage
```

1. Open the URL it prints and sign in with your Google account. Approve **everything**, including Google Drive (it holds the training checkpoints).
2. Copy the authorization code Google shows and paste it at the `Enter the authorization code:` prompt.

It is done when it prints `Current balance: 0.00 compute units` (fine on the free tier). The token is stored in your OS keychain. `colab logout` signs you out. Never paste the authorization code anywhere else: it grants access to your Google account.

## 4. Get the data (once)

The training files are git-ignored. They are in the team's private Hugging Face dataset. After setting up `.env` (section 6), from the project root:

```bash
set -a; . ./.env; set +a
uvx --from huggingface_hub hf download advai-news-team/advai-news-data --repo-type dataset --include "processed/*" --local-dir data
ls data/processed      # build_info.json  test.jsonl  train.jsonl  valid.jsonl
```

For the full cleaned corpus (668 MB, for EDA) use `--include "interim/*"`.

## 5. Run the GPU steps

All three scripts read `.env`, start a T4 session, and **stop the GPU when they exit**, including on Ctrl-C or an error. Run them from the project root, on a plugged-in laptop with sleep off (macOS: prefix the command with `caffeinate -i`).

```bash
scripts/colab_train.sh c1                                   # c1 | c2 | c3 | c4 (docs/training_plan.md)
scripts/colab_train.sh full --top-layers 0 --targets all    # the final run, c1's settings
scripts/colab_eval.sh full                                  # or c1-all28, c2-top14, c3-top7, c4-all28-attn
scripts/colab_serve.sh                                      # demo model server (docs/app.md)
```

- **Training resumes.** If the session dies, the laptop sleeps or Wi-Fi drops, run the **same command again**. It continues from the last checkpoint (every 25 steps for c1–c4, every 50 for full) on Drive or Hugging Face. Training runs detached on the VM, so a dropped laptop connection alone doesn't stop it.
- **The first `drivemount`** prints a link: approve it with the **same Google account** you signed in with, or it fails with HTTP 400. If Drive doesn't mount, training carries on with Hugging Face as the only backup, which is enough to resume.
- **Results come back to git:** `reports/training_runs/<run>.json` after training, `reports/eval/<run>/` after evaluation. Then score on the laptop:
  ```bash
  conda activate advai-news
  python scripts/score_eval.py --eval-dir reports/eval/full
  python scripts/log_wandb.py --runs full     # optional: update W&B
  ```
- **The demo server** writes `MODEL_URL` and `MODEL_KEY` to `.env`, so the app finds it. Keep that terminal open; Ctrl-C stops the GPU.

### Running something by hand

To run your own notebook or script on a GPU:

```bash
cd notebooks
colab new -s mysession --gpu T4
colab install -s mysession bitsandbytes langdetect
colab exec -s mysession -f 06_evaluation.ipynb --timeout 0
colab stop -s mysession
```

- **Always pass `--timeout 0`** to `exec`. By default the CLI gives up after 30 seconds without output, and model or dataset downloads are silent for longer.
- The CLI writes `<name>_output.ipynb` next to the notebook. Execution stops at the first failing cell; the output notebook is still written.
- Run Python or shell lines directly: `echo '!nvidia-smi' | colab exec -s mysession`.
- One-shot script on a fresh GPU that is released afterwards: `colab run --gpu T4 --timeout 0 script.py`.
- **Always `colab stop`** when done. `colab sessions` lists what is running; `colab stop --all` stops everything.

## 6. Secrets: the `.env` file

The scripts read `HF_TOKEN` and `HF_OWNER` from `.env` in the project root (git-ignored).

1. Make a **Write** token: huggingface.co → avatar → Settings → Access Tokens → Create new token → type Write.
2. Open the file yourself: `touch .env && open -e .env` and add:
   ```
   HF_TOKEN=hf_your_token_here
   HF_OWNER=advai-news-team
   ```
3. Check that git ignores it: `git check-ignore .env` must print `.env`.

`colab_train.sh` checks the token with Hugging Face before it starts a GPU and prints `STOP: ...` if anything is wrong. Don't bypass that check (see `CLAUDE.md`). For the demo, `.env` can also hold `GEMINI_API_KEY` (the bias judge) and, as a fallback, `ANTHROPIC_API_KEY` (or use `ant auth login`). `colab_serve.sh` adds `MODEL_URL` and `MODEL_KEY` itself.

Notebooks run through the CLI can't read the Colab Secrets vault. Pass secrets as environment variables instead: `colab exec ... --env HF_TOKEN="$HF_TOKEN"`. Never print a secret in a notebook: `_output.ipynb` files save every printed value.

**Tokens are personal.** Never send one to anyone (group chat, e-mail, Claude or any chatbot). If one leaks, delete it on the Access Tokens page and make a new one.

## 7. Paths on the Colab VM

The runtime's working folder is `/content`. The scripts use these paths:

| What | Path on Colab | Comes from / goes to |
|---|---|---|
| Training and test data | `/content/data/{train,valid,test}.jsonl` | uploaded from `data/processed/` |
| Scripts | `/content/train_qlora.py`, `/content/generate_eval.py`, `/content/model_server.py` | uploaded from `scripts/`, `app/` |
| Checkpoints and final adapter (Drive mounted) | `/content/drive/MyDrive/advai/adapters/<run>/` | your Google Drive |
| Checkpoints (Drive not mounted) | `/content/adapters/<run>/` | lost when the VM ends; the Hugging Face copy remains |
| Hugging Face backup | `huggingface.co/advai-news-team/advai-<run>` | `last-checkpoint/` (resumable) + final adapter |
| Training log | `/content/log.txt`, copied to `<out>/<run>.log` | |
| Evaluation output | `/content/eval/<run>/` | downloaded to `reports/eval/<run>/` |
| Model cache | `/root/.cache/huggingface/` | re-downloaded each new session (~3.5 GB base model) |

Copy files by hand with `colab upload -s NAME LOCAL REMOTE`, `colab download -s NAME REMOTE LOCAL` and `colab ls -s NAME /content`. Download anything you need **before** stopping the session: the VM disk is wiped. Where every model and result ends up is listed in `docs/artifacts.md`.

## 8. Colab web UI (no CLI)

1. colab.research.google.com → **New notebook** → Runtime → **Change runtime type** → **T4 GPU** → Save. Check with `!nvidia-smi`.
2. **Secrets** (key icon on the left): add `HF_TOKEN` with your Write token and turn on notebook access.
3. **Files** (folder icon): upload the script you need (`scripts/train_qlora.py`, `scripts/generate_eval.py` or `app/model_server.py`). Get the data from Hugging Face in a cell instead of uploading it:
   ```python
   import os
   from google.colab import userdata
   os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
   !pip install -q bitsandbytes
   !hf download advai-news-team/advai-news-data --repo-type dataset --include "processed/*" --local-dir /content/hfdata
   !mkdir -p /content/data && cp /content/hfdata/processed/*.jsonl /content/data/
   ```
4. **Train** (mount Drive so checkpoints survive; `--hub-repo` is required):
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   !python /content/train_qlora.py --data /content/data --out /content/drive/MyDrive/advai/adapters \
       --run full --top-layers 0 --targets all --save-steps 50 --eval-steps 100 --hub-repo advai-news-team/advai-full
   ```
   Flags for each comparison run are in `scripts/colab_train.sh`. Afterwards download `<out>/<run>/summary.json` and save it as `reports/training_runs/<run>.json`.
5. **Evaluate:**
   ```python
   !python /content/generate_eval.py --adapter advai-news-team/advai-full --data /content/data --out /content/eval/full
   ```
   Download `generations.jsonl` and `perplexity.json` from `/content/eval/full/` into `reports/eval/full/`, then score on the laptop (section 5).

The web UI disconnects an idle browser tab after a while and stops the runtime when the tab closes. Keep the tab open and in front during long runs; if it disconnects, rerun the training cell, which resumes.

## 9. GPU tips

- **T4 = 15 GB, no bfloat16.** The scripts load the model in 4-bit with float16 compute and train with `fp16=True`. Don't switch to `bf16` on a T4.
- **Memory.** Training peaks at about 9.2 GB with the defaults (batch 2 × grad-accum 8, 1,536 tokens). Batch 4 runs out of memory: Qwen3's 152k-token vocabulary makes the logits about 3 GB. Lower `--max-seq-len` before touching `--batch`.
- **Speed.** 21 s per step with adapters on all 28 layers, 17 s with the top 7 only. Evaluation generates with batch 8.
- **Other GPUs.** L4, A100 and H100 depend on your Colab plan; we only tested the T4. On an A100/L4 you could use bfloat16 and a larger batch, but keep the T4 settings for runs we compare.
- **Free-tier quota.** Each of us uses our own Google account. If one account gets `No GPU available` or HTTP 503 for hours, another teammate runs the step: everything is on Hugging Face, so nothing has to be copied over.
- **Smoke test** before a long run: `--smoke 600 --max-steps 20` trains on 600 raw CC-News articles in about 8 minutes.
- **Laptop evaluation without a GPU:** `scripts/local_eval.sh c1-all28` (6 prompts, short generations). Set `DEVICE=cpu` to force the CPU on a Mac.

## 10. Known issues

| Problem | Fix |
|---|---|
| `STOP: HF_TOKEN ...` / `STOP: HF_OWNER ...` | Fix `.env` (section 6): Write token, `HF_OWNER=advai-news-team`, org invite accepted. |
| `missing data/processed/train.jsonl` | Download the data (section 4). |
| `No GPU available`, HTTP 503 or quota message | Free GPUs depend on demand. Wait 30–60 min and rerun, or hand the step to a teammate. |
| `drivemount` fails with HTTP 400 | Approve the Drive consent with the same Google account as `colab usage`. |
| `exec` fails after 30 seconds with no output | Add `--timeout 0`. |
| `RuntimeError: Kernel restarting before the code finished` | Out of RAM (about 13 GB). On the full corpus use `df['text'].str.count(r'\S+')` instead of `str.split().str.len()`, set `SAMPLE`, or use `--high-mem` (Pro). |
| `CUDA out of memory` | Shouldn't happen with the defaults. Check nothing else runs on the session (`!nvidia-smi`); don't raise `--batch`. |
| Session unreachable during training | `colab_train.sh` retries for 20 min, then stops. Rerun the same command: it resumes from Hugging Face. |
| `colab ssh` says `Permission denied (publickey)` | You don't need ssh: `echo 'import os; print(os.listdir("/content"))' \| colab exec -s NAME`. |
| Demo: `STOP: no tunnel URL` | Rerun `scripts/colab_serve.sh`; the Cloudflare quick tunnel sometimes fails to start. Restart the app server after a new URL. |

## 11. Quick reference

| Task | Command |
|---|---|
| Start a CPU / GPU runtime | `colab new -s NAME` / `colab new -s NAME --gpu T4` |
| Run a notebook | `colab exec -s NAME -f NB.ipynb --timeout 0` |
| Run code | `echo '!nvidia-smi' \| colab exec -s NAME` |
| Install packages | `colab install -s NAME pkg1 pkg2` or `-r requirements.txt` |
| Copy files | `colab upload -s NAME LOCAL REMOTE` / `colab download -s NAME REMOTE LOCAL` |
| Mount Google Drive | `colab drivemount -s NAME` |
| See active runtimes | `colab sessions` |
| Check balance | `colab usage` |
| Stop a runtime | `colab stop -s NAME` (or `colab stop --all`) |
| Full CLI help | `colab help`, `colab readme` |
