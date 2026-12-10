# Training plan: QLoRA layer-freezing comparison, then the final run

**Deadline: trained model before Saturday 12 Dec.** We train on free Colab T4 GPUs from our own laptops with the Colab CLI. Each of us uses our **own** Google account, so the runs go in parallel and no one runs out of free GPU time.

## What we are training

- **Base model:** `Qwen/Qwen3-1.7B-Base` (1.7B parameters, Apache 2.0, no access form). We load it in 4-bit and train small LoRA adapters on top: that is **QLoRA**. The base model never changes; only the adapters (about 1% of the parameters) are trained.
- **Task:** given `Outlet | Topic | Date | Headline`, write the article in that outlet's style. The loss is computed on the article only.
- **The question:** how many layers need adapters? Adapting fewer layers (the bottom ones stay frozen, exactly as pre-trained) is faster and changes the model less. Adapting more layers can learn more style. We test four setups on the **same 2,000-article sample**, pick the best, and train only that one on the full data.

| Config | Adapters on | Freezes | Who | When |
|---|---|---|---|---|
| **c1** | all 28 layers, attention + MLP | nothing | **Gonzalo** | as soon as the data is ready |
| **c2** | top 14 layers, attention + MLP | bottom 14 layers | **Lucas** | same time as c1 |
| **c3** | top 7 layers, attention + MLP | bottom 21 layers | **Miguel** | same time as c1 |
| **c4** | all 28 layers, attention only | the MLP blocks | **Lucas** | after c2 finishes |
| **full** | the winner's setting, all data | | whoever has GPU time left | Friday morning |

Everything else is the same in all four runs: 2,000 training articles (the same ones, fixed seed), 200 validation articles, rank 16, learning rate 2e-4, 16 articles per step, sequences up to 1,536 tokens. A run is about 125 steps, **about 40 minutes** on a T4 (measured: 21 s per step for c1, 17 s for c3).

## 1. One-time setup (each of us, about 10 minutes)

You need macOS or Linux, `git`, and a Google account. **You do not need the conda environment for training**: everything runs on Colab. (Windows: see section 6.)

1. **Get the branch:**
   ```bash
   git fetch devmyurge
   git switch qlora-training
   ```
   (`devmyurge` is the shared remote `github.com/devMYurge/exgennews_agent`. If yours is called `origin`, use that.)
2. **Install uv and the Colab CLI:**
   ```bash
   brew install uv                  # or: curl -LsSf https://astral.sh/uv/install.sh | sh
   uv tool install google-colab-cli
   ~/.local/bin/colab version       # should print 0.8.1 or newer
   ```
3. **Sign in, in a normal Terminal window** (not inside an editor or a chat, because it asks you to paste a code):
   ```bash
   ~/.local/bin/colab usage
   ```
   Open the link, approve **everything** (including Google Drive, which holds the checkpoints), copy the code Google shows and paste it at the `Enter the authorization code:` prompt. It is done when it prints `Current balance: 0.00 compute units`. Never paste that code anywhere else.
4. **Get the data** (after step 5, because it needs your token). The training files are in the team's private Hugging Face dataset `advai-news-team/advai-news-data`, built by `scripts/build_training_set.py` (branch `training-data`) from the cleaning pipeline's output. They are git-ignored, so they don't come with the branch. From the project root:
   ```bash
   set -a; . ./.env; set +a
   uvx --from huggingface_hub hf download advai-news-team/advai-news-data --repo-type dataset --include "processed/*" --local-dir data
   ls data/processed      # build_info.json  test.jsonl  train.jsonl  valid.jsonl
   ```
   The dataset also has the full cleaned corpus (`interim/clean_articles.parquet`, 668 MB) if you need it for the EDA or the evaluation: change `--include` to `"interim/*"`.

   What is in it: 6 outlets spanning left to right (dailymail.co.uk, express.co.uk, nypost.com, mirror.co.uk, theguardian.com, usatoday.com). 8,776 training, 600 validation and 900 test articles. The test set is the two latest crawl snapshots (2018-05 and 2018-07), so the model never sees those months in training. Articles are cut at a paragraph boundary at 1,100 words.
5. **Hugging Face backup (required).** `colab_train.sh` refuses to start without it: every checkpoint and the final adapter are also saved to a private Hugging Face repo, so the model survives even if Drive or Colab fails.
   1. **Lucas** creates the free organization `advai-news-team` on huggingface.co (avatar → New → Organization) and invites Gonzalo and Miguel by their Hugging Face username (org page → Settings → Members). Send him your username, nothing else.
   2. **Everyone:** make a free account at huggingface.co, and accept the invite (it arrives by email and in your Hugging Face notifications).
   3. **Everyone makes their own token:** huggingface.co → avatar → Settings → Access Tokens → **Create new token** → type **Write** → Create. Copy it (it starts with `hf_`).
   4. **Put it in `.env`**, in the project root. The file is git-ignored, so it never gets committed. Open it in TextEdit:
      ```bash
      touch .env && open -e .env
      ```
      Paste these two lines with your own token, save, and close:
      ```
      HF_TOKEN=hf_your_token_here
      HF_OWNER=advai-news-team
      ```
   5. Check it: `git check-ignore .env` must print `.env` (if it prints nothing, stop and tell the group).

   **Tokens are personal.** Never send a token to anyone (not in the group chat, not by e-mail, not to Claude or any other chatbot), never paste it in a notebook, a commit or a terminal command. If a token leaks, delete it on the Access Tokens page and create a new one. The organization is what we share, not the tokens.

   If you use Claude Code to run the training: it must not run `colab_train.sh` until your `.env` is set up, and it must not remove or get around the Hugging Face check (see `CLAUDE.md`). Fill `.env` yourself in TextEdit; don't give the token to Claude.

## 2. Run your configuration

From the project root:

```bash
scripts/colab_train.sh c1      # Gonzalo
scripts/colab_train.sh c2      # Lucas, then c4 when it finishes
scripts/colab_train.sh c3      # Miguel
```

What the script does: starts a T4, installs `bitsandbytes`, mounts your Google Drive, uploads the script and the data, trains, downloads the result to `reports/training_runs/<run>.json`, and **stops the GPU** at the end (also if something fails).

- **The first time, `drivemount` prints a link.** Open it and approve with the **same Google account** you signed in with, or it fails with HTTP 400.
- **Leave the terminal open** until it prints `Done.` About 40 minutes. Keep the laptop awake (macOS: `caffeinate -i scripts/colab_train.sh c1`).
- Checkpoints go to your Drive: `MyDrive/advai/adapters/<run>/checkpoint-*`, every 25 steps (about 9 minutes).

### Where the model is saved (so we never lose it)

We don't save the whole model: the base model (`Qwen/Qwen3-1.7B-Base`) is always on Hugging Face. What we train is the **adapter**, about 70 MB. To use the trained model you need the base model plus the adapter.

| Copy | Where | What | When |
|---|---|---|---|
| 1. Google Drive | `MyDrive/advai/adapters/<run>/` of the person who trained | last 2 checkpoints (with optimizer state, so training can resume) + `final/` adapter + `summary.json` + log | every 25 steps |
| 2. Hugging Face (private) | `huggingface.co/advai-news-team/advai-<run>` | `last-checkpoint/` (resumable) + the final adapter at the root | every 25 steps |
| 3. Laptop | `reports/training_runs/<run>.json` in git | the numbers only, not the weights | end of run |

If Drive is not mounted or a checkpoint is lost, the same command resumes from the Hugging Face copy. Before it starts a GPU, `colab_train.sh` reads `.env` and checks with Hugging Face that the token is valid, has write access, and belongs to a member of `HF_OWNER`. If anything is missing it prints `STOP: ...` and exits. When it is fine it prints `Hugging Face OK: signed in as <you>`.

To load the final model anywhere (Colab, a laptop, the platform):
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-1.7B-Base')
model = PeftModel.from_pretrained(base, 'advai-news-team/advai-full')   # needs HF_TOKEN, the repo is private
tok = AutoTokenizer.from_pretrained('advai-news-team/advai-full')
```

## 3. If something goes wrong

| What happened | What to do |
|---|---|
| The session died, the laptop slept, or Wi-Fi dropped | Run **the same command again**. It resumes from the last checkpoint on your Drive; at most 25 steps are lost. |
| `No GPU available` / quota message | Free GPUs depend on demand. Wait 30–60 minutes and run the same command again, or tell the group so someone else takes your config. |
| `missing data/processed/train.jsonl` | Step 1.4: download the data from Hugging Face. |
| `STOP: HF_TOKEN ...` / `STOP: HF_OWNER ...` | Step 1.5: fix `.env` (write token, org name, invite accepted). Never skip the check. |
| `drivemount` fails with HTTP 400 | Approve the Drive consent with the same Google account as `colab usage`. |
| `CUDA out of memory` | Should not happen with the defaults (9.2 GB of 15 GB). Tell Lucas, and do not change `--batch`. |
| Any other error | The last lines of the error are printed, and the full log is on your Drive at `MyDrive/advai/adapters/<run>.log`. Send it to the group. |
| You want to check nothing is left running | `~/.local/bin/colab sessions`, and `~/.local/bin/colab stop --all` to stop everything. |

## 4. Report your result

```bash
git add reports/training_runs/<run>.json
git commit -m "Add training result for <run>"
git pull --rebase devmyurge qlora-training
git push devmyurge qlora-training
```

The file has `eval_loss` (lower is better: how well the model predicts unseen articles), `train_loss`, `sec_per_step` and `peak_gpu_gb`. Post your `eval_loss` in the group chat too.

## 5. Pick the winner and run the full training

When all four JSON files are in `reports/training_runs/`:

1. **Lowest `eval_loss` wins.** If two configs are within **0.02** of each other, choose the one with fewer adapted layers: it is faster and changes the base model less.
2. Run the winner on all the data (about 3 hours), with its settings. For example, if c3 wins:
   ```bash
   scripts/colab_train.sh full --top-layers 7 --targets all
   ```
   (c1: `--top-layers 0 --targets all`; c2: `--top-layers 14 --targets all`; c4: `--top-layers 0 --targets attn`.)
3. The final adapter is on that person's Drive at `MyDrive/advai/adapters/full/final/`. Share that folder with the group: the evaluation (branch `evaluation`) loads it from there.

If a free session ends during the full run, run the same command again: it resumes. Budget at least two sessions for it.

## 6. Without the CLI (Windows, or if the CLI fails)

Use the Colab web UI with the same script:

1. colab.research.google.com → New notebook → Runtime → Change runtime type → **T4 GPU**.
2. Upload `scripts/train_qlora.py`, `train.jsonl` and `valid.jsonl` with the Files panel on the left (the folder icon).
   Add your Hugging Face token in the **Secrets** panel (the key icon): name `HF_TOKEN`, value your write token, and turn on notebook access. The Hugging Face backup is required here too.
3. Run these cells (c3 shown; use the flags of your config from the table in `scripts/colab_train.sh`):
   ```python
   import os
   from google.colab import drive, userdata
   drive.mount('/content/drive')
   os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
   !pip install -q bitsandbytes
   !mkdir -p /content/data && mv /content/train.jsonl /content/valid.jsonl /content/data/
   !python /content/train_qlora.py --data /content/data --out /content/drive/MyDrive/advai/adapters --run c3-top7 --top-layers 7 --targets all --n-train 2000 --save-steps 25 --eval-steps 50 --eval-n 200 --hub-repo advai-news-team/advai-c3-top7
   ```
4. Download `MyDrive/advai/adapters/c3-top7/summary.json`, save it as `reports/training_runs/c3-top7.json`, and push it (section 4).

## Schedule

| When | What |
|---|---|
| Thu 10 Dec | Data is ready on Hugging Face (step 1.4). Lucas started c2, then c4, on his account. Gonzalo (c1) and Miguel (c3): do section 1 and run your config as soon as you can. |
| Fri 11 Dec, morning | Pick the winner (section 5). Start the full run on the fixed data. |
| Fri 11 Dec, evening | Full run finished. Evaluation runs on it (branch `evaluation`). |
| Sat 12 Dec | Buffer. |
