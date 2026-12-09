# Setup: running notebooks on Google Colab from the terminal

Our laptops handle the EDA, cleaning and evaluation locally (see the conda setup in the [README](README.md#setup)). Anything that needs more memory or a GPU (the full-corpus EDA, LoRA training, GPU inference) runs on Google Colab through the [Colab CLI](https://github.com/googlecolab/google-colab-cli). The CLI sends a local notebook or script to a Colab runtime and saves the executed notebook back next to the original. You don't have to open the Colab web UI.

Last checked on 2026-12-09 with `google-colab-cli` 0.8.1 on macOS.

## 1. Requirements

- **macOS or Linux.** The CLI does not support Windows. Windows users can use the Colab web UI instead (open the notebook from GitHub), or ask a teammate to run it.
- **A Google account.** Colab's free tier is enough. A free account with 0 compute units got a CPU runtime (about 13 GB RAM) and a Tesla T4 GPU (15 GB) in our tests. GPU time on the free tier isn't guaranteed and sessions end after a few hours.
- **[uv](https://docs.astral.sh/uv/)**, which installs the CLI and the Python version it needs (3.12 or newer). On macOS: `brew install uv`, or `curl -LsSf https://astral.sh/uv/install.sh | sh`.

## 2. Install

```bash
uv tool install google-colab-cli
```

```bash
colab version
```

If your shell can't find `colab`, use `~/.local/bin/colab`, or run `uv tool update-shell` once and open a new terminal. To upgrade later, run `colab update --install`.

## 3. Sign in (once per machine)

```bash
colab usage
```

The first time, this prints a Google sign-in URL.

1. Open the URL, sign in with the Google account you want to use, and approve the access.
2. Google shows an authorization code. Copy it.
3. Paste the code back at the `Enter the authorization code:` prompt in the terminal.

After that, `colab usage` prints your compute-unit balance. A balance of `0.00` is fine on the free tier. The token is stored in your OS keychain, so you only have to do this once. `colab logout` signs you out.

Never paste the authorization code into a chat, an issue or a notebook. It grants access to your Google account.

## 4. Run a notebook

Always run these from the `notebooks/` folder. The CLI writes `<name>_output.ipynb` next to the notebook you run.

```bash
cd notebooks
```

```bash
colab new -s eda
```

```bash
colab install -s eda langdetect
```

```bash
colab exec -s eda -f 01_eda_cc_news.ipynb --timeout 0
```

```bash
colab stop -s eda
```

- `colab new -s <name>` starts a CPU runtime. Add `--gpu T4` for a GPU. Other GPUs (L4, A100, H100) depend on your Colab plan; with 0 compute units we have only tested the T4.
- `colab install` adds packages the runtime doesn't have. Colab already has `torch`, `transformers`, `peft`, `datasets`, `pandas`, `matplotlib` and `seaborn`. Install `langdetect`, `datasketch`, and anything else from `environment.yml` that a notebook imports.
- **Always pass `--timeout 0`** to `exec`. By default the CLI gives up after 30 seconds with no output, and a dataset download is usually silent for longer than that.
- Execution stops at the first failing cell. The `_output.ipynb` file is still written so you can see the error.
- **Always run `colab stop`** when you're done. A runtime left running uses up your free-tier quota.

To run a plain script on a fresh GPU and release it afterwards in one step:

```bash
colab run --gpu T4 --timeout 0 train.py
```

## 5. Getting files in and out

The runtime's working folder is `/content`, so the notebooks' relative paths `../data/...` and `../reports/...` resolve to `/data/...` and `/reports/...` on the runtime.

- **Download outputs.** Files the notebook writes stay on the runtime. Copy them back before you stop the session:
  ```bash
  colab download -s eda /reports/figures/articles_per_month.png ../reports/figures/articles_per_month.png
  ```
- **Upload inputs**, such as the cleaned data a training notebook reads:
  ```bash
  colab upload -s train ../data/processed/train.jsonl /data/processed/train.jsonl
  ```
- **List remote files:**
  ```bash
  colab ls -s eda /data/interim
  ```
- **Large files (adapters, checkpoints):** `colab drivemount -s <name>` mounts your Google Drive at `/content/drive`. It asks for one more browser consent; approve it with the same Google account you signed in with, or it fails with HTTP 400.

## 6. Secrets (Hugging Face, API keys)

Notebooks run through the CLI can't read the Colab "Secrets" vault (you'll see a warning about `HF_TOKEN`). Pass secrets as environment variables when you run the notebook instead:

```bash
colab exec -s train -f 03_training.ipynb --timeout 0 --env HF_TOKEN="$HF_TOKEN"
```

Keep keys in your own shell environment or a git-ignored `.env` file, never in a notebook. Remember that `_output.ipynb` files save every printed value.

## 7. QLoRA training (`scripts/train_qlora.py`)

The script loads the base model in 4-bit (QLoRA), trains LoRA adapters on `data/processed/train.jsonl`, and saves a checkpoint every `--save-steps` steps. Running the **same command again resumes** from the last checkpoint. Point `--out` at Google Drive so checkpoints survive the end of a session.

```bash
colab new -s train --gpu T4
colab install -s train bitsandbytes
colab drivemount -s train          # once per session; checkpoints go to Drive
colab upload -s train ../scripts/train_qlora.py /content/train_qlora.py
colab upload -s train ../data/processed/train.jsonl /content/data/train.jsonl   # and valid.jsonl
echo '!cd /content && python train_qlora.py --data /content/data --out /content/drive/MyDrive/advai/adapters --run all-layers > log.txt 2>&1' | colab exec -s train --timeout 0
colab stop -s train
```

- `--top-layers N` puts adapters only on the top N of the model's layers and freezes the rest (0 = all layers). `--targets attn` adapts attention only; the default `all` also adapts the MLP.
- `--smoke 600 --max-steps 20` trains on 600 raw CC-News articles instead of `--data`, to test the setup in about 8 minutes.
- Measured on a free T4 with `Qwen/Qwen3-1.7B-Base`, 2 × 8 = 16 articles per step, about 700 tokens per article: **21 s per step with adapters on all 28 layers, 17 s with the top 7 only**, with 9.2 GB peak GPU memory. A batch of 4 runs out of memory: the 152k-token vocabulary makes the logits about 3 GB.
- Each run writes `summary.json` (seconds per step, train and eval loss, peak memory) next to its checkpoints.

## 8. Known issues

| Problem | Fix |
|---|---|
| `RuntimeError: Kernel restarting before the code finished` | The runtime ran out of memory. The free CPU runtime has about 13 GB. On the full corpus, `df['text'].str.split().str.len()` builds a list of every word and crashes; `df['text'].str.count(r'\S+')` gives the same counts. Otherwise set `SAMPLE` in the notebook, or use a GPU runtime with `--high-mem` (Pro). |
| `exec` fails after 30 seconds with no output | Add `--timeout 0`. |
| `colab ssh` says `Permission denied (publickey)` | `ssh` needs a local key at `~/.ssh/id_ed25519`. You don't need ssh: use `colab exec` with Python code, for example `echo 'import os; print(os.listdir("/data"))' \| colab exec -s eda`. |
| A GPU isn't available | Free GPUs depend on demand. Try again later, or run on CPU with a smaller `SAMPLE`. |
| `drivemount` fails with HTTP 400 | Approve the consent with the same Google account you signed in with. |

## 9. Quick reference

| Task | Command |
|---|---|
| Start a CPU / GPU runtime | `colab new -s NAME` / `colab new -s NAME --gpu T4` |
| Run a notebook | `colab exec -s NAME -f NB.ipynb --timeout 0` |
| Install packages | `colab install -s NAME pkg1 pkg2` or `-r requirements.txt` |
| Copy files | `colab upload -s NAME LOCAL REMOTE` / `colab download -s NAME REMOTE LOCAL` |
| See active runtimes | `colab sessions` |
| Check balance | `colab usage` |
| Stop a runtime | `colab stop -s NAME` (or `colab stop --all`) |
| Full CLI help | `colab help`, `colab readme` |
