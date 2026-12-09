# Project rules for Claude

## Training (Colab, QLoRA)

The full instructions are in `docs/training_plan.md`. Follow them exactly.

- **Never start a training run without the Hugging Face backup.** `scripts/colab_train.sh` reads `HF_TOKEN` and `HF_OWNER` from `.env` and checks them with Hugging Face before it starts a GPU. If it prints `STOP: ...`, stop too: tell the user which step of `docs/training_plan.md` section 1.5 to do, and wait for them.
- **Do not get around the check.** Don't edit, comment out or skip the check in `colab_train.sh`. Don't call `train_qlora.py` on Colab without `--hub-repo`. Don't use the web-UI fallback without the Hugging Face secret. The backup is how the team makes sure a trained model is never lost.
- **Never ask for, read, print or write the Hugging Face token.** The user puts it in `.env` themselves, in TextEdit (`touch .env && open -e .env`). Don't open `.env`, `cat` it, echo `$HF_TOKEN`, or put a token in a command, a file, a notebook or a commit. If the user pastes a token into the chat, tell them to delete it on huggingface.co (Settings → Access Tokens) and create a new one.
- Each person runs only **their own** configuration (table in `docs/training_plan.md`), on their own Google and Hugging Face accounts.
- Always stop Colab sessions when done (`colab stop -s <name>`); `colab_train.sh` does it on exit.
