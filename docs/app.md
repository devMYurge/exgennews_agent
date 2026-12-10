# News Style Lab: the demo app

Type a headline, pick up to 3 outlets, and our fine-tuned model writes the story in each outlet's style. Claude places each article on a political compass and lists its biases, quoting the exact words (click a bullet to find it in the article). Design: `docs/superpowers/specs/2026-12-10-news-style-demo-design.md`.

```
browser ─▶ app/server.py (your laptop) ─▶ app/model_server.py (Colab T4, via a Cloudflare tunnel)
                                     └──▶ Claude API (bias analysis)
```

## 1. Setup (once)

1. The Colab CLI and the Hugging Face token in `.env`, as for training (`docs/training_plan.md` on branch `qlora-training`, section 1).
2. Shared environment and the app's packages:
   ```bash
   conda activate advai-news
   pip install -r app/requirements.txt
   ```
3. Claude for the bias analysis: run `ant auth login` once (browser sign-in to a Claude Console account; no key to handle), or create an API key at platform.claude.com and add a line `ANTHROPIC_API_KEY=...` to `.env` yourself (`open -e .env`). Never paste a key in chat or commit it. Without either, the app still generates articles, just without the compass and bullets.

## 2. Run it

Terminal 1, the model (needs a free Colab GPU; ~3 min to load):
```bash
scripts/colab_serve.sh            # the full-run adapter (advai-full)
scripts/colab_serve.sh c1-all28   # until the full run is finished
```
It prints `Model online at https://….trycloudflare.com` and saves that URL (and a `MODEL_KEY`) to `.env`. Keep it open; Ctrl-C stops the GPU.

Terminal 2, the app:
```bash
conda activate advai-news
uvicorn app.server:app --port 8000
```
Open http://localhost:8000. Restart this server after `colab_serve.sh` prints a new URL.

No GPU? Start only terminal 2: the app says "Model offline · showcase mode" and offers the pre-generated stories.

## 3. Showcase stories (do once, while the model is online)

```bash
python -m app.make_showcase
git add app/showcase/*.json && git commit -m "Showcase stories" && git push
```
4 stories × 6 outlets with their analyses. These are the backup for the presentation.

## 4. Demo-day checklist

- [ ] The day before: showcase stories committed (section 3), so the demo works with no GPU at all.
- [ ] 1 h before: whoever has a free GPU runs `scripts/colab_serve.sh` on a plugged-in laptop with sleep off. Generate one story to warm up.
- [ ] Claude credentials on the presenting laptop (`ant auth status`, or `ANTHROPIC_API_KEY` in `.env`).
- [ ] Browser zoom so the compass and two articles fit the projector.
- [ ] If generation hangs (>2 min) or the pill turns red: switch to the showcase stories and carry on.
- [ ] Afterwards: Ctrl-C in terminal 1 to stop the GPU.

## Tests

```bash
pytest app/test_app.py
```
