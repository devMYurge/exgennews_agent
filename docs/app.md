# News Style Lab: the demo app

Type a headline, pick up to 3 outlets, and our fine-tuned model writes the story in each outlet's style. an LLM judge (Gemini, with Claude as fallback) places each article on a political compass and lists its biases, quoting the exact words (click a bullet to find it in the article). Design: `docs/superpowers/specs/2026-12-10-news-style-demo-design.md`.

```
browser ─▶ app/server.py (your laptop) ─▶ app/model_server.py (Colab T4, via a Cloudflare tunnel)
                                     └──▶ Gemini API, or Claude API as fallback (bias analysis)
```

## 1. Setup (once)

1. The app's packages, in a virtual environment in the project root:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r app/requirements.txt
   ```
   That is all showcase mode needs. For live generation you also need the Colab CLI and the Hugging Face token in `.env` ([SETUP.md](../SETUP.md), sections 2, 3 and 6).
3. A judge for the bias analysis: add a line `GEMINI_API_KEY=...` to `.env` yourself (`open -e .env`; key from aistudio.google.com). Without it the app falls back to Claude (`ant auth login` or `ANTHROPIC_API_KEY`). Never paste a key in chat or commit it. Without either, the app still generates articles, just without the compass and bullets.

## 2. Run it

Terminal 1, the model (needs a free Colab GPU; ~3 min to load):
```bash
scripts/colab_serve.sh            # the full-run adapter (advai-full)
scripts/colab_serve.sh c1-all28   # or a comparison run
```
It prints `Model online at https://….trycloudflare.com` and saves that URL (and a `MODEL_KEY`) to `.env`. Keep it open; Ctrl-C stops the GPU.

Terminal 2, the app:
```bash
.venv/bin/python -m uvicorn app.server:app --port 8000
```
Open http://localhost:8000. Restart this server after `colab_serve.sh` prints a new URL.

No GPU? Start only terminal 2: the app says "Model offline · showcase mode" and offers the pre-generated stories. No API key is needed for that.

## 3. Showcase stories (done 13 Dec 2026)

```bash
python -m app.make_showcase
git add app/showcase/*.json && git commit -m "Showcase stories" && git push
```
4 stories × 6 outlets with their analyses, in `app/showcase/`: fuel-duty rise, record migrant arrivals, energy bills up 10%, England out of the World Cup on penalties. These are the backup for the presentation. The script skips headlines that already have a file; delete a file to regenerate it.

## 4. Demo-day checklist

- [x] The day before: showcase stories committed (section 3), so the demo works with no GPU at all.
- [ ] 1 h before: whoever has a free GPU runs `scripts/colab_serve.sh` on a plugged-in laptop with sleep off. Generate one story to warm up.
- [ ] `GEMINI_API_KEY` in `.env` on the presenting laptop (or Claude credentials), for new stories.
- [ ] Browser zoom so the compass and two articles fit the projector.
- [ ] If generation hangs (>2 min) or the pill turns red: switch to the showcase stories and carry on.
- [ ] Afterwards: Ctrl-C in terminal 1 to stop the GPU.

## Tests

```bash
.venv/bin/python -m pytest app/test_app.py
```
