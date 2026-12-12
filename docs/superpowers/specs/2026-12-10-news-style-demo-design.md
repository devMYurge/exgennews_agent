# News style demo: design

Date: 2026-12-10 · Branch: `ui` · Status: draft, waiting for Lucas's approval

## Why

A web app for the **live demo in the final presentation** and for the team to **test the fine-tuned model**. You give a story and pick outlets. Our QLoRA model (Qwen3-1.7B-Base + adapter) writes the article in each outlet's style, so the class can see how the Daily Mail, Guardian, NY Post and the others slant the same story. On the right, a political compass places each article, and bullet points name the bias, quoting the exact sentence and saying why.

## Goals

- Type a story (headline), pick a topic category and 1–3 outlets, get one generated article per outlet, side by side.
- For each article: a compass position (economic left–right × authoritarian–libertarian) and 3–6 bias bullets, each with the **exact quote** from the article and a one-line reason. Clicking a bullet highlights the quote in the article.
- Non-political stories (sport, entertainment…): the compass is greyed out with "not a political story"; bullets still show style/framing bias (sensationalism, loaded words).
- Never fails on stage: if the model server is down, the app says so and offers pre-generated showcase articles.
- A "base model" toggle to compare against the model without fine-tuning (useful for testing and for the presentation).

## Non-goals

- Public hosting, accounts, logins. It runs on a team laptop.
- Training or evaluation from the UI.
- Polished mobile layout (it must not break on a narrow screen, but the target is a projector and a laptop).

## Anti-goals (a failure even if it works)

- A bias bullet whose "quote" is not actually in the article. Quotes are checked against the text; any that don't match are dropped.
- Generated articles that could pass as real news outside the app: every article is labelled "AI-generated in the style of <outlet>, not a real article".
- Secrets in the repo or the browser: the Anthropic key and the HF token stay in `.env` on the laptop and are only used by the local server.

## Constraints

- **No GPU on the laptops**: Lucas's Mac (8 GB) can't hold the model; it runs on a Colab T4 (free tier, one GPU per account, sometimes refused).
- **Prompt format is fixed by training**: `Outlet: <domain> | Topic: <category> | Date: YYYY-MM-DD | Headline: <text>`, followed by a blank line. Outlets: `dailymail.co.uk`, `mirror.co.uk`, `express.co.uk`, `nypost.com`, `theguardian.com`, `usatoday.com`. Topics: `politics`, `business`, `science_tech`, `entertainment`, `sport`, `other`. Training data is 2016–2018, so the date defaults to 2018-06-01.
- Generation speed on a T4 in 4-bit: roughly 30–90 s for 3 articles of up to 700 tokens (to be measured). The UI must show progress, not freeze.
- Bias analysis uses the Claude API (decided by Lucas). Key in `.env` as `ANTHROPIC_API_KEY`, added by the user themselves, same rules as `HF_TOKEN` (CLAUDE.md).

## Approaches considered

1. **Own web app; model on a Colab GPU through a tunnel** (chosen). Static frontend + small Python server on the laptop; a model server on Colab reached through a free Cloudflare quick tunnel; pre-generated fallback. Free, full control of the compass and highlights. Needs someone with a Colab GPU when used.
2. Same app; model on a paid Hugging Face Inference Endpoint. Most reliable for the demo, about $0.60–1/hour, needs a card. Kept as a later switch: the app only needs a different `MODEL_URL`.
3. Gradio on Colab / HF Spaces. Fastest to build, but stock components make the compass and quote highlighting awkward and don't fit the design goals.

Lucas picked **1**, built so it can move to **2** by changing one setting.

## The design

```
Browser (app/static: HTML + CSS + a little JS)
   │  fetch /api/generate, /api/analyze
   ▼
Local server (app/server.py, FastAPI, on the laptop)  ── reads .env: MODEL_URL, ANTHROPIC_API_KEY
   │ POST {MODEL_URL}/generate                 │ Claude API (bias analysis)
   ▼                                            ▼
Model server (app/model_server.py on Colab T4, via cloudflared tunnel)
   Qwen3-1.7B-Base 4-bit + adapter from huggingface.co/advai-news-team/advai-<run>
```

**Model server** (`app/model_server.py`, runs on Colab): loads the base model in 4-bit and the adapter from Hugging Face (`ADAPTER` env, default `advai-news-team/advai-full`, falling back to `advai-c1-all28` until the full run exists). One endpoint, `POST /generate` with `{prompts: [...], base: bool, max_new_tokens}`: batches the prompts and returns the texts; `base: true` disables the adapter. Sampling as in the evaluation (temperature 0.8, top_p 0.95). `GET /health` returns the adapter name. Started by `scripts/colab_serve.sh`, which opens a GPU session, installs packages, starts the server and a `cloudflared` quick tunnel, and prints the public URL to put in `.env` as `MODEL_URL`. It checks `HF_TOKEN`/`HF_OWNER` like the training script. A shared secret (`MODEL_KEY` in `.env`, sent as a header) stops strangers who find the tunnel URL from using the GPU.

**Local server** (`app/server.py`, FastAPI + uvicorn, in the shared conda env):
- `GET /` serves `app/static/`.
- `GET /api/status`: is the model server reachable, which adapter.
- `POST /api/generate` `{headline, topic, outlets[1..3], base}`: builds the training-format prompts, calls the model server, returns one article per outlet. If unreachable: HTTP 503 with a message; the UI then offers the showcase articles.
- `POST /api/analyze` `{article, outlet, topic}`: calls Claude with a structured-output (JSON schema) request: `{political: bool, economic: -10..10, social: -10..10, summary, biases: [{label, quote, why}]}`. The server keeps only biases whose `quote` occurs verbatim in the article (whitespace-normalised) and adds its character offsets for highlighting. Model: latest Claude Sonnet, configurable.
- Analyses are run per article in parallel, after generation, so articles appear first and the compass fills in.

**Showcase fallback** (`app/showcase/*.json`): 4 stories (2 political, 1 business, 1 sport) × 6 outlets, generated + analysed with the real pipeline by `python -m app.make_showcase` while a GPU is up, committed to the repo. The UI marks them "pre-generated on <date>".

**Frontend** (`app/static/`, no build step, following Modern Web Guidance and the UI UX Pro Max rules):
- Left: the form (headline, topic, outlet chips, base-model toggle, Generate), then the article cards side by side (outlet name, the AI-generated label, text with `<mark>` highlights).
- Right: the compass (SVG, one coloured dot per article, outlet colour shared with its card), the summary and the bias bullets per outlet; clicking a bullet scrolls to and flashes its highlight.
- Status pill in the header: model online / offline (showcase mode).

```
┌──────────────────────────────────────────────┬───────────────────────────┐
│ Headline [ Government raises fuel duty     ] │      authoritarian        │
│ Topic [politics▾]  Outlets (DM)(Guardian)(+) │   ┌──────────┬──────────┐ │
│ [ ] base model           [ Generate ]        │   │    ● DM  │          │ │
├──────────────────────┬───────────────────────┤ L ├──────────┼──────────┤ R│
│ Daily Mail (AI)      │ The Guardian (AI)     │   │       ● G│          │ │
│ Fury as ministers    │ Ministers have ...    │   └──────────┴──────────┘ │
│ ==hammer drivers==   │ ==the poorest==       │      libertarian          │
│ ...                  │ ...                   │ Daily Mail                │
│                      │                       │ • Loaded verb: "hammer"   │
│                      │                       │   frames tax as attack    │
└──────────────────────┴───────────────────────┴───────────────────────────┘
```

**Repo layout**: everything under `app/` plus `scripts/colab_serve.sh`; `fastapi`, `uvicorn`, `httpx`, `anthropic` added to `environment.yml`; `docs/app.md` with how to run it (start the Colab server, put the URL in `.env`, `uvicorn app.server:app`), and a demo-day checklist.

**Tests**: one `app/test_app.py`: prompt building matches the training format exactly; quote checking keeps exact and whitespace-variant quotes and drops invented ones; `/api/generate` returns 503 when the model server is down; `/api/analyze` with a fake Claude response.

## Left to the builder

Colours, type and spacing (from UI UX Pro Max); exact Claude prompt wording; loading animations; how many bullets fit before scrolling.
