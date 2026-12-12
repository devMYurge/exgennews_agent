# News style demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local web app that generates articles in several outlets' styles with our QLoRA model and shows a political compass and quoted bias bullets per article.

**Architecture:** Static frontend (`app/static`) served by a FastAPI server on the laptop (`app/server.py`), which calls a model server on a Colab T4 (`app/model_server.py`, exposed by a cloudflared quick tunnel) and the Claude API for bias analysis. Pre-generated showcase JSON is the fallback.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, httpx, anthropic SDK, transformers/peft/bitsandbytes (Colab only), plain HTML/CSS/JS, pytest.

**Spec:** `docs/superpowers/specs/2026-12-10-news-style-demo-design.md`

## Global Constraints

- Prompt format, exactly: `Outlet: <domain> | Topic: <category> | Date: YYYY-MM-DD | Headline: <text>` + `\n\n`.
- OUTLETS = `dailymail.co.uk, mirror.co.uk, express.co.uk, nypost.com, theguardian.com, usatoday.com`; TOPICS = `politics, business, science_tech, entertainment, sport, other`; default date `2018-06-01`; 1–3 outlets per request.
- Secrets only in `.env` (`ANTHROPIC_API_KEY`, `HF_TOKEN`, `HF_OWNER`, `MODEL_URL`, `MODEL_KEY`); never sent to the browser, never read/printed by Claude.
- Every article shown with "AI-generated in the style of <outlet> — not a real article".
- Sampling: temperature 0.8, top_p 0.95, max_new_tokens 600 default.
- Compass axes: `economic` −10 (left) … 10 (right), `social` −10 (libertarian) … 10 (authoritarian).

## Review Focus

- Claude returns a quote with different whitespace/curly quotes than the article → still matched (normalise whitespace and quote characters).
- Claude returns an invented quote → dropped, not shown.
- Model server down or tunnel URL stale → `/api/generate` returns 503 quickly (timeout), UI offers showcase.
- Empty headline or >3 / 0 / unknown outlets → 422, not a crash.
- Missing `ANTHROPIC_API_KEY` → `/api/analyze` returns 503 with a clear message; articles still display.

---

### Task 1: Core helpers (prompt + quote location)

**Files:** Create `app/__init__.py`, `app/core.py`; Test `app/test_app.py`

**Produces:** `build_prompt(outlet: str, topic: str, headline: str, date: str = '2018-06-01') -> str`; `locate_quotes(article: str, biases: list[dict]) -> list[dict]` (keeps biases whose `quote` is found, adds `start`, `end` char offsets into `article`); constants `OUTLETS`, `TOPICS`, `OUTLET_NAMES`.

- [ ] Tests: `build_prompt('nypost.com','politics','X')` == `'Outlet: nypost.com | Topic: politics | Date: 2018-06-01 | Headline: X\n\n'`; `locate_quotes` keeps an exact quote with correct offsets, keeps a quote differing only by whitespace/curly quotes (offsets point into the original), drops an invented quote.
- [ ] Implement; `pytest app/test_app.py` passes. Commit.

### Task 2: Local server

**Files:** Create `app/server.py`, `app/claude_bias.py`; Test `app/test_app.py`

**Consumes:** Task 1. **Produces:** FastAPI `app` with `GET /api/status`, `POST /api/generate {headline, topic, outlets, base}` → `{articles:[{outlet, name, text}] , adapter}`, `POST /api/analyze {article, outlet, topic}` → `{political, economic, social, summary, biases:[{label, quote, why, start, end}]}`, `GET /api/showcase` → list from `app/showcase/*.json`; static files at `/`. `claude_bias.analyze(article, outlet, topic) -> dict` uses structured output (JSON schema), model from `CLAUDE_MODEL` env (default latest Sonnet).

- [ ] Tests (FastAPI TestClient, `MODEL_URL` pointing to a closed port; `claude_bias.analyze` monkeypatched): generate → 503; 4 outlets → 422; empty headline → 422; analyze returns only located quotes; analyze without key → 503.
- [ ] Implement; tests pass. Add `fastapi uvicorn httpx anthropic pytest` to `environment.yml`. Commit.

### Task 3: Model server on Colab

**Files:** Create `app/model_server.py`, `scripts/colab_serve.sh`

**Produces:** `POST /generate {prompts:[str], base:bool, max_new_tokens:int}` → `{texts:[str]}`, `GET /health` → `{adapter}`; header `X-Model-Key` must equal `MODEL_KEY`. Script: HF check (as `colab_train.sh`), T4 session, installs, uploads, starts uvicorn + `cloudflared tunnel --url`, prints the `trycloudflare.com` URL, keeps running until Ctrl-C, stops the session on exit.

- [ ] `python -m py_compile`, `bash -n`; manual run when a GPU is available (`curl $MODEL_URL/health`). Commit.

### Task 4: Frontend

**Files:** Create `app/static/index.html`, `app/static/style.css`, `app/static/app.js`

- [ ] Form, outlet chips (max 3), cards with `<mark>` highlights, SVG compass with outlet-coloured dots, bias bullets that scroll to and flash their mark, status pill, showcase mode when 503. Design system from UI UX Pro Max; modern CSS (grid, container queries, `:has`, `light-dark()`), no framework.
- [ ] Check in Chrome against the server with the showcase data and a fake model; no console errors. Commit.

### Task 5: Showcase + docs

**Files:** Create `app/make_showcase.py`, `app/showcase/*.json`, `docs/app.md`

- [ ] `python -m app.make_showcase` generates 4 stories × 6 outlets through the running servers and writes JSON (run when a GPU is up). `docs/app.md`: setup, run, demo-day checklist. Commit and push.
