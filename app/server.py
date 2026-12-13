"""Local web server for the news style demo.

    conda activate advai-news
    uvicorn app.server:app --port 8000        # then open http://localhost:8000

Reads .env (MODEL_URL, MODEL_KEY, GEMINI_API_KEY or ANTHROPIC_API_KEY). Keys never reach the browser.
Every finished story is saved in app/history/ (this machine only, git-ignored).
"""
import datetime
import json
import os
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app import bias
from app.core import OUTLET_NAMES, OUTLETS, TOPICS, build_prompt, locate_quotes

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / 'history'


def _load_env(path: Path = ROOT.parent / '.env') -> None:
    """Minimal .env reader (KEY=VALUE lines); real environment variables win."""
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, val = line.partition('=')
            if sep and not key.strip().startswith('#'):
                os.environ.setdefault(key.strip(), val.strip().strip('"\''))


_load_env()
app = FastAPI(title='News style demo')

Topic = Literal['politics', 'business', 'science_tech', 'entertainment', 'sport', 'other']
assert list(Topic.__args__) == TOPICS


class GenerateIn(BaseModel):
    headline: str = Field(min_length=3, max_length=200)
    topic: Topic
    outlets: list[str] = Field(min_length=1, max_length=3)
    base: bool = False

    @field_validator('outlets')
    @classmethod
    def known_outlets(cls, v):
        bad = [o for o in v if o not in OUTLETS]
        if bad:
            raise ValueError(f'unknown outlets: {bad}')
        return list(dict.fromkeys(v))


class AnalyzeIn(BaseModel):
    article: str = Field(min_length=1, max_length=20000)
    outlet: str
    topic: str


class StoryIn(BaseModel):
    headline: str = Field(min_length=1, max_length=200)
    topic: Topic
    adapter: str | None = None
    base: bool = False
    articles: list[dict] = Field(min_length=1, max_length=6)


def _model():
    url = os.environ.get('MODEL_URL', '').rstrip('/')
    if not url:
        raise HTTPException(503, 'MODEL_URL is not set: start the model server (docs/app.md)')
    return url, {'X-Model-Key': os.environ.get('MODEL_KEY', '')}


@app.get('/api/status')
async def status():
    try:
        url, headers = _model()
        async with httpx.AsyncClient(timeout=5) as c:
            r = await c.get(f'{url}/health', headers=headers)
            r.raise_for_status()
            return {'model': 'online', **r.json(), 'outlets': OUTLET_NAMES, 'topics': TOPICS}
    except (HTTPException, httpx.HTTPError):
        return {'model': 'offline', 'outlets': OUTLET_NAMES, 'topics': TOPICS}


@app.post('/api/generate')
async def generate(body: GenerateIn):
    url, headers = _model()
    prompts = [build_prompt(o, body.topic, body.headline.strip()) for o in body.outlets]
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=5)) as c:
            r = await c.post(f'{url}/generate', headers=headers,
                             json={'prompts': prompts, 'base': body.base, 'max_new_tokens': 600})
            r.raise_for_status()
            data = r.json()
    except httpx.HTTPError as e:
        raise HTTPException(503, f'model server unreachable ({type(e).__name__}): showcase mode') from e
    if 'error' in data:
        raise HTTPException(503, f'model server error: {data["error"]}')
    return {'adapter': 'base model' if body.base else data.get('adapter'),
            'articles': [{'outlet': o, 'name': OUTLET_NAMES[o], 'text': t}
                         for o, t in zip(body.outlets, data['texts'])]}


@app.post('/api/analyze')
async def analyze(body: AnalyzeIn):
    try:
        res = await bias.analyze(body.article, body.outlet, body.topic)
    except bias.Unavailable as e:
        raise HTTPException(503, f'bias analysis unavailable: {e}') from e
    clamp = lambda x: max(-10.0, min(10.0, float(x)))  # noqa: E731
    return {**res, 'economic': clamp(res['economic']), 'social': clamp(res['social']),
            'biases': locate_quotes(body.article, res['biases'])}


@app.get('/api/showcase')
async def showcase():
    return [json.loads(p.read_text()) for p in sorted((ROOT / 'showcase').glob('*.json'))]


@app.post('/api/history')
async def save_history(story: StoryIn):
    HISTORY.mkdir(exist_ok=True)
    now = datetime.datetime.now()
    path = HISTORY / f'{now:%Y%m%d-%H%M%S-%f}.json'
    path.write_text(json.dumps({**story.model_dump(), 'saved': now.isoformat(timespec='seconds')}, ensure_ascii=False))
    return {'saved': path.name}


@app.get('/api/history')
async def history():
    files = sorted(HISTORY.glob('*.json'), reverse=True)[:200] if HISTORY.exists() else []
    return [json.loads(p.read_text()) for p in files]


app.mount('/', StaticFiles(directory=ROOT / 'static', html=True), name='static')
