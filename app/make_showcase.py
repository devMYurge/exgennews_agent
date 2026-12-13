"""Pre-generate the presentation set: every outlet for each story, with the bias analysis.

Needs the model server (scripts/colab_serve.sh) and the app server (uvicorn app.server:app) running:
    python -m app.make_showcase [--url http://localhost:8000]
Writes app/showcase/<nn>-<topic>.json and skips headlines that already have a file, so it can be re-run
after a failure. Delete a file to regenerate that story. Commit them: the app shows them even with no GPU.
"""
import argparse
import datetime
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from app.core import OUTLETS

STORIES = [
    ('politics', 'Government announces rise in fuel duty'),
    ('politics', 'Migrant boat arrivals reach record high'),
    ('politics', 'Prime Minister faces Tory rebellion over Brexit deal'),
    ('politics', 'Trump meets Kim Jong-un at Singapore summit'),
    ('politics', 'Labour pledges to nationalise the railways'),
    ('politics', 'Knife crime rises as police numbers fall'),
    ('politics', 'Theresa May unveils £20bn funding boost for the NHS'),
    ('politics', 'Senate vote on Obamacare repeal fails'),
    ('politics', 'Calls grow for a second Brexit referendum'),
    ('politics', 'Government to cut foreign aid budget'),
    ('business', 'Energy bills to rise by 10% this winter'),
    ('business', 'Bank of England raises interest rates for first time in a decade'),
    ('business', 'High street chain to close hundreds of stores'),
    ('science_tech', 'Facebook under fire over Cambridge Analytica data scandal'),
    ('science_tech', 'Scientists warn Arctic sea ice is melting faster than expected'),
    ('entertainment', 'Royal wedding watched by millions around the world'),
    ('entertainment', 'Reality TV star quits show after row with co-stars'),
    ('sport', 'England crash out of the World Cup on penalties'),
    ('sport', 'Manchester United sack manager after poor run'),
    ('other', 'Heatwave brings record temperatures across Britain'),
]
PER_REQUEST = 3  # the server's maximum; ~60 s per request


def post(c, path, body, tries=6):
    for n in range(tries):
        try:
            r = c.post(path, json=body)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as e:
            why = e.response.text[:200] if isinstance(e, httpx.HTTPStatusError) else repr(e)
            print(f'  {path} failed ({why}), {"retrying" if n < tries - 1 else "giving up"}', flush=True)
            time.sleep(20 * (n + 1))  # Gemini rate limits are per minute
    raise SystemExit(f'STOP: {path} keeps failing; re-run to continue where it stopped')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://localhost:8000')
    a = ap.parse_args()
    out = Path(__file__).parent / 'showcase'
    done = {json.loads(p.read_text())['headline'] for p in out.glob('*.json')}
    with httpx.Client(base_url=a.url, timeout=600) as c, ThreadPoolExecutor(3) as pool:
        for n, (topic, headline) in enumerate(STORIES, 1):
            path = out / f'{n:02d}-{topic}.json'
            if headline in done:
                continue
            t0 = time.time()
            articles, adapter = [], None
            for i in range(0, len(OUTLETS), PER_REQUEST):
                data = post(c, '/api/generate', {'headline': headline, 'topic': topic, 'outlets': OUTLETS[i:i + PER_REQUEST]})
                adapter = data['adapter']
                articles += data['articles']
            analyses = pool.map(lambda art: post(c, '/api/analyze', {'article': art['text'], 'outlet': art['outlet'], 'topic': topic}), articles)
            for art, analysis in zip(articles, analyses):
                art['analysis'] = analysis
            story = {'headline': headline, 'topic': topic, 'adapter': adapter,
                     'generated': datetime.date.today().isoformat(), 'articles': articles}
            path.write_text(json.dumps(story, indent=1, ensure_ascii=False))
            print(f'{n}/{len(STORIES)} wrote {path.name} in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
