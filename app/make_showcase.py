"""Pre-generate the showcase stories used when the model server is offline (e.g. on stage).

Needs the model server (scripts/colab_serve.sh) and the app server (uvicorn app.server:app) running:
    python -m app.make_showcase [--url http://localhost:8000]
Writes app/showcase/<n>-<topic>.json: every outlet, with Claude's analysis. Commit them.
"""
import argparse
import datetime
import json
from pathlib import Path

import httpx

from app.core import OUTLETS

STORIES = [
    ('politics', 'Government announces rise in fuel duty'),
    ('politics', 'Migrant boat arrivals reach record high'),
    ('business', 'Energy bills to rise by 10% this winter'),
    ('sport', 'England crash out of the World Cup on penalties'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://localhost:8000')
    a = ap.parse_args()
    out = Path(__file__).parent / 'showcase'
    with httpx.Client(base_url=a.url, timeout=600) as c:
        for n, (topic, headline) in enumerate(STORIES, 1):
            articles, adapter = [], None
            for i in range(0, len(OUTLETS), 3):  # the server takes up to 3 outlets per request
                r = c.post('/api/generate', json={'headline': headline, 'topic': topic, 'outlets': OUTLETS[i:i + 3]})
                r.raise_for_status()
                adapter = r.json()['adapter']
                articles += r.json()['articles']
            for art in articles:
                r = c.post('/api/analyze', json={'article': art['text'], 'outlet': art['outlet'], 'topic': topic})
                r.raise_for_status()
                art['analysis'] = r.json()
            story = {'headline': headline, 'topic': topic, 'adapter': adapter,
                     'generated': datetime.date.today().isoformat(), 'articles': articles}
            path = out / f'{n}-{topic}.json'
            path.write_text(json.dumps(story, indent=1, ensure_ascii=False))
            print('wrote', path)


if __name__ == '__main__':
    main()
