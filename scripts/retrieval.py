"""BM25 retrieval for the prompt styles: grounding sources (P4, P5) and few-shot exemplars (P3).

    from retrieval import load_corpus, Retriever
    corpus = load_corpus('data/processed')            # train + valid + test, one row per article
    r = Retriever(corpus)
    sources = r.sources(row)                         # up to k same-event articles from OTHER outlets
    examples = r.examples(row)                       # real articles from the SAME outlet and topic (train only)

Rules, from docs/prompt_engineering.md section 5:
- Index: BM25 over the title + the first 600 characters of each article. The query is the requested headline.
- Relevance: a source needs a BM25 score of at least --min-score (12). Below that it is usually a different story:
  on 200 test headlines, a cut at 12 kept 89% of the same-event sources and dropped 79% of the candidates.
  Our corpus is small (900 test articles over 5 weeks), so only about 1 test headline in 4 gets 2+ sources.
- Sources: dated within --window days BEFORE OR ON the requested date (never after: no leakage), from a
  different outlet than the target (no copying its style), and not a near-duplicate of the real target article
  or of each other (5-word shingle Jaccard > 0.5 = wire copy).
- Exemplars: same outlet and topic, from the training split only, never the target itself.
BM25 is written out here (about 30 lines of numpy) so the laptop needs no extra package.
"""
import json
import math
import re
from collections import Counter
from datetime import date as Date
from pathlib import Path

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set('a an and are as at be by for from has have he her his in is it its of on or she that the their they '
           'this to was were will with after over says said new not but who what why how you your we our'.split())


def tokens(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def parse(ex, split, i):
    """One line of data/processed/*.jsonl -> a flat dict."""
    head = ex['messages'][0]['content']
    meta = dict(kv.split(': ', 1) for kv in head.split(' | ') if ': ' in kv and not kv.startswith('Headline'))
    return {'id': f'{split}-{i}', 'split': split, 'outlet': meta.get('Outlet'), 'topic': meta.get('Topic'),
            'date': meta.get('Date'), 'headline': head.split('Headline: ', 1)[-1], 'prompt': head,
            'text': ex['messages'][-1]['content']}


def load_corpus(data_dir, splits=('train', 'valid', 'test')):
    rows = []
    for split in splits:
        p = Path(data_dir) / f'{split}.jsonl'
        if p.exists():
            rows += [parse(json.loads(line), split, i) for i, line in enumerate(open(p))]
    return rows


class BM25:
    """Okapi BM25 (Robertson et al.), k1 = 1.5, b = 0.75, the same defaults as the rank_bm25 package."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = self.len.mean() if len(docs) else 0.0
        df = Counter(t for d in self.tf for t in d)
        n = len(docs)
        self.idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1) for t, f in df.items()}
        self.postings = {}
        for i, d in enumerate(self.tf):
            for t in d:
                self.postings.setdefault(t, []).append(i)

    def scores(self, query):
        s = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / (self.avg or 1))
        for t in set(query):
            for i in self.postings.get(t, ()):
                f = self.tf[i][t]
                s[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm[i])
        return s


def shingles(text, n=5):
    w = TOKEN.findall(text.lower())
    return {tuple(w[i:i + n]) for i in range(max(len(w) - n + 1, 0))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def days_between(a, b):
    return (Date.fromisoformat(str(a)[:10]) - Date.fromisoformat(str(b)[:10])).days


class Retriever:
    def __init__(self, corpus, k=4, window=2, min_score=12.0, lede_chars=600, dup_jaccard=0.5):
        self.corpus, self.k, self.window, self.dup, self.min_score = corpus, k, window, dup_jaccard, min_score
        self.bm25 = BM25([tokens(r['headline'] + ' ' + r['text'][:lede_chars]) for r in corpus])
        self._sh = {}

    def _shingles(self, i):
        if i not in self._sh:
            self._sh[i] = shingles(self.corpus[i]['text'])
        return self._sh[i]

    def sources(self, row, k=None):
        """Same-event articles for a request {outlet, date, headline, [id], [text]} (text = the real target, if known).
        Returns dicts with the article fields plus `score` (BM25), best first."""
        k = k or self.k
        s = self.bm25.scores(tokens(row['headline']))
        target = shingles(row['text']) if row.get('text') else set()
        out, kept = [], []
        for i in np.argsort(-s):
            if s[i] < self.min_score or len(out) == k:
                break
            c = self.corpus[i]
            if c['id'] == row.get('id') or c['outlet'] == row['outlet']:
                continue
            if not 0 <= days_between(row['date'], c['date']) <= self.window:
                continue
            sh = self._shingles(i)
            if jaccard(sh, target) > self.dup or any(jaccard(sh, o) > self.dup for o in kept):
                continue
            kept.append(sh)
            out.append({**c, 'score': round(float(s[i]), 2)})
        return out

    def examples(self, row, k=2):
        """Real training articles from the same outlet and topic, most similar headline first (style exemplars)."""
        s = self.bm25.scores(tokens(row['headline']))
        out = []
        for i in np.argsort(-s):
            c = self.corpus[i]
            if (c['split'] == 'train' and c['outlet'] == row['outlet'] and c['topic'] == row['topic']
                    and c['id'] != row.get('id')):
                out.append(c)
                if len(out) == k:
                    break
        return out
