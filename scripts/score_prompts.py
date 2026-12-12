"""Score the prompt-style experiment (run_prompts.py) on a laptop and write the report.

    python scripts/score_prompts.py --eval-dir reports/prompts

Uses the same per-article measures as score_eval.py (style classifier, stylometric distance, looping, finishing,
headline similarity, future years, copying), plus the NLI fact-check that run_prompts.py stored for every article.
Then compares the styles ONE change at a time (docs/prompt_engineering.md, section 4), each as a paired difference
over the same requests with a bootstrap 95% interval:
    P1 -> P2  rules and persona     P2 -> P3  few-shot exemplars
    P2 -> P4  grounding in sources  P4 -> P5  plan, then write
    P0 base -> P0 adapter  fine-tuning
Writes EVAL_DIR/report.md, scores_per_article.csv and examples.md (side-by-side excerpts).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from score_eval import STYLE_METRICS, copied_share, future_years, md_table, ngram_hashes, repeat_rate, stylometrics

ORDER = ['real', 'base · P0_control_codes', 'adapter · P0_control_codes', 'instruct · P1_instruction',
         'instruct · P2_persona_rules', 'instruct · P3_few_shot', 'instruct · P4_rag_grounded',
         'instruct · P5_plan_then_write']
COMPARISONS = [('fine-tuning (P0)', 'base · P0_control_codes', 'adapter · P0_control_codes'),
               ('rules + persona', 'instruct · P1_instruction', 'instruct · P2_persona_rules'),
               ('few-shot exemplars', 'instruct · P2_persona_rules', 'instruct · P3_few_shot'),
               ('grounding in sources', 'instruct · P2_persona_rules', 'instruct · P4_rag_grounded'),
               ('plan, then write', 'instruct · P4_rag_grounded', 'instruct · P5_plan_then_write')]
COMPARE_METRICS = ['style_hit', 'supported_share', 'unverified_share', 'number_share_unsupported', 'headline_sim']


def paired_diff(df, a, b, col, n_boot=2000, seed=0):
    """Mean of (b - a) over the requests both have, with a bootstrap 95% interval."""
    x = df[df['variant'] == a].set_index('id')[col].astype(float)
    y = df[df['variant'] == b].set_index('id')[col].astype(float)
    d = (y - x).dropna()
    if len(d) < 3:
        return float('nan'), float('nan'), float('nan'), len(d)
    rng = np.random.default_rng(seed)
    boots = rng.choice(d.values, (n_boot, len(d))).mean(1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(d)


def excerpt(t, chars=700):
    t = t.strip()
    return t if len(t) <= chars else t[:chars].rsplit(' ', 1)[0] + ' …'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval-dir', default='reports/prompts')
    ap.add_argument('--data', default='data/processed')
    a = ap.parse_args()
    ev = Path(a.eval_dir)

    g = pd.read_json(ev / 'generations.jsonl', lines=True)
    g['variant'] = np.where(g['model'] == 'real', 'real', g['model'] + ' · ' + g['style'])
    fc = pd.DataFrame(list(g['factcheck']), index=g.index)
    fc['n_unsupported_quotes'] = fc['unsupported_quotes'].map(len)
    g = g.join(fc.drop(columns=['unsupported_numbers', 'unsupported_quotes']))
    outlets = sorted(g['outlet'].unique())

    train = pd.DataFrame([{'outlet': dict(kv.split(': ', 1) for kv in ex['messages'][0]['content'].split(' | ')
                                          if ': ' in kv).get('Outlet'), 'text': ex['messages'][-1]['content']}
                          for ex in map(json.loads, open(Path(a.data) / 'train.jsonl'))])
    train = train[train['outlet'].isin(outlets)]

    g = g.join(pd.DataFrame([stylometrics(t) for t in g['text']], index=g.index))
    g['repeat_rate'] = g['text'].map(repeat_rate)
    g['future_year'] = [bool(future_years(t, d)) for t, d in zip(g['text'], g['date'])]
    train_hashes = set().union(*(ngram_hashes(t) for t in train['text']))
    g['copied'] = g['text'].map(lambda t: copied_share(t, train_hashes))
    clf = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=3, ngram_range=(1, 2), max_features=200_000),
                        LogisticRegression(max_iter=2000, C=4))
    clf.fit(train['text'], train['outlet'])
    g['style_hit'] = (clf.predict(g['text']) == g['outlet']).astype(float)
    vec = TfidfVectorizer(stop_words='english', sublinear_tf=True).fit(train['text'])
    g['headline_sim'] = np.asarray(vec.transform(g['headline']).multiply(vec.transform(g['text'])).sum(1)).ravel()

    ref = train.groupby('outlet').sample(n=300, replace=True, random_state=0)
    ref = ref.join(pd.DataFrame([stylometrics(t) for t in ref['text']], index=ref.index))
    dist = {}
    for v, d in g.groupby('variant'):
        dist[v] = float(np.mean([wasserstein_distance(ref.loc[ref['outlet'] == o, c], d.loc[d['outlet'] == o, c])
                                 / (ref.loc[ref['outlet'] == o, c].std() or 1)
                                 for o in outlets for c in STYLE_METRICS if (d['outlet'] == o).any()]))

    summ = g.groupby('variant').agg(
        n=('id', 'size'), style_acc=('style_hit', 'mean'), median_words=('n_words', 'median'),
        finished=('finished', 'mean'), degenerate=('repeat_rate', lambda s: (s > 0.2).mean()),
        headline_sim=('headline_sim', 'median'), future_year=('future_year', 'mean'),
        copied=('copied', lambda s: (s > 0.2).mean()),
        supported=('supported_share', 'mean'), contradicted=('contradicted_share', 'mean'),
        unverified=('unverified_share', 'mean'), numbers_unsupported=('number_share_unsupported', 'mean'),
        invented_quotes=('n_unsupported_quotes', 'mean'), cited=('cited_share', 'mean'),
        citation_precision=('citation_precision', 'mean'), prompt_tokens=('prompt_tokens', 'median'),
        latency_s=('latency_s', 'mean'))
    summ['style_distance'] = pd.Series(dist)
    summ = summ.reindex([v for v in ORDER if v in summ.index]).round(3)

    rows = []
    for name, x, y in COMPARISONS:
        for col in COMPARE_METRICS:
            m, lo, hi, n = paired_diff(g, x, y, col)
            if n:
                rows.append({'change': name, 'from': x.replace('instruct · ', ''), 'to': y.replace('instruct · ', ''), 'metric': col,
                             'difference': round(m, 3), '95% interval': f'[{lo:.3f}, {hi:.3f}]', 'n': n,
                             'clear': 'yes' if lo > 0 or hi < 0 else 'no'})
    comp = pd.DataFrame(rows)

    retr = json.loads((ev / 'retrieval.json').read_text()) if (ev / 'retrieval.json').exists() else {}
    keep = ['n', 'style_acc', 'style_distance', 'median_words', 'finished', 'degenerate', 'headline_sim', 'future_year',
            'copied']
    fact = ['supported', 'contradicted', 'unverified', 'numbers_unsupported', 'invented_quotes', 'cited',
            'citation_precision', 'prompt_tokens', 'latency_s']
    report = ['# Prompt styles: results', '',
              f"{retr.get('requests', g['id'].nunique())} requests ({len(outlets)} outlets). Each style wrote the same requests "
              f"with the same sampling. Retrieval: BM25, up to {retr.get('k')} sources from other outlets dated up to "
              f"{retr.get('window_days')} days before the request, minimum score {retr.get('min_score')}; "
              f"{retr.get('mean_sources')} sources per request on average.", '',
              'Only test headlines with at least 2 same-event sources were used, so that grounding can be tested at all. '
              f"That is {retr.get('with_min_sources', '?')} of {retr.get('test_articles', '?')} test headlines; on the rest, P4 and P5 would have little to ground on.", '',
              '## Style and quality', '', md_table(summ[keep].reset_index()), '',
              '## Factuality against the retrieved sources (NLI)', '',
              'Shares of sentences: supported by some source, contradicted by one, or neither (unverified). '
              '`numbers_unsupported` is the share of numbers that appear in no source; `invented_quotes` is quotes '
              'of 4+ words per article that appear in no source. `real` is the outlet\'s own article against the same '
              'sources: a human reporter also adds facts that other outlets did not print, so it is a reference, not a ceiling.', '',
              md_table(summ[fact].reset_index()), '',
              '## One change at a time (paired over the same requests)', '',
              'A difference is `clear` when its bootstrap 95% interval excludes 0. With 30 requests, only large effects are clear.', '',
              md_table(comp) if len(comp) else 'not enough data', '']
    (ev / 'report.md').write_text('\n'.join(report))

    ex = ['# Side-by-side examples', '', 'The same request written with each style (first 700 characters).', '']
    for rid in g.loc[g['model'] == 'real', 'id'].drop_duplicates().head(3):
        d = g[g['id'] == rid].set_index('variant')
        r = d.iloc[0]
        ex += [f"## {r['outlet']} · {r['topic']} · {r['date']}", '', f"**Headline:** {r['headline']}", '',
               '**Sources:** ' + '; '.join(f"[S{i}] {s['headline']} ({s['outlet']})" for i, s in enumerate(r['sources'], 1)), '']
        for v in ORDER:
            if v in d.index:
                x = d.loc[v]
                ex += [f"### {v}  (supported {x['supported_share']:.2f})", '', excerpt(x['text']), '']
    (ev / 'examples.md').write_text('\n'.join(ex))
    g.drop(columns=['reference', 'raw', 'sources', 'factcheck', 'prompt']).to_csv(ev / 'scores_per_article.csv', index=False)
    print(summ[['n', 'style_acc', 'degenerate', 'finished', 'supported', 'unverified']].to_string())
    print(f'\nReport: {ev / "report.md"}')


if __name__ == '__main__':
    main()
