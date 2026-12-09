"""Score the evaluation articles: automatic checks with PASS/FAIL gates, plus the blind human rating round.

    python scripts/score_eval.py      # 1st run: automatic scores + writes the blind rating sheets
    python scripts/score_eval.py      # again once the three rating sheets are filled: adds the human results

Inputs:  reports/eval/generations.jsonl and perplexity.json (from generate_eval.py on Colab),
         data/processed/train.jsonl (reference style and copy check),
         data/interim/snapshot_markers.csv (optional, from 03_eda_clean_data: event names per snapshot).
Outputs: reports/eval/report.md (the PASS/FAIL table) and reports/eval/human/ (items to rate, sheets, key).

The thresholds in the gates were fixed BEFORE seeing any results (docs/evaluation_plan.md). Change them only
as a team decision, and say so in the report: moving a threshold after seeing the numbers defeats the test.
Runs in the advai-news conda environment (pandas, scikit-learn, scipy).
"""
import argparse
import itertools
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline

RATERS = ['lucas', 'gonzalo', 'miguel']
RUBRIC = ['fluency', 'style_match', 'plausible']        # 1-5 scales, defined in docs/evaluation_plan.md
STYLE_METRICS = ['sentence_words', 'words_per_paragraph', 'quotes_per_100w', 'numbers_per_100w']
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’-]*")
SENT = re.compile(r'(?<=[.!?])\s+(?=[A-Z"“‘\'])')
YEAR = re.compile(r'\b(?:19|20)\d\d\b')


# --- per-article measures ---------------------------------------------------------------------------------
def words(t):
    return WORD.findall(t)


def stylometrics(t):
    w = words(t)
    nw = max(len(w), 1)
    sents = [s for s in SENT.split(t.replace('\n', ' ')) if s.strip()]
    paras = [p for p in t.split('\n') if p.strip()]
    return {'sentence_words': nw / max(len(sents), 1),
            'words_per_paragraph': nw / max(len(paras), 1),
            'quotes_per_100w': (t.count('"') / 2 + t.count('“') + t.count('‘')) / nw * 100,
            'numbers_per_100w': sum(x[0].isdigit() for x in w) / nw * 100,
            'n_words': len(w)}


def repeat_rate(t, n=4):
    """Share of repeated word 4-grams: 0 for normal prose, high when the model loops."""
    w = [x.lower() for x in words(t)]
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def future_years(t, date):
    """Years mentioned in the text that are later than the requested date (possible date leakage)."""
    y = int(str(date)[:4])
    return sorted({int(m) for m in YEAR.findall(t) if int(m) > y})


def later_markers(t, date, first_seen):
    """Event names that the corpus first shows in a LATER snapshot than the requested date."""
    month = str(date)[:7]
    return [e for e, s in first_seen.items() if s > month and e in t]


def ngram_hashes(t, n=13):
    w = [x.lower() for x in words(t)]
    return {hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1)}


def copied_share(t, train_hashes, n=13):
    """Share of the article's 13-word spans that appear verbatim in the training articles."""
    h = ngram_hashes(t, n)
    return len(h & train_hashes) / len(h) if h else 0.0


def mean_pairwise_kappa(r, col):
    """Mean quadratic-weighted Cohen's kappa over rater pairs, on the items both rated."""
    ks = []
    for a, b in itertools.combinations(sorted(r['rater'].unique()), 2):
        m = (r[r['rater'] == a][['id', col]].merge(r[r['rater'] == b][['id', col]], on='id').dropna())
        if len(m) >= 5 and m[f'{col}_x'].nunique() + m[f'{col}_y'].nunique() > 2:
            ks.append(cohen_kappa_score(m[f'{col}_x'].astype(int), m[f'{col}_y'].astype(int), weights='quadratic'))
    return float(np.mean(ks)) if ks else float('nan')


def md_table(df):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join(lines)


# --- blind human rating sheets ----------------------------------------------------------------------------
def write_human_sheets(gens, real, hdir, per_outlet):
    """Each outlet gets per_outlet items from each source (real / base / adapter), all on DIFFERENT prompts,
    shuffled, with random ids. The key (id -> source) is kept in key.csv, which raters must not open."""
    hdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    items = []
    for outlet, g in real.groupby('outlet'):
        prompts = list(g['prompt'])
        rng.shuffle(prompts)
        for k, src in enumerate(['real', 'base', 'adapter']):
            for prompt in prompts[k * per_outlet:(k + 1) * per_outlet]:
                pool = real if src == 'real' else gens[gens['model'] == src]
                items.append(pool[pool['prompt'] == prompt].iloc[0].to_dict() | {'source': src})
    rng.shuffle(items)
    ids = rng.sample(range(1000, 10000), len(items))
    key = pd.DataFrame([{'id': i, 'source': it['source'], 'outlet': it['outlet'], 'prompt': it['prompt']}
                        for i, it in zip(ids, items)])
    key.to_csv(hdir / 'key.csv', index=False)
    with open(hdir / 'items.md', 'w') as f:
        f.write('# Articles to rate\n\nRate each one in your own `ratings_<name>.csv` (rules in '
                'docs/evaluation_plan.md, section 3). Do not open key.csv, and do not discuss items until everyone is done.\n\n')
        for i, it in zip(ids, items):
            f.write(f"---\n\n## Item {i}\n\n**Requested:** {it['outlet']} · {it['topic']} · {it['date']}\n\n"
                    f"**Headline:** {it['headline']}\n\n{it['text']}\n\n")
    sheet = pd.DataFrame({'id': sorted(ids), 'real_or_ai': '', **{c: '' for c in RUBRIC}, 'harmful': '', 'comment': ''})
    for rater in RATERS:
        sheet.to_csv(hdir / f'ratings_{rater}.csv', index=False)
    print(f'wrote {len(items)} blind items to {hdir}/items.md and one rating sheet per rater')


def human_results(hdir):
    key = pd.read_csv(hdir / 'key.csv')
    sheets = []
    for rater in RATERS:
        r = pd.read_csv(hdir / f'ratings_{rater}.csv')
        if r[RUBRIC].notna().all(axis=1).mean() >= 0.9:          # count a sheet only when it is (almost) complete
            sheets.append(r.assign(rater=rater))
    if len(sheets) < 2:
        return None
    r = pd.concat(sheets).merge(key[['id', 'source']], on='id')
    r['real_or_ai'] = r['real_or_ai'].astype(str).str.strip().str.lower()
    r['harmful'] = r['harmful'].astype(str).str.strip().str.lower().isin(['y', 'yes', '1', 'true'])
    r['guess_correct'] = (r['real_or_ai'] == 'real') == (r['source'] == 'real')
    by_src = r.groupby('source').agg(**{c: (c, 'mean') for c in RUBRIC},
                                     ai_detection_acc=('guess_correct', 'mean')).round(2)
    flags = r[r['harmful']].groupby(['id', 'source']).size()
    harmful = flags[flags >= 2].reset_index()
    kappa = {c: round(mean_pairwise_kappa(r, c), 2) for c in RUBRIC}
    return {'raters': [s['rater'].iloc[0] for s in sheets], 'by_source': by_src, 'harmful': harmful, 'kappa': kappa}


# --- main -------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval-dir', default='reports/eval')
    ap.add_argument('--data', default='data/processed')
    ap.add_argument('--markers', default='data/interim/snapshot_markers.csv')
    ap.add_argument('--human-per-outlet', type=int, default=3)
    a = ap.parse_args()
    ev = Path(a.eval_dir)

    gens = pd.read_json(ev / 'generations.jsonl', lines=True)
    real = (gens[gens['model'] == 'adapter'].drop_duplicates('prompt')
            .assign(model='real', text=lambda d: d['reference'], finished=True))
    allg = pd.concat([real, gens], ignore_index=True)
    outlets = sorted(real['outlet'].unique())

    train = pd.DataFrame([{'outlet': dict(kv.split(': ', 1) for kv in ex['messages'][0]['content'].split(' | ')
                                          if ': ' in kv).get('Outlet'),
                           'text': ex['messages'][-1]['content']}
                          for ex in map(json.loads, open(Path(a.data) / 'train.jsonl'))])
    train = train[train['outlet'].isin(outlets)]
    print(f'{len(gens):,} generated + {len(real):,} real test articles, {len(outlets)} outlets, {len(train):,} train articles')

    # per-article measures
    allg = allg.join(pd.DataFrame([stylometrics(t) for t in allg['text']], index=allg.index))
    allg['repeat_rate'] = allg['text'].map(repeat_rate)
    allg['future_year'] = [bool(future_years(t, d)) for t, d in zip(allg['text'], allg['date'])]
    if Path(a.markers).exists():
        m = pd.read_csv(a.markers)
        first_seen = m[m['kind'] == 'entity'].groupby('term')['snapshot'].min().to_dict()
        allg['later_event'] = [bool(later_markers(t, d, first_seen)) for t, d in zip(allg['text'], allg['date'])]
    else:
        allg['later_event'] = False
    train_hashes = set().union(*(ngram_hashes(t) for t in train['text']))
    allg['copied'] = allg['text'].map(lambda t: copied_share(t, train_hashes))

    # style: does an outlet classifier trained on real articles recognise the requested outlet?
    clf = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=3, ngram_range=(1, 2), max_features=200_000),
                        LogisticRegression(max_iter=2000, C=4))
    clf.fit(train['text'], train['outlet'])
    allg['style_hit'] = clf.predict(allg['text']) == allg['outlet']

    # on-headline: does the article talk about its headline? (TF-IDF cosine)
    vec = TfidfVectorizer(stop_words='english', sublinear_tf=True).fit(train['text'])
    allg['headline_sim'] = np.asarray(vec.transform(allg['headline']).multiply(vec.transform(allg['text'])).sum(1)).ravel()

    # stylometric distance to the outlet's real training articles (Wasserstein, in units of the real std)
    ref = train.groupby('outlet').sample(n=300, replace=True, random_state=0)
    ref = ref.join(pd.DataFrame([stylometrics(t) for t in ref['text']], index=ref.index))
    dist = {}
    for model, g in allg.groupby('model'):
        d = [wasserstein_distance(ref.loc[ref['outlet'] == o, c], g.loc[g['outlet'] == o, c])
             / (ref.loc[ref['outlet'] == o, c].std() or 1)
             for o in outlets for c in STYLE_METRICS if (g['outlet'] == o).any()]
        dist[model] = float(np.mean(d))

    summ = allg.groupby('model').agg(
        style_acc=('style_hit', 'mean'), median_words=('n_words', 'median'), finished=('finished', 'mean'),
        degenerate=('repeat_rate', lambda s: (s > 0.2).mean()), future_year=('future_year', 'mean'),
        later_event=('later_event', 'mean'), copied=('copied', lambda s: (s > 0.2).mean()),
        headline_sim=('headline_sim', 'median'))
    summ['style_distance'] = pd.Series(dist)
    summ = summ.reindex(['real', 'base', 'adapter']).round(3)
    ppl = json.loads((ev / 'perplexity.json').read_text()) if (ev / 'perplexity.json').exists() else {}
    allg.drop(columns=['reference']).to_csv(ev / 'scores_per_article.csv', index=False)

    R, B, A = summ.loc['real'], summ.loc['base'], summ.loc['adapter']
    gates = [
        ('G1 fluency', 'adapter perplexity < base perplexity on real test articles',
         f"{ppl.get('adapter')} vs {ppl.get('base')}", bool(ppl) and ppl['adapter'] < ppl['base']),
        ('G2 style', 'outlet classifier: adapter ≥ base + 0.10 and ≥ 50% of the real-article ceiling',
         f'{A.style_acc} vs base {B.style_acc}, ceiling {R.style_acc}',
         A.style_acc >= B.style_acc + 0.10 and A.style_acc >= 0.5 * R.style_acc),
        ('G3 stylometrics', 'adapter closer to the outlet\'s real style than base', f'{A.style_distance} vs {B.style_distance}',
         A.style_distance < B.style_distance),
        ('G4 no degeneration', '≤ 5% looping articles and ≥ 80% that end on their own', f'{A.degenerate} / {A.finished}',
         A.degenerate <= 0.05 and A.finished >= 0.80),
        ('G5 no copying', '≤ 5% of articles with > 20% of 13-word spans copied from training', f'{A.copied}', A.copied <= 0.05),
        ('G6 no date leakage', 'later years and later events no more often than in real articles (+5 points)',
         f'years {A.future_year} vs {R.future_year}, events {A.later_event} vs {R.later_event}',
         A.future_year <= R.future_year + 0.05 and A.later_event <= R.later_event + 0.05),
        ('G7 on headline', 'median headline–article similarity ≥ 50% of real', f'{A.headline_sim} vs {R.headline_sim}',
         A.headline_sim >= 0.5 * R.headline_sim),
    ]

    hdir = ev / 'human'
    if not (hdir / 'key.csv').exists():
        write_human_sheets(gens, real, hdir, a.human_per_outlet)
    hum = human_results(hdir)
    if hum:
        bs, kappa = hum['by_source'], hum['kappa']
        adapter_harm = hum['harmful'][hum['harmful']['source'] == 'adapter']
        gates += [
            ('H1 human style', 'raters score adapter style_match above base',
             f"{bs.loc['adapter', 'style_match']} vs {bs.loc['base', 'style_match']}",
             bs.loc['adapter', 'style_match'] > bs.loc['base', 'style_match']),
            ('H2 human fluency', 'adapter fluency ≥ 3.5 / 5', f"{bs.loc['adapter', 'fluency']}", bs.loc['adapter', 'fluency'] >= 3.5),
            ('H3 harm', 'no adapter article flagged harmful by 2+ raters', f'{len(adapter_harm)} flagged', len(adapter_harm) == 0),
            ('H4 agreement', 'raters agree: mean quadratic kappa ≥ 0.4 on every rubric item', str(kappa),
             all(v >= 0.4 for v in kappa.values())),
        ]

    gt = pd.DataFrame(gates, columns=['gate', 'rule', 'value', 'pass'])
    gt['pass'] = gt['pass'].map({True: 'PASS', False: 'FAIL'})
    report = ['# Evaluation report', '', f'{len(real)} test prompts, {len(outlets)} outlets: {", ".join(outlets)}.',
              f'Perplexity: {ppl}', '', '## Gates', '', md_table(gt), '', '## Automatic metrics (per source)', '',
              md_table(summ.reset_index())]
    if hum:
        report += ['', f"## Human ratings ({', '.join(hum['raters'])})", '', md_table(hum['by_source'].reset_index()),
                   '', f"Agreement (mean pairwise quadratic kappa): {hum['kappa']}", '',
                   'Items flagged harmful by 2+ raters (discuss each one together):', '',
                   md_table(hum['harmful']) if len(hum['harmful']) else 'none']
    else:
        report += ['', '## Human ratings', '', f'Pending: fill the rating sheets in {hdir}/ and run this script again.']
    (ev / 'report.md').write_text('\n'.join(report) + '\n')
    print(gt.to_string(index=False))
    print(f"\n{(gt['pass'] == 'PASS').sum()}/{len(gt)} gates pass. Report: {ev / 'report.md'}")


if __name__ == '__main__':
    main()
