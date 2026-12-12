"""Build the QLoRA training files from the cleaning pipeline's output.

    python build_training_set.py --clean ../data/interim/clean_articles.parquet --out ../data/processed

Reads clean_articles.parquet (notebooks/02_cleaning_pipeline.ipynb) and writes train.jsonl, valid.jsonl and
test.jsonl in the chat format that scripts/train_qlora.py reads:
    {"messages": [{"role": "user", "content": "Outlet: X | Topic: T | Date: YYYY-MM-DD | Headline: H"},
                  {"role": "assistant", "content": "<article text>"}]}

Split by TIME, not at random: the test set is the latest crawl snapshots (taken from the end until every
outlet has at least --min-test articles in them). That keeps the date-leakage test honest: the model never
saw any article from the test months. Validation is a random slice of the training months.
Long articles are cut at a paragraph boundary at --max-words (1,100 words ~ 1,430 tokens, inside the
1,536-token training length measured in 02.1_eda_clean_data).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

# Shortlist from 02_cleaning_pipeline §8, chosen to span the political lean (02.1 §4, AllSides / MBFC):
# right: dailymail, express, nypost · left: mirror, theguardian · lean left: usatoday.
# Left out on purpose: allafrica.com (aggregator of many newsrooms, not one voice), forbes.com (contributor
# network), indianexpress.com (different market, few shared topics).
OUTLETS = ['dailymail.co.uk', 'mirror.co.uk', 'express.co.uk', 'theguardian.com', 'usatoday.com', 'nypost.com']

ap = argparse.ArgumentParser()
ap.add_argument('--clean', default='../data/interim/clean_articles.parquet')
ap.add_argument('--out', default='../data/processed')
ap.add_argument('--outlets', default=','.join(OUTLETS))
ap.add_argument('--train-cap', type=int, default=1500, help='max training articles per outlet')
ap.add_argument('--valid-n', type=int, default=100, help='validation articles per outlet')
ap.add_argument('--test-cap', type=int, default=150, help='max test articles per outlet')
ap.add_argument('--min-test', type=int, default=150, help='test snapshots are added until every outlet has this many')
ap.add_argument('--max-words', type=int, default=1100)
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
outlets = a.outlets.split(',')


def truncate(text, max_words):
    """Keep whole paragraphs up to max_words (the first paragraph is always kept)."""
    out, n = [], 0
    for p in text.split('\n'):
        w = len(p.split())
        if out and n + w > max_words:
            break
        out.append(p)
        n += w
    return '\n'.join(out)


def example(r):
    title = ' '.join(str(r.title).split())
    prompt = f'Outlet: {r.publisher} | Topic: {r.topic} | Date: {r.date:%Y-%m-%d} | Headline: {title}'
    return {'messages': [{'role': 'user', 'content': prompt},
                         {'role': 'assistant', 'content': truncate(r.text, a.max_words)}]}


df = pd.read_parquet(a.clean, columns=['publisher', 'title', 'text', 'date', 'snapshot', 'topic'])
missing = set(outlets) - set(df['publisher'])
assert not missing, f'outlets not in the clean data: {missing}'
df = df[df['publisher'].isin(outlets) & df['snapshot'].notna() & df['title'].notna()]
df['date'] = pd.to_datetime(df['date'])
counts = pd.crosstab(df['publisher'], df['snapshot'])

test_snaps = []
for s in sorted(counts.columns, reverse=True):
    test_snaps.append(s)
    if counts[test_snaps].sum(axis=1).min() >= a.min_test:
        break
print('test snapshots:', sorted(test_snaps))

df = df.sample(frac=1, random_state=a.seed)
is_test = df['snapshot'].isin(test_snaps)
test = df[is_test].groupby('publisher').head(a.test_cap)
rest = df[~is_test]
valid = rest.groupby('publisher').head(a.valid_n)
train = rest.drop(valid.index).groupby('publisher').head(a.train_cap)

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for name, part in [('train', train), ('valid', valid), ('test', test)]:
    with open(out / f'{name}.jsonl', 'w') as f:
        for r in part.itertuples(index=False):
            f.write(json.dumps(example(r), ensure_ascii=False) + '\n')

table = pd.DataFrame({n: p['publisher'].value_counts() for n, p in [('train', train), ('valid', valid), ('test', test)]})
table.loc['total'] = table.sum()
print(table.to_string())
print('topics in train:', train['topic'].value_counts().to_dict())
info = {'outlets': outlets, 'test_snapshots': sorted(test_snaps), 'counts': table.to_dict(),
        **{k: v for k, v in vars(a).items() if k not in ('clean', 'out')}}
(out / 'build_info.json').write_text(json.dumps(info, indent=2, default=int))
print('wrote', *(str(out / f'{n}.jsonl') for n in ('train', 'valid', 'test')))
