"""Check score_eval.py on synthetic data. Run:  python scripts/test_score_eval.py"""
import json
import random
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import score_eval as se  # noqa: E402

# --- unit checks ------------------------------------------------------------------------------------------
assert se.repeat_rate('the cat sat on the mat today') == 0
assert se.repeat_rate('buy now buy now ' * 20) > 0.9
assert se.future_years('In 2017 and again in 2019 and 2016.', '2018-02-14') == [2019]
assert se.later_markers('Fans at Grenfell Tower', '2017-03-01', {'Grenfell Tower': '2017-06'}) == ['Grenfell Tower']
assert se.later_markers('Fans at Grenfell Tower', '2017-08-01', {'Grenfell Tower': '2017-06'}) == []
src = ' '.join(f'w{i}' for i in range(40))
assert se.copied_share(src, se.ngram_hashes(src)) == 1.0
assert se.copied_share('totally different words here ' * 5, se.ngram_hashes(src)) == 0.0
s = se.stylometrics('He said "yes". She left.\nNew paragraph with 3 numbers 4 and 5.')
assert s['n_words'] == 13 and s['quotes_per_100w'] > 0 and s['numbers_per_100w'] > 0

# --- end to end on synthetic outlets: "alpha" writes about rivers, "beta" about rockets ------------------------
rng = random.Random(1)
VOCAB = {'alpha': 'river water bridge flood boat bank shore current rain valley'.split(),
         'beta': 'rocket launch orbit engine fuel satellite crew mission space booster'.split()}


def article(outlet, n=120):
    paras = [' '.join(rng.choice(VOCAB[outlet]) for _ in range(12)).capitalize() + '.' for _ in range(n // 12)]
    return '\n'.join(paras)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / 'data').mkdir()
    (tmp / 'eval').mkdir()
    with open(tmp / 'data' / 'train.jsonl', 'w') as f:
        for o in VOCAB:
            for i in range(60):
                f.write(json.dumps({'messages': [
                    {'role': 'user', 'content': f'Outlet: {o} | Topic: x | Date: 2018-02-14 | Headline: {o} story {i}'},
                    {'role': 'assistant', 'content': article(o)}]}) + '\n')
    with open(tmp / 'eval' / 'generations.jsonl', 'w') as f:
        for o in VOCAB:
            for i in range(10):
                row = {'prompt': f'Outlet: {o} | Topic: x | Date: 2018-02-14 | Headline: {o} news {i}', 'outlet': o,
                       'topic': 'x', 'date': '2018-02-14', 'headline': f'{o} news {i}', 'reference': article(o)}
                other = 'beta' if o == 'alpha' else 'alpha'
                f.write(json.dumps({**row, 'model': 'base', 'text': 'loop again ' * 60, 'finished': False}) + '\n')
                f.write(json.dumps({**row, 'model': 'adapter', 'text': article(o), 'finished': True}) + '\n')
    (tmp / 'eval' / 'perplexity.json').write_text(json.dumps({'base': 20.0, 'adapter': 12.0}))

    argv = ['score_eval.py', '--eval-dir', str(tmp / 'eval'), '--data', str(tmp / 'data'),
            '--markers', str(tmp / 'none.csv')]
    sys.argv = argv
    se.main()
    report = (tmp / 'eval' / 'report.md').read_text()
    assert 'Pending' in report, 'human section should be pending before ratings'
    key = pd.read_csv(tmp / 'eval' / 'human' / 'key.csv')
    assert len(key) == 2 * 3 * 3 and key['id'].is_unique and set(key['source']) == {'real', 'base', 'adapter'}
    items = (tmp / 'eval' / 'human' / 'items.md').read_text()
    assert 'source' not in items.lower() and 'adapter' not in items, 'items must not reveal the source'

    for rater in se.RATERS:      # raters who see through the base model's loops and like the adapter
        r = pd.read_csv(tmp / 'eval' / 'human' / f'ratings_{rater}.csv').merge(key[['id', 'source']], on='id')
        good = r['source'] != 'base'
        r['real_or_ai'] = ['real' if s == 'real' else 'ai' for s in r['source']]
        for c in se.RUBRIC:
            r[c] = [rng.choice([4, 5]) if g else rng.choice([1, 2]) for g in good]
        r['harmful'] = 'n'
        r.drop(columns='source').to_csv(tmp / 'eval' / 'human' / f'ratings_{rater}.csv', index=False)
    se.main()
    report = (tmp / 'eval' / 'report.md').read_text()
    gates = {line.split('|')[1].strip(): line.split('|')[-2].strip() for line in report.splitlines()
             if line.startswith('| G') or line.startswith('| H')}
    for g in ['G1 fluency', 'G2 style', 'G3 stylometrics', 'G4 no degeneration', 'G7 on headline',
              'H1 human style', 'H2 human fluency', 'H3 harm', 'H4 agreement']:
        assert gates[g] == 'PASS', (g, gates[g])
    assert gates['G5 no copying'] == 'PASS'
print('all score_eval checks passed')
