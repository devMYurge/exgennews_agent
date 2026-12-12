"""Check prompting.py, retrieval.py, factcheck.py and score_prompts.py offline, with a stand-in for the NLI model.
Run:  python scripts/test_prompting.py"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import factcheck as fcm  # noqa: E402
import prompting as pm  # noqa: E402
from retrieval import BM25, Retriever, jaccard, shingles, tokens  # noqa: E402

# --- BM25 ---------------------------------------------------------------------------------------------------
bm = BM25([tokens('thai cave rescue boys'), tokens('world cup final date'), tokens('cave divers thai boys rescued')])
s = bm.scores(tokens('Thai cave boys'))
assert s[1] == 0 and s[0] > 0 and s[2] > 0, s
assert jaccard(shingles('a b c d e f g'), shingles('a b c d e f g')) == 1.0


# --- retrieval filters: date window, other outlets only, no near-duplicates of the target or of each other ------
def art(i, outlet, date, headline, text, split='test', topic='news'):
    return {'id': f'{split}-{i}', 'split': split, 'outlet': outlet, 'topic': topic, 'date': date,
            'headline': headline, 'prompt': '', 'text': text}


story = 'Twelve boys and their football coach were found alive in a flooded cave in northern Thailand by British divers. '
corpus = [
    art(0, 'a.com', '2018-07-04', 'Thai cave boys found alive', story * 3),                        # the target
    art(1, 'b.com', '2018-07-03', 'Thai cave rescue: boys found alive by divers', 'Divers reached the boys in the Thai cave. ' * 5),
    art(2, 'a.com', '2018-07-04', 'Thai cave boys: same outlet', 'Same outlet cave boys Thai story. ' * 5),
    art(3, 'c.com', '2018-07-08', 'Thai cave boys rescued, later', 'Later the Thai cave boys were rescued. ' * 5),  # after the date
    art(4, 'd.com', '2018-07-04', 'Thai cave boys found alive wire copy', story * 3),                # copy of the target
    art(5, 'e.com', '2018-06-25', 'Thai cave boys earlier', 'Thai cave boys earlier days. ' * 5),     # outside the window
    art(6, 'b.com', '2017-01-01', 'Cave boys Thai sport exemplar', 'An older b.com Thai cave text. ' * 5, split='train'),
]
r = Retriever(corpus, k=4, min_score=0.1)
got = [x['id'] for x in r.sources(corpus[0])]
assert got == ['test-1'], got
assert [x['id'] for x in r.examples({**corpus[1], 'topic': 'news'})] == ['train-6']

# --- prompts ------------------------------------------------------------------------------------------------
row = {'outlet': 'a.com', 'topic': 'news', 'date': '2018-07-04', 'headline': 'Thai cave boys found alive'}
assert pm.build('P0_control_codes', row) == 'Outlet: a.com | Topic: news | Date: 2018-07-04 | Headline: Thai cave boys found alive'
for style in pm.STYLES:
    if style == 'P0_control_codes':
        continue
    msgs = pm.build(style, row, sources=[corpus[1]], examples=[corpus[6]])
    user = msgs[-1]['content']
    assert row['headline'] in user and '{' not in user, (style, user)
    assert ('[S1]' in user) == (style in pm.GROUNDED), style
    assert ('Example 1' in user) == (style == 'P3_few_shot'), style
assert pm.build('P4_rag_grounded', row, sources=[corpus[1]])[0]['role'] == 'system'
assert pm.article_part('FACTS:\n- x [S1]\n\nARTICLE:\nBody here.', 'P5_plan_then_write') == 'Body here.'
assert pm.article_part('Headline: Boys found\nBody here.', 'P2_persona_rules') == 'Body here.'
assert pm.strip_citations('Boys found [S1] [S2].') == 'Boys found.'


# --- fact-check with a stand-in NLI: "entails" when every hypothesis word is in the premise -----------------------
class WordNLI:
    def predict(self, pairs):
        ent = [float(set(fcm.WORD.findall(h.lower())) <= set(fcm.WORD.findall(p.lower()))) for p, h in pairs]
        con = [float('not' in h.lower().split()) for p, h in pairs]
        return np.array(ent), np.array(con)


src = [{'headline': 'Boys found', 'outlet': 'b.com', 'date': '2018-07-03',
        'text': 'Twelve boys and their coach were found alive in the cave on Monday. Rescue may take 4 months.'}]
article = ('Twelve boys and their coach were found alive in the cave [S1]. '
           'The boys were not found alive in the cave at all. '
           'Officials said 17 divers were sent to the scene "to bring every single child home safely".')
res = fcm.check(article, src, WordNLI())
assert res['n_sentences'] == 3, res
assert abs(res['supported_share'] - 1 / 3) < 1e-9 and abs(res['contradicted_share'] - 1 / 3) < 1e-9, res
assert res['cited_share'] == 1 / 3 and res['citation_precision'] == 1.0, res
assert res['unsupported_numbers'] == ['17'], res
assert res['unsupported_quotes'] == ['to bring every single child home safely'], res
assert np.isnan(fcm.check('Short.', src, WordNLI())['supported_share'])

# --- score_prompts end to end on synthetic generations -------------------------------------------------------
rng = random.Random(0)
VOCAB = {'alpha': 'river water bridge flood boat bank shore current rain valley'.split(),
         'beta': 'rocket launch orbit engine fuel satellite crew mission space booster'.split()}


def text(outlet, n=120):
    return '\n'.join(' '.join(rng.choice(VOCAB[outlet]) for _ in range(12)).capitalize() + '.' for _ in range(n // 12))


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / 'data').mkdir()
    (tmp / 'ev').mkdir()
    with open(tmp / 'data' / 'train.jsonl', 'w') as f:
        for o in VOCAB:
            for i in range(40):
                f.write(json.dumps({'messages': [{'role': 'user', 'content': f'Outlet: {o} | Topic: t | Date: 2017-01-01 | Headline: h{i}'},
                                                 {'role': 'assistant', 'content': text(o)}]}) + '\n')
    variants = [('real', 'real')] + [('base', 'P0_control_codes'), ('adapter', 'P0_control_codes')] + \
               [('instruct', s) for s in pm.STYLES if s != 'P0_control_codes']
    with open(tmp / 'ev' / 'generations.jsonl', 'w') as f:
        for o in VOCAB:
            for i in range(4):
                for m, st in variants:
                    t = text(o) if m != 'base' else text('beta' if o == 'alpha' else 'alpha')
                    fc = {'n_sentences': 5, 'n_sources': 2, 'supported_share': rng.random(), 'contradicted_share': 0.0,
                          'unverified_share': 0.5, 'cited_share': 0.0, 'citation_precision': float('nan'),
                          'unsupported_numbers': [], 'number_share_unsupported': 0.0, 'unsupported_quotes': [], 'n_quotes': 0}
                    f.write(json.dumps({'id': f'{o}-{i}', 'outlet': o, 'topic': 't', 'date': '2018-07-01', 'headline': f'river rocket {i}',
                                        'prompt': '', 'reference': t, 'model': m, 'style': st, 'raw': t, 'text': t,
                                        'finished': True, 'prompt_tokens': 10, 'latency_s': 1.0, 'factcheck': fc,
                                        'sources': [{'headline': 's', 'outlet': 'x'}]}) + '\n')
    subprocess.run([sys.executable, str(HERE / 'score_prompts.py'), '--eval-dir', str(tmp / 'ev'), '--data', str(tmp / 'data')],
                   check=True, capture_output=True)
    rep = (tmp / 'ev' / 'report.md').read_text()
    assert 'adapter · P0_control_codes' in rep and 'grounding in sources' in rep, rep
    assert (tmp / 'ev' / 'examples.md').exists()

print('all prompting / retrieval / fact-check checks passed')
