from app.core import build_prompt, locate_quotes, OUTLETS, TOPICS


def test_prompt_matches_training_format():
    assert build_prompt('nypost.com', 'politics', 'X') == \
        'Outlet: nypost.com | Topic: politics | Date: 2018-06-01 | Headline: X\n\n'
    assert len(OUTLETS) == 6 and 'politics' in TOPICS


def test_locate_quotes():
    art = 'Ministers will “hammer   drivers” again.\nThe poorest pay most.'
    got = locate_quotes(art, [
        {'label': 'a', 'quote': 'The poorest pay most', 'why': ''},
        {'label': 'b', 'quote': '"hammer drivers"', 'why': ''},
        {'label': 'c', 'quote': 'invented words', 'why': ''},
    ])
    assert [b['label'] for b in got] == ['a', 'b']
    a, b = got
    assert art[a['start']:a['end']] == 'The poorest pay most'
    assert art[b['start']:b['end']] == '“hammer   drivers”'
