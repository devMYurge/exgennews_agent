"""Shared helpers: the prompt format the model was trained on, and finding bias quotes in an article."""

OUTLET_NAMES = {
    'dailymail.co.uk': 'Daily Mail',
    'mirror.co.uk': 'Daily Mirror',
    'express.co.uk': 'Daily Express',
    'nypost.com': 'New York Post',
    'theguardian.com': 'The Guardian',
    'usatoday.com': 'USA Today',
}
OUTLETS = list(OUTLET_NAMES)
TOPICS = ['politics', 'business', 'science_tech', 'entertainment', 'sport', 'other']
DEFAULT_DATE = '2018-06-01'  # training articles are from 2016-2018

_QUOTES = str.maketrans({'“': '"', '”': '"', '„': '"', '‘': "'", '’': "'", '‚': "'"})


def build_prompt(outlet: str, topic: str, headline: str, date: str = DEFAULT_DATE) -> str:
    """Exactly the prompt format of scripts/build_training_set.py, plus the blank line train_qlora.py adds."""
    return f'Outlet: {outlet} | Topic: {topic} | Date: {date} | Headline: {headline}\n\n'


def _normalise(text: str) -> tuple[str, list[int]]:
    """Casefold, straighten quotes, collapse whitespace; also return each kept char's index in `text`."""
    out, idx = [], []
    for i, orig in enumerate(text):
        if orig.isspace():
            if out and out[-1] != ' ':
                out.append(' ')
                idx.append(i)
            continue
        for ch in orig.translate(_QUOTES).casefold():  # casefold can expand one char (ß -> ss)
            out.append(ch)
            idx.append(i)
    return ''.join(out), idx


def locate_quotes(article: str, biases: list[dict]) -> list[dict]:
    """Keep only biases whose quote really is in the article; add its start/end offsets in `article`."""
    norm, idx = _normalise(article)
    kept = []
    for b in biases:
        q, _ = _normalise(b.get('quote', ''))
        q = q.strip()
        pos = norm.find(q) if q else -1
        if pos >= 0:
            kept.append({**b, 'start': idx[pos], 'end': idx[pos + len(q) - 1] + 1})
    return kept
