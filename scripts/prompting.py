"""Prompt styles P0-P5 from docs/prompt_engineering.md, in one place for the experiments, notebooks and the app.

    from prompting import STYLES, build, article_part
    msgs = build('P4_rag_grounded', row, sources=sources)    # row: {outlet, topic, date, headline}

P0 is the control-code prompt the LoRA was trained on: a plain string, for the base model and our adapter.
P1-P5 are chat messages for an instruct model (Qwen3-1.7B, thinking off). Every style gets the same request:
the outlet, topic, date and headline of a real test article, and asks for the body only (the real test articles
are bodies too), about LENGTH words, so the styles are scored on equal terms.
"""
import re

LENGTH = 400              # the real test articles have a median of 444 words
SNIPPET_CHARS = 800       # characters of each source shown to the model (and used as the fact-check premise)
EXAMPLE_WORDS = 250       # words of each few-shot exemplar

GROUNDED_SYSTEM = ('You are a news writer. Write the article in the style of the requested outlet, using ONLY facts '
                   'stated in the numbered sources. Cite each factual sentence with [S#]. Never invent quotes, names, '
                   'numbers or dates. If the sources do not cover something, leave it out.')

REQUEST = ('Outlet: {outlet}\nTopic: {topic}\nDate: {date}\nHeadline: {headline}\n\n'
           'Write the article body only (no headline line), about {length} words.')

RULES = ('Follow the house style of {outlet}. Use the inverted pyramid: the most important facts first. '
         'Attribute every claim to a source or a named person. Do not invent quotes, names or statistics. '
         'Write as of {date}: do not mention anything that happened after this date.')

STYLES = {
    # name: (techniques from docs/prompt_engineering.md, system prompt, user template)
    'P0_control_codes': ('T1', None, 'Outlet: {outlet} | Topic: {topic} | Date: {date} | Headline: {headline}'),
    'P1_instruction': ('T2', None, 'Write a news article as it would appear in {outlet} on {date}, about {topic}.\n\n'
                       + REQUEST),
    'P2_persona_rules': ('T2 T3 T9', 'You are a staff reporter at {outlet}. ' + RULES, REQUEST),
    'P3_few_shot': ('T4', None, 'Here are real {outlet} articles on {topic}:\n\n{examples}\n\n'
                    'Now write a new {topic} article for {outlet}, dated {date}, in the same style.\n\n' + REQUEST),
    'P4_rag_grounded': ('T5 T3 T9', GROUNDED_SYSTEM, 'Sources:\n{sources}\n\nUsing ONLY these sources, write the article. '
                        'Cite facts as [S#]. Write as of {date}.\n\n' + REQUEST),
    'P5_plan_then_write': ('T5 T6 T9', GROUNDED_SYSTEM,
                           'Sources:\n{sources}\n\nFirst list 3-5 key facts from the sources, each with its [S#], under '
                           'the line "FACTS:". Then write the article under the line "ARTICLE:", using only those facts '
                           'and citing them as [S#]. Write as of {date}.\n\n' + REQUEST),
}
GROUNDED = {'P4_rag_grounded', 'P5_plan_then_write'}


def snippet(text, chars=SNIPPET_CHARS):
    t = ' '.join(text.split())
    return t if len(t) <= chars else t[:chars].rsplit(' ', 1)[0] + ' …'


def format_sources(sources):
    """Numbered [S#] list. Each source: its headline, outlet and date, then the start of the article."""
    return '\n'.join(f"[S{i}] {s['headline']} ({s['outlet']}, {s['date']}). {snippet(s['text'])}"
                     for i, s in enumerate(sources, 1))


def format_examples(examples, words=EXAMPLE_WORDS):
    out = []
    for i, e in enumerate(examples, 1):
        w = e['text'].split()
        body = ' '.join(w[:words]) + (' …' if len(w) > words else '')
        out.append(f"Example {i}. Headline: {e['headline']}\n{body}")
    return '\n\n'.join(out)


def build(style, row, sources=(), examples=()):
    """P0 -> the prompt string. P1-P5 -> a list of chat messages."""
    _, system, user = STYLES[style]
    fields = dict(outlet=row['outlet'], topic=row['topic'], date=row['date'], headline=row['headline'],
                  length=LENGTH, sources=format_sources(sources), examples=format_examples(examples))
    if style == 'P0_control_codes':
        return user.format(**fields)
    msgs = [{'role': 'system', 'content': system.format(**fields)}] if system else []
    return msgs + [{'role': 'user', 'content': user.format(**fields)}]


def article_part(text, style):
    """The article itself: P5 writes a fact list first, so keep only what follows 'ARTICLE:'.
    Also drops a leading 'Headline: ...' line if the model wrote one anyway."""
    if style == 'P5_plan_then_write':
        m = re.search(r'ARTICLE:\s*', text, flags=re.I)
        text = text[m.end():] if m else text
    lines = text.strip().split('\n')
    if lines and re.match(r'^\s*(\*\*)?\s*(headline|title)\s*:', lines[0], flags=re.I):
        lines = lines[1:]
    return '\n'.join(lines).strip()


CITE = re.compile(r'\s*\[S(\d+)\]')


def strip_citations(text):
    return CITE.sub('', text)
