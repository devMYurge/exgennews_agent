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


# ---- server -------------------------------------------------------------------------------------
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('MODEL_URL', 'http://127.0.0.1:9')  # nothing listens on port 9
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    from app import server
    return TestClient(server.app)


def test_generate_503_when_model_down(client):
    r = client.post('/api/generate', json={'headline': 'Fuel duty rises', 'topic': 'politics', 'outlets': ['nypost.com']})
    assert r.status_code == 503


@pytest.mark.parametrize('body', [
    {'headline': '', 'topic': 'politics', 'outlets': ['nypost.com']},
    {'headline': 'Fuel duty rises', 'topic': 'politics', 'outlets': []},
    {'headline': 'Fuel duty rises', 'topic': 'politics', 'outlets': ['nypost.com', 'mirror.co.uk', 'usatoday.com', 'theguardian.com']},
    {'headline': 'Fuel duty rises', 'topic': 'politics', 'outlets': ['bbc.co.uk']},
    {'headline': 'Fuel duty rises', 'topic': 'cooking', 'outlets': ['nypost.com']},
])
def test_generate_rejects_bad_input(client, body):
    assert client.post('/api/generate', json=body).status_code == 422


def test_analyze_keeps_only_real_quotes(client, monkeypatch):
    from app import server

    async def fake(article, outlet, topic):
        return {'political': True, 'economic': 3, 'social': 15, 'summary': 's',
                'biases': [{'label': 'loaded', 'quote': 'hammer drivers', 'why': 'w'},
                           {'label': 'fake', 'quote': 'not in text', 'why': 'w'}]}
    monkeypatch.setattr(server.claude_bias, 'analyze', fake)
    r = client.post('/api/analyze', json={'article': 'They hammer drivers.', 'outlet': 'nypost.com', 'topic': 'politics'})
    assert r.status_code == 200
    d = r.json()
    assert [b['label'] for b in d['biases']] == ['loaded'] and d['biases'][0]['start'] == 5
    assert d['social'] == 10  # clamped to the compass


def test_analyze_503_without_credentials(client, monkeypatch):
    import anthropic
    from app import claude_bias

    def no_creds(*a, **k):
        raise anthropic.AnthropicError('no credentials')
    monkeypatch.setattr(claude_bias.anthropic, 'AsyncAnthropic', no_creds)
    r = client.post('/api/analyze', json={'article': 'a', 'outlet': 'nypost.com', 'topic': 'politics'})
    assert r.status_code == 503
