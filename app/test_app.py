import json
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
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)  # never call the real judge from tests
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
    monkeypatch.setattr(server.bias, 'analyze', fake)
    r = client.post('/api/analyze', json={'article': 'They hammer drivers.', 'outlet': 'nypost.com', 'topic': 'politics'})
    assert r.status_code == 200
    d = r.json()
    assert [b['label'] for b in d['biases']] == ['loaded'] and d['biases'][0]['start'] == 5
    assert d['social'] == 10  # clamped to the compass


def test_analyze_503_without_credentials(client, monkeypatch):
    monkeypatch.delenv('ANTHROPIC_API_KEY')
    monkeypatch.delenv('ANTHROPIC_AUTH_TOKEN', raising=False)
    monkeypatch.setenv('ANTHROPIC_PROFILE', 'none-such')  # no `ant auth login` profile either
    r = client.post('/api/analyze', json={'article': 'a', 'outlet': 'nypost.com', 'topic': 'politics'})
    assert r.status_code == 503


def test_gemini_error_becomes_503(client, monkeypatch):
    import httpx
    from app import bias
    monkeypatch.setenv('GEMINI_API_KEY', 'test')
    fake = httpx.MockTransport(lambda req: httpx.Response(400, json={'error': {'message': 'API key not valid'}}))
    real = httpx.AsyncClient
    monkeypatch.setattr(bias.httpx, 'AsyncClient', lambda **k: real(transport=fake, **k))
    r = client.post('/api/analyze', json={'article': 'a', 'outlet': 'nypost.com', 'topic': 'politics'})
    assert r.status_code == 503 and 'API key not valid' in r.json()['detail']


def test_history_saves_and_lists_newest_first(client, monkeypatch, tmp_path):
    from app import server
    monkeypatch.setattr(server, 'HISTORY', tmp_path / 'history')
    for h in ('First story', 'Second story'):
        r = client.post('/api/history', json={'headline': h, 'topic': 'politics',
                                              'articles': [{'outlet': 'nypost.com', 'text': 'x'}]})
        assert r.status_code == 200
    got = client.get('/api/history').json()
    assert [s['headline'] for s in got] == ['Second story', 'First story'] and 'saved' in got[0]
    assert client.post('/api/history', json={'headline': 'x', 'topic': 'nope', 'articles': [{}]}).status_code == 422


def test_gemini_falls_through_busy_models(client, monkeypatch):
    import httpx
    from app import bias
    monkeypatch.setenv('GEMINI_API_KEY', 'test')
    monkeypatch.setattr(bias, 'GEMINI_MODELS', ['busy', 'ok'])
    good = {'political': False, 'economic': 0, 'social': 0, 'summary': 's', 'biases': []}

    def reply(req):
        if '/busy:' in req.url.path:
            return httpx.Response(429, json={'error': {'message': 'quota'}})
        return httpx.Response(200, json={'candidates': [{'content': {'parts': [{'text': json.dumps(good)}]}}]})
    real = httpx.AsyncClient
    monkeypatch.setattr(bias.httpx, 'AsyncClient', lambda **k: real(transport=httpx.MockTransport(reply), **k))
    r = client.post('/api/analyze', json={'article': 'a', 'outlet': 'nypost.com', 'topic': 'politics'})
    assert r.status_code == 200 and r.json()['judge'] == 'ok'
