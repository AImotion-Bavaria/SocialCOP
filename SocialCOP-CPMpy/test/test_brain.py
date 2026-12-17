import io
import json
import shutil
import uuid
from pathlib import Path

import pytest
from socialcop_web import brain
from socialcop_web.server import SocialCOPHandler


@pytest.fixture
def vault(monkeypatch):
    path = Path(__file__).resolve().parent.parent / ('brain-test-' + uuid.uuid4().hex)
    monkeypatch.setenv('SOCIALCOP_BRAIN_PATH', str(path))
    yield path
    if path.exists():
        shutil.rmtree(path)


def test_capture_sync_and_retrieve(vault, monkeypatch):
    seen = []
    def fake_llm(prompt, data):
        seen.append(data)
        return {'title': data['source']['title'], 'summary': 'Pruefstand ist ein Testplatz.',
                'body': 'Ein Pruefstand ist eine Testplattform.', 'related': [p['id'] for p in data['existing_pages']]}
    monkeypatch.setattr(brain, '_llm', fake_llm)
    first = brain.capture('Quelle 1', 'Ein Pruefstand ist ein Testplatz.')
    raw = (vault / 'sources' / (first['source'] + '.json')).read_bytes()
    assert brain.capture('Quelle 1', 'Ein Pruefstand ist ein Testplatz.') == first
    assert brain.sync()['processed'] == [first['source']]
    second = brain.capture('Quelle 2', 'Pruefstaende dienen Tests.')
    assert brain.sync()['processed'] == [second['source']]
    assert (vault / 'sources' / (first['source'] + '.json')).read_bytes() == raw
    assert first['source'] in seen[1]['existing_pages'][0]['id']
    assert '[[' + second['source'] + ']]' in (vault / 'wiki' / (first['source'] + '.md')).read_text(encoding='utf-8')
    assert 'Testplattform' in brain.context('Pruefstand')
    assert brain.lint()['issues'] == []
    assert brain.sync()['processed'] == []


def test_failed_sync_preserves_pending_source(vault, monkeypatch):
    source = brain.capture('Notiz', 'Ein Inhalt.')['source']
    monkeypatch.setattr(brain, '_llm', lambda *args: {'invalid': True})
    with pytest.raises(ValueError):
        brain.sync()
    assert brain.status()['pending'] == [source]
    assert json.loads((vault / 'sources' / (source + '.json')).read_text(encoding='utf-8'))['text'] == 'Ein Inhalt.'


def test_markdown_import_preserves_source_and_resolves_links_without_ollama(vault, monkeypatch):
    monkeypatch.setattr(brain, '_llm', lambda *args: pytest.fail('Import must not require Ollama'))
    text = '# DigitalCar Übergabe\n\nDigitalCar benötigt eine Übergabe. Siehe [[Abnahme]] und [Checkliste](abnahme.md).'
    first = brain.import_markdown('uebergabe.md', text)

    assert brain.import_markdown('uebergabe.md', text) == first
    assert brain.document_links(brain.documents())[first['source']] == []
    second = brain.import_markdown('abnahme.md', '# Abnahme\n\nSiehe [Übergabe](./uebergabe.md).')
    state = brain.status()

    assert state['document_links'][first['source']] == [second['source']]
    assert state['document_links'][second['source']] == [first['source']]
    assert state['pending'] == []
    assert any(item['id'] == first['source'] for item in brain.relevant_documents('DigitalCar Übergabe', state['documents']))
    assert json.loads((vault / 'sources' / (first['source'] + '.json')).read_text(encoding='utf-8'))['text'] == text
    assert first['source'] in (vault / 'index.md').read_text(encoding='utf-8')
    assert brain.lint()['issues'] == []


def test_markdown_import_rejects_directory_paths(vault):
    with pytest.raises(ValueError, match='Dateinamen'):
        brain.import_markdown('../planung.md', '# Planung')
    assert not vault.exists()


def test_imported_document_is_linked_in_live_graph_and_rule_context(vault):
    def post(path, payload):
        body = json.dumps(payload).encode('utf-8')
        handler = SocialCOPHandler.__new__(SocialCOPHandler)
        handler.path = path
        handler.headers = {'Content-Length': str(len(body))}
        handler.rfile = io.BytesIO(body)
        sent = []
        handler._send = lambda *args: sent.append(args)
        handler.do_POST()
        assert sent[0][0] == 200
        return json.loads(sent[0][1])

    doc = post('/api/brain/import-markdown', {
        'filename': 'alpha.md', 'text': '# Alpha Übergabe\n\nAlpha braucht eine Übergabe.',
    })
    scenario = {
        'participants': [{'name': 'Alpha', 'preferences': [9]}],
        'resources': [{'name': 'Labor KW 12', 'platform': 'Labor', 'week_index': 0, 'capacity': 1}],
        'minimum_utility': 8,
        'locks': [{'participant': 0, 'resource': 0}],
    }
    graph = post('/api/brain/graph', scenario)
    assert [['document', doc['source']], ['project', 'Alpha'], 'Erwähnt'] in graph['edges']
    assert [rule['id'] for rule in graph['constraints']['soft']] == ['lock:0:0']
    assert [rule['id'] for rule in graph['constraints']['fair']] == ['minimum-utility']
    assert {rule['id'] for rule in graph['constraints']['hard']} == {'assignment:0', 'capacity:0'}
    assert [['fair', 'minimum-utility'], ['project', 'Alpha'], 'Gilt für'] in graph['edges']
    assert any(node['key'] == ['fair', 'minimum-utility'] for node in graph['nodes'])
    assert any(node['key'] == ['hard', 'capacity'] for node in graph['nodes'])
    proposal = post('/api/constraints/propose', {
        'question': 'Alpha muss Labor KW 12 erhalten', 'scenario': scenario,
    })
    assert proposal['feasible']
    assert proposal['documentation'][0]['id'] == doc['source']
    assert 'Alpha braucht eine Übergabe.' in proposal['documentation'][0]['excerpt']
    assert 'custom_constraints' not in scenario
