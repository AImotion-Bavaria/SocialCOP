import json
import uuid
from pathlib import Path
import pytest
from socialcop_web import domain_knowledge, flexible_input


def test_persistent_knowledge_and_validation(monkeypatch):
    path = Path(__file__).resolve().parent.parent / f'knowledge-test-{uuid.uuid4().hex}.json'
    monkeypatch.setenv('SOCIALCOP_KNOWLEDGE_PATH', str(path))
    assert domain_knowledge.read_knowledge() == {'text': ''}
    domain_knowledge.write_knowledge({'text': 'Prüfstand bedeutet Testplattform.'})
    assert domain_knowledge.read_knowledge()['text'] == 'Prüfstand bedeutet Testplattform.'
    with pytest.raises(ValueError):
        domain_knowledge.write_knowledge({'text': 'x' * 12001})
    assert json.loads(path.read_text(encoding='utf-8'))['text'].startswith('Prüfstand')
    domain_knowledge.write_knowledge({'text': ''})
    assert domain_knowledge.read_knowledge() == {'text': ''}
    path.unlink()


def test_knowledge_is_in_catalog():
    catalog = flexible_input.model_catalog({'participants': [], 'resources': [], 'domain_knowledge': 'Fachbegriff'})
    assert catalog['domain_knowledge'] == 'Fachbegriff'
