import copy
import io
import json
import shutil
import uuid
from pathlib import Path

import pytest
from socialcop_web import brain
from socialcop_web.source_revision import review_revision
from socialcop_web import source_revision
from socialcop_web.server import SocialCOPHandler
from socialcop_web.revision_store import create_review, check_review, get_review


@pytest.fixture
def refs(monkeypatch):
    path = Path(__file__).resolve().parent.parent / ('review-test-' + uuid.uuid4().hex)
    monkeypatch.setenv('SOCIALCOP_BRAIN_PATH', str(path))
    a = brain.capture('Old', 'A must use X.')['source']
    b = brain.capture('New', 'A must use Y.')['source']
    yield ({'source': a, 'excerpt': 'A must use X.'}, {'source': b, 'excerpt': 'A must use Y.'})
    if path.exists():
        shutil.rmtree(path)


def assigned(resource):
    return {'op': 'assigned', 'project': 'A', 'resources': [resource]}


def scenario(preferences=(5, 5)):
    return {'participants': [{'name': 'A', 'preferences': list(preferences)}],
            'resources': [{'name': 'X', 'capacity': 1}, {'name': 'Y', 'capacity': 1}],
            'custom_constraints': [{'type': 'expression', 'expression': assigned('X')}]}


def test_revision_witness_excludes_old_rule_and_never_mutates(refs):
    data = scenario()
    original = copy.deepcopy(data)
    result = review_revision(data, 0, assigned('Y'), *refs)
    assert result['status'] == 'distinguishable'
    assert result['old_allows'] != result['new_allows']
    assert result['witness'][0]['resource'] in ('X', 'Y')
    assert result['adopted'] is False and data == original


def test_equivalence_is_rechecked_in_current_context(refs):
    data = scenario((5, 0))
    proposed = {'op': 'assigned', 'project': 'A', 'resources': ['X', 'Y']}
    assert review_revision(data, 0, proposed, *refs)['status'] == 'equivalent_in_context'
    data['participants'][0]['preferences'] = [5, 5]
    assert review_revision(data, 0, proposed, *refs)['status'] == 'distinguishable'
    data['participants'][0]['preferences'] = [0, 0]
    assert review_revision(data, 0, assigned('Y'), *refs)['status'] == 'base_infeasible'


def test_invalid_source_excerpt_and_candidate_rejected(refs):
    with pytest.raises(ValueError):
        review_revision(scenario(), 0, assigned('Y'), {'source': refs[0]['source'], 'excerpt': 'fabricated'}, refs[1])
    with pytest.raises(ValueError):
        review_revision(scenario(), 0, assigned('unknown'), *refs)


def test_solver_timeout_is_unknown(refs, monkeypatch):
    times = iter([1.0, 2.0])
    monkeypatch.setattr(source_revision.time, 'monotonic', lambda: next(times))
    assert review_revision(scenario(), 0, assigned('Y'), *refs, timeout=0.5)['status'] == 'unknown'


def test_source_corruption_is_rejected(refs):
    path = brain.root() / 'sources' / (refs[0]['source'] + '.json')
    path.write_text('{"title":"Old","text":"A must use X. altered"}', encoding='utf-8')
    with pytest.raises(ValueError, match='Kennung'):
        review_revision(scenario(), 0, assigned('Y'), *refs)


def test_review_endpoint(refs):
    body = json.dumps({'scenario': scenario(), 'rule_index': 0,
                       'proposed_expression': assigned('Y'),
                       'old_source': refs[0], 'new_source': refs[1]}).encode()
    handler = SocialCOPHandler.__new__(SocialCOPHandler)
    handler.path = '/api/brain/review-revision'
    handler.headers = {'Content-Length': str(len(body))}
    handler.rfile = io.BytesIO(body)
    sent = []
    handler._send = lambda *args: sent.append(args)
    handler.do_POST()
    assert sent[0][0] == 200
    assert json.loads(sent[0][1])['status'] == 'distinguishable'


def test_persistent_review_rechecks_and_handles_reordered_or_missing_rule(refs):
    data = scenario((5, 0))
    proposed = {'op': 'assigned', 'project': 'A', 'resources': ['X', 'Y']}
    record = create_review(data, 0, proposed, *refs)
    identifier = record['id']
    assert get_review(identifier)['status'] == 'pending'
    first = check_review(identifier, data)
    assert first['last_check']['result']['status'] == 'equivalent_in_context'
    data['participants'][0]['preferences'] = [5, 5]
    second = check_review(identifier, data)
    assert second['last_check']['result']['status'] == 'distinguishable'
    assert first['last_check']['scenario_hash'] != second['last_check']['scenario_hash']
    data['custom_constraints'].append(copy.deepcopy(data['custom_constraints'][0]))
    third = check_review(identifier, data)
    assert third['last_check']['result']['status'] == 'rule_missing_or_ambiguous'
    assert third['status'] == 'pending'
