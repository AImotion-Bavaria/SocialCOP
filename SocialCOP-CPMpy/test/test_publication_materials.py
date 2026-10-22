import csv
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from socialcop_web import benchmark, flexible_input, rule_dialog


def module(name):
    spec = spec_from_file_location(name, Path(__file__).parents[1] / 'evaluation' / f'{name}.py')
    loaded = module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_candidate_shapes_and_review_gate():
    cases = module('build_candidate').build_cases()
    assert len(cases) == len({c['id'] for c in cases}) == 18
    assert {len(c['scenario']['participants']) for c in cases} == {3, 4}
    assert {len(c['scenario']['resources']) for c in cases} == {4, 9}
    for c in cases:
        assert c['review_status'] == 'unreviewed_synthetic'
        if c['allowed_assignments'] is not None:
            assert c['allowed_assignments']
            assert len(c['allowed_assignments']) < len(c['scenario']['resources']) ** len(c['scenario']['participants'])
    root = Path(__file__).parents[1] / 'evaluation' / 'candidate-v2'
    with pytest.raises(ValueError, match='reviewer ID'):
        module('publication_tools').check_reviews(root / 'tasks.jsonl', [root / 'reviewer-a.csv', root / 'reviewer-b.csv'])


def test_schedule_balances_conditions_and_blocks():
    rows = list(module('publication_tools').study_schedule(18))
    assert len(rows) == 162
    for person in {r[0] for r in rows}:
        subset = [r for r in rows if r[0] == person]
        assert len({r[3] for r in subset}) == 9
        for method in ('structured', 'decomposed', 'dialogue'):
            assert sum(r[2] == method for r in subset) == 3
    for method in ('structured', 'decomposed', 'dialogue'):
        for block in 'ABC':
            assert sum(r[2] == method and r[3].startswith(block) for r in rows) == 18


def test_dialogue_ablation_disables_both_shortcut_stages(monkeypatch):
    seen = []
    def decompose(question, scenario, history, *, deterministic):
        seen.append(deterministic)
        return {'clarification': 'Scope?' if not history else None}
    def translate(plan, scenario, *, profile):
        seen.append(profile)
        return {'type': 'expression'}
    monkeypatch.setattr(rule_dialog, 'decompose', decompose)
    monkeypatch.setattr(rule_dialog, 'translate_parts', translate)
    result = benchmark.translate({'question': 'q', 'scenario': {}, 'scripted_answer': 'total'}, 'dialogue_no_shortcuts', [])
    assert result == {'type': 'expression'}
    assert seen == [False, False, 'structured_no_shortcuts']


def test_structured_ablation_retains_schema_and_examples(monkeypatch):
    import io
    scenario = module('build_candidate').build_cases()[0]['scenario']
    monkeypatch.setattr(flexible_input, 'configuration', lambda: {'provider': 'ollama', 'model': 'test', 'base_url': 'http://localhost'})
    requests = []
    def respond(request, **kwargs):
        requests.append(json.loads(request.data))
        return io.BytesIO(json.dumps({'message': {'content': json.dumps({'expression': None, 'clarification': 'Test question'})}}).encode())
    monkeypatch.setattr(flexible_input, 'urlopen', respond)
    with pytest.raises(flexible_input.ClarificationRequired):
        flexible_input.parse_expression('Spektrum muss vor Transit stattfinden', scenario, profile='structured_no_shortcuts')
    assert len(requests) == 1
    assert isinstance(requests[0]['format'], dict)
    assert len(requests[0]['messages']) > 2


def test_study_client_records_abandonment_without_fake_score(monkeypatch):
    import sys
    import uuid
    trial = module('study_trial')
    tasks = Path(__file__).parents[1] / 'evaluation' / 'study-pilot-v1' / 'tasks.jsonl'
    output = tasks.parent / f'test-{uuid.uuid4().hex}.jsonl'
    monkeypatch.setattr(sys, 'argv', ['trial', '--tasks', str(tasks), '--task', 'A1', '--participant', 'TEST',
                                    '--condition', 'dialogue', '--output', str(output)])
    answers = iter(['', '3', '2'])
    monkeypatch.setattr('builtins.input', lambda prompt: next(answers))
    try:
        trial.main()
        records = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
    finally:
        output.unlink(missing_ok=True)
    assert len(records) == 2
    assert records[-1]['rule'] is None
    assert records[-1]['semantic_correct'] is False
    assert records[-1]['calls'] == []
