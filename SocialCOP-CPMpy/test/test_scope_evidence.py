from copy import deepcopy
from itertools import product

import pytest
from cpmpy.solvers.solver_interface import ExitStatus

from socialcop_web import chat
from socialcop_web import scope_evidence as evidence_module
from socialcop_web.count_input import OPTIONS


QUESTION = 'Höchstens zwei Projekte auf Labor'


def scenario():
    return {'participants': [{'name': p, 'preferences': [5] * 6} for p in ('A', 'B', 'C')],
            'resources': [{'name': f'{platform} KW {week+11}', 'platform': platform,
                           'week_index': week, 'capacity': 1}
                          for platform in ('Labor', 'Prüfstand') for week in range(3)],
            'planning': {'weeks': 3}, 'objective': 'utilitarian', 'custom_constraints': []}


def test_real_witness_respects_baseline_and_distinguishes_scopes():
    payload = scenario()
    original = deepcopy(payload)
    result = evidence_module.scope_evidence(QUESTION, payload)
    assert result['status'] == 'distinguishable'
    slots = {r['name']: r for r in payload['resources']}
    selected = [slots[r['slot']] for r in result['witness']]
    assert len(selected) == len({r['name'] for r in selected}) == 3
    assert {r['project'] for r in result['witness']} == {'A', 'B', 'C'}
    assert sum(r['platform'] == 'Labor' for r in selected) == 3
    assert max(sum(r['platform'] == 'Labor' and r['week_index'] == w for r in selected) for w in range(3)) <= 2
    assert payload == original


@pytest.mark.parametrize('capacity', [0, 1])
@pytest.mark.parametrize('limit', [0, 1, 2, 3])
def test_comparison_matches_independent_exhaustive_oracle(capacity, limit):
    payload = scenario()
    payload['resources'][0]['capacity'] = capacity
    assignments = [s for s in product(range(6), repeat=3)
                   if len(set(s)) == 3 and (capacity != 0 or 0 not in s)]
    # Baseline exclusivity: per-week platform count is at most one.
    distinguishing = [s for s in assignments
                      if (all(sum(v == w for v in s) <= limit for w in range(3)))
                      != (sum(v < 3 for v in s) <= limit)]
    result = evidence_module.scope_evidence(f'Höchstens {limit} Projekte auf Labor', payload)
    assert result['status'] == ('distinguishable' if distinguishing else 'equivalent_in_context')


def test_existing_rule_can_mask_difference_but_never_selects_scope():
    payload = scenario()
    payload['custom_constraints'] = [{'type': 'forbid', 'participant': 'A',
                                      'resources': [r['name'] for r in payload['resources'][:3]], 'minimum': None}]
    response = chat.propose_constraint(QUESTION, payload)
    assert response['status'] == 'needs_clarification'
    assert response['scope_evidence']['status'] == 'equivalent_in_context'
    assert 'rule' not in response
    assert response['options'][:2] == OPTIONS
    assert len(response['options']) == 3  # Explicitly defer without selecting a meaning.


def test_witness_preserves_locks_compatibility_and_custom_rules():
    payload = scenario()
    payload['locks'] = [{'participant': 0, 'resource': 0}]
    payload['participants'][1]['preferences'][1] = 0
    payload['participants'][2]['preferences'][1] = 9
    payload['custom_constraints'] = [{'type': 'minimum_utility', 'participant': 'C',
                                      'resources': [], 'minimum': 7}]
    original = deepcopy(payload)
    result = evidence_module.scope_evidence(QUESTION, payload)
    assert result['status'] == 'distinguishable'
    assert {row['project']: row['slot'] for row in result['witness']} == {
        'A': 'Labor KW 11', 'B': 'Labor KW 13', 'C': 'Labor KW 12'}
    assert payload == original


def test_inconsistent_baseline_is_not_reported_as_equivalence():
    payload = scenario()
    payload['locks'] = [{'participant': 0, 'resource': 0}, {'participant': 1, 'resource': 0}]
    result = evidence_module.scope_evidence(QUESTION, payload)
    assert result['status'] == 'baseline_infeasible'
    assert 'witness' not in result


@pytest.mark.parametrize('statuses', [[ExitStatus.UNKNOWN], [ExitStatus.UNSATISFIABLE, ExitStatus.UNKNOWN]])
def test_incomplete_solver_result_never_claims_equivalence(monkeypatch, statuses):
    answers = iter(statuses)
    monkeypatch.setattr(evidence_module, '_solve', lambda *args: next(answers))
    assert evidence_module.scope_evidence(QUESTION, scenario())['status'] == 'unknown'


def test_solver_failure_keeps_question_open(monkeypatch):
    def fail(*args):
        raise RuntimeError('solver failure')
    monkeypatch.setattr(evidence_module, '_solve', fail)
    result = chat.propose_constraint(QUESTION, scenario())
    assert result['status'] == 'needs_clarification'
    assert result['scope_evidence']['status'] == 'error'
    assert 'rule' not in result


def test_answer_is_explicit_and_does_not_apply_or_modify_model(monkeypatch):
    monkeypatch.setattr('socialcop_web.rule_dialog.urlopen', lambda *a, **k: pytest.fail('Unexpected LLM call'))
    payload = scenario()
    original = deepcopy(payload)
    first = chat.propose_constraint(QUESTION, payload)
    invalid = chat.propose_constraint(QUESTION, payload, [{'question': first['question'], 'answer': 'ja'}])
    assert invalid['status'] == 'needs_clarification'
    for option in OPTIONS:
        proposal = chat.propose_constraint(QUESTION, payload, [{'question': first['question'], 'answer': option}])
        assert proposal['status'] == 'proposal'
        assert proposal['feasible']
        assert proposal['rule']['scope'] == ('weekly' if option == OPTIONS[0] else 'total')
        assert proposal['rule']['type'] == 'intent'
    assert payload == original


def test_proposal_timeout_does_not_claim_infeasibility(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(chat, 'Model', lambda *a: SimpleNamespace(
        solve=lambda **kwargs: False, status=lambda: SimpleNamespace(exitstatus=ExitStatus.UNKNOWN)))
    result = chat.propose_constraint('Insgesamt höchstens zwei Projekte auf Labor', scenario())
    assert result['status'] == 'validation_incomplete'
    assert result['feasible'] is False
    assert result['evidence']['status'] == 'unknown'
    assert 'rule' not in result


def test_missing_week_metadata_does_not_fabricate_comparison():
    payload = scenario()
    del payload['resources'][0]['week_index']
    assert evidence_module.scope_evidence(QUESTION, payload)['status'] == 'unavailable'
