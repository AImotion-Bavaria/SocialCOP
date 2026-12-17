from copy import deepcopy
import pytest
from cpmpy.solvers.solver_interface import ExitStatus
from socialcop_web import chat, scope_evidence
from socialcop_web.solver import build_model, solve_allocation
from socialcop_web.adaptation import preview_adaptation
from socialcop_web.intent_rules import GROUP_OPTIONS, DEFER, IntentReviewRequired, resolve_intent
from test_scope_evidence import scenario, QUESTION


def test_deferred_scope_reopens_after_population_change_and_can_be_resolved(monkeypatch):
    monkeypatch.setattr('socialcop_web.rule_dialog.urlopen', lambda *a, **k: pytest.fail('No LLM needed'))
    data = scenario()
    data['participants'] = data['participants'][:2]
    original = deepcopy(data)
    first = chat.propose_constraint(QUESTION, data)
    assert first['scope_evidence']['status'] == 'equivalent_in_context'
    assert first['options'][-1] == DEFER
    proposal = chat.propose_constraint(QUESTION, data, [{'question': first['question'], 'answer': DEFER}])
    assert proposal['feasible']
    assert proposal['rule']['scope'] == 'unresolved'
    assert data == original
    data['custom_constraints'] = [proposal['rule']]
    assert solve_allocation(data)['status'] == 'optimal'
    changed = deepcopy(data)
    changed['participants'].append({'name': 'C', 'preferences': [5] * 6})
    result = solve_allocation(changed)
    assert result['status'] == 'needs_clarification'
    assert result['intent_reviews'][0]['status'] == 'distinguishable'
    assert len(result['intent_reviews'][0]['witness']) == 3
    assert 'assignments' not in result
    assert changed['custom_constraints'][0]['scope'] == 'unresolved'
    with pytest.raises(IntentReviewRequired):
        build_model(changed)  # The same gate protects native export.
    preview = preview_adaptation(data, changed)
    assert not preview['can_apply']
    assert preview['intent_effects'][0]['added'] == ['C']
    for scope in ('weekly', 'total'):
        resolved = deepcopy(changed)
        resolved['custom_constraints'][0]['scope'] = scope
        allocation = solve_allocation(resolved)
        assert allocation['status'] == 'optimal'
        if scope == 'total':
            assert sum(row['resource'].startswith('Labor ') for row in allocation['assignments']) <= 2


@pytest.mark.parametrize('scope,expected', [('dynamic', 'infeasible'), ('snapshot', 'optimal')])
def test_confirmed_group_semantics_survive_membership_changes(scope, expected):
    data = scenario()
    data['participants'][0]['preferences'] = [8] * 6
    data['project_groups'] = [{'name': 'Antrieb', 'projects': ['A']}]
    question = 'Gruppe Antrieb braucht eine Bewertung von mindestens sieben Punkten'
    first = chat.propose_constraint(question, data)
    proposal = chat.propose_constraint(question, data, [{'question': first['question'], 'answer': GROUP_OPTIONS[0 if scope == 'dynamic' else 1]}])
    data['custom_constraints'] = [proposal['rule']]
    assert solve_allocation(data)['status'] == 'optimal'
    changed = deepcopy(data)
    changed['project_groups'][0]['projects'].append('B')
    assert solve_allocation(changed)['status'] == expected
    assert data['project_groups'][0]['projects'] == ['A']
    preview = preview_adaptation(data, changed)
    if scope == 'dynamic':
        assert not preview['can_apply']
        assert preview['intent_effects'][0]['added'] == ['B']
    else:
        assert preview['can_apply']
        assert preview['intent_effects'] == []


def test_removing_masking_rule_reopens_ambiguity():
    data = scenario()
    mask = {'type': 'forbid', 'participant': 'A', 'resources': [r['name'] for r in data['resources'][:3]], 'minimum': None}
    pending = {'type': 'intent', 'kind': 'platform_count', 'platform': 'Labor', 'limit': 2, 'scope': 'unresolved'}
    data['custom_constraints'] = [mask, pending]
    assert solve_allocation(data)['status'] == 'optimal'
    data['custom_constraints'] = [pending]
    assert solve_allocation(data)['status'] == 'needs_clarification'


def test_timeout_does_not_turn_into_equivalence(monkeypatch):
    data = scenario()
    data['custom_constraints'] = [{'type': 'intent', 'kind': 'platform_count', 'platform': 'Labor', 'limit': 2, 'scope': 'unresolved'}]
    monkeypatch.setattr(scope_evidence, '_solve', lambda *args: ExitStatus.UNKNOWN)
    result = solve_allocation(data)
    assert result['status'] == 'needs_clarification'
    assert result['intent_reviews'][0]['status'] == 'unknown'
    assert 'assignments' not in result


def test_unresolved_rules_do_not_mask_each_other():
    data = scenario()
    pending = {'type': 'intent', 'kind': 'platform_count', 'platform': 'Labor', 'limit': 2, 'scope': 'unresolved'}
    data['custom_constraints'] = [deepcopy(pending), deepcopy(pending)]
    reviews = solve_allocation(data)['intent_reviews']
    assert len(reviews) == 2
    assert all(review['status'] == 'distinguishable' for review in reviews)


@pytest.mark.parametrize('change', [lambda r: r.update(value=True), lambda r: r.update(scope='guess'), lambda r: r.update(projects=['Missing']), lambda r: r.update(extra='field')])
def test_invalid_intents_rejected(change):
    rule = {'type': 'intent', 'kind': 'group_utility', 'scope': 'snapshot', 'group': 'Antrieb', 'projects': ['A'], 'op': 'ge', 'value': 7}
    change(rule)
    with pytest.raises(ValueError):
        resolve_intent(rule, scenario())


def test_dynamic_group_removal_requires_explicit_rule_change():
    data = scenario()
    data['custom_constraints'] = [{'type': 'intent', 'kind': 'group_utility', 'scope': 'dynamic', 'group': 'Antrieb', 'projects': ['A'], 'op': 'ge', 'value': 7}]
    with pytest.raises(ValueError, match='fehlt'):
        build_model(data)
