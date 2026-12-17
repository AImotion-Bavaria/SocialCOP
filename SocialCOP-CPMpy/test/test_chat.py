from copy import deepcopy
import pytest
from cpmpy import Model
from socialcop_web import chat
from socialcop_web.solver import build_model, ConstraintGroup, _constraints


def scenario():
    return {"participants": [{"name": "ADAS", "preferences": [8, 8]},
                             {"name": "DigitalCar", "preferences": [8, 8]}],
            "resources": [{"name": "A KW 11", "capacity": 2},
                          {"name": "A KW 12", "capacity": 2}],
            "planning": {"weeks": 2}, "objective": "utilitarian"}


def intent():
    return {"action": "counterfactual", "participant": "ADAS", "resource": "A KW 12"}


def test_counterfactual_is_solved_without_changing_plan():
    payload = scenario()
    original = deepcopy(payload)
    result = chat.answer_intent(payload, intent())
    assert result["evidence"]["status"] == "optimal"
    assert result["evidence"]["objective_change"] == 0
    assert "bereits zugeordnet" in result['answer'] if result['evidence'].get('already_assigned') else 'gleich gut' in result['answer']
    assert payload == original


def test_impossible_wish_has_verified_mus_and_mcs():
    payload = scenario()
    payload["locks"] = [{"participant": 1, "resource": 1}]
    result = chat.answer_intent(payload, intent())
    assert result["evidence"]["status"] == "infeasible"
    _, assigned, _, _, groups = build_model(payload)
    groups += [ConstraintGroup("chat-wish", "wish", (assigned[0, 1] == 1,))]
    ids = {item["id"] for item in result["evidence"]["conflict"]}
    core = [g for g in groups if g.key in ids]
    assert not Model(_constraints(core)).solve()
    for group in core:
        assert Model(_constraints([g for g in core if g is not group])).solve()
    removed = {item["id"] for item in result["evidence"]["correction_set"]}
    assert Model(_constraints([g for g in groups if g.key not in removed])).solve()
    for restored in removed:
        assert not Model(_constraints([g for g in groups if g.key not in removed or g.key == restored])).solve()


def test_unknown_resource_is_rejected():
    with pytest.raises(ValueError, match="nicht eindeutig"):
        chat.answer_intent(scenario(), dict(intent(), resource="invented"))


def test_no_conflict_when_model_is_feasible():
    result = chat.answer_intent(scenario(), {"action": "conflict", "participant": None, "resource": None})
    assert "keine MUS/MCS" in result["answer"]


def test_chat_does_not_use_client_explanation(monkeypatch):
    monkeypatch.setattr(chat, "parse_intent", lambda *args: intent())
    payload = scenario()
    payload["context"] = {"answer": "INVENTED"}
    result = chat.chat("Was waere wenn?", payload)
    assert "INVENTED" not in result["answer"]


def test_digitalcar_cannot_displace_adas_from_only_compatible_platform():
    payload = {'participants': [
        {'name': 'DigitalCar', 'preferences': [10, 9, 8]},
        {'name': 'Battery Validation', 'preferences': [7, 10, 9]},
        {'name': 'ADAS Integration', 'preferences': [9, 0, 0]}],
        'resources': [{'name': name, 'capacity': 1} for name in ('A KW 09', 'P1 KW 09', 'P2 KW 09')],
        'planning': {'weeks': 1}, 'objective': 'utilitarian'}
    result = chat.answer_intent(payload, {'action': 'counterfactual', 'participant': 'DigitalCar', 'resource': 'A KW 09'})
    assert result['evidence']['status'] == 'infeasible'
    assert 'ADAS Integration' in result['answer']
    assert any(r['id'].startswith('compatibility:2:') for r in result['evidence']['conflict'])


def test_feasible_counterfactual_exposes_actual_compatibility_assumptions():
    payload = scenario()
    reference = [{'participant': 'ADAS', 'resource': 'A KW 11'}, {'participant': 'DigitalCar', 'resource': 'A KW 12'}]
    result = chat.answer_intent(payload, intent(), reference)
    rows = result['evidence']['assignment_evidence']
    assert len(rows) == 2
    assert all(row['utility'] == 8 for row in rows)
    assert {row['participant'] for row in rows} == {'ADAS', 'DigitalCar'}


def test_already_displayed_assignment_does_not_report_irrelevant_tie_changes():
    payload = {'participants': [{'name': name, 'preferences': [5]*3} for name in ('Projekt 4', 'B', 'C')],
               'resources': [{'name': name, 'capacity': 1} for name in ('A', 'X', 'Y')],
               'objective': 'utilitarian'}
    reference = [{'participant': name, 'resource': resource} for name, resource in zip(('Projekt 4', 'B', 'C'), ('A', 'X', 'Y'))]
    result = chat.answer_intent(payload, {'action': 'counterfactual', 'participant': 'Projekt 4', 'resource': 'A'}, reference)
    assert result['evidence']['already_assigned']
    assert result['evidence']['reassignments'] == []
    assert result['evidence']['comparison_basis'] == 'displayed_plan'
    assert 'bereits zugeordnet' in result['answer']


def test_counterfactual_changes_are_relative_to_displayed_plan_with_minimal_tie_changes():
    payload = {'participants': [{'name': name, 'preferences': [5]*3} for name in ('A', 'B', 'C')],
               'resources': [{'name': name, 'capacity': 1} for name in ('X', 'Y', 'Z')],
               'objective': 'utilitarian'}
    reference = [{'participant': name, 'resource': resource} for name, resource in zip(('A', 'B', 'C'), ('X', 'Y', 'Z'))]
    result = chat.answer_intent(payload, {'action': 'counterfactual', 'participant': 'A', 'resource': 'Y'}, reference)
    changes = result['evidence']['reassignments']
    assert len(changes) == 2
    assert {'participant': 'A', 'from': 'X', 'to': 'Y'} in changes
    assert {'participant': 'B', 'from': 'Y', 'to': 'X'} in changes
    assert result['evidence']['current_resources'] == ['X']
    assert result['evidence']['objective_change'] == 0
    assert reference[0]['resource'] == 'X'


def test_infeasible_or_incomplete_displayed_plan_is_rejected():
    payload = scenario()
    with pytest.raises(ValueError, match='unvollstaendig'):
        chat.answer_intent(payload, intent(), [])
    invalid = [{'participant': 'ADAS', 'resource': 'A KW 11'}, {'participant': 'DigitalCar', 'resource': 'A KW 11'}]
    with pytest.raises(ValueError, match='erfuellt'):
        chat.answer_intent(payload, intent(), invalid)


def test_summary_keeps_displayed_tied_assignment():
    payload = scenario()
    reference = [{'participant': 'ADAS', 'resource': 'A KW 11'}, {'participant': 'DigitalCar', 'resource': 'A KW 12'}]
    result = chat.answer_intent(payload, {'action': 'summary', 'participant': None, 'resource': None}, reference)
    assert [(r['participant'], r['resource']) for r in result['evidence']['assignments']] == [(r['participant'], r['resource']) for r in reference]


@pytest.mark.parametrize('question', ['Warum Projekt 4 nur Zufriedenheit 5?', 'watum Projekt 4 nur Zufriedenheit 5?'])
def test_rating_question_never_invents_a_counterfactual_resource(monkeypatch, question):
    payload = {'participants': [{'name': 'Projekt 4', 'preferences': [5, 5]},
                                {'name': 'Projekt 40', 'preferences': [5, 5]}],
               'resources': [{'name': 'A', 'capacity': 1}, {'name': 'B', 'capacity': 1}]}
    monkeypatch.setattr(chat, 'configuration', lambda: pytest.fail('Explicit rating question needs no LLM guess'))
    assert chat.parse_intent(question, payload) == {'action': 'utility_explanation', 'participant': 'Projekt 4', 'resource': None}


def utility_case(first, second):
    payload = {'participants': [{'name': 'Projekt 4', 'preferences': first},
                                {'name': 'ADAS', 'preferences': second}],
               'resources': [{'name': 'A', 'capacity': 1}, {'name': 'B', 'capacity': 1}],
               'objective': 'utilitarian'}
    reference = [{'participant': 'Projekt 4', 'resource': 'B'}, {'participant': 'ADAS', 'resource': 'A'}]
    request = {'action': 'utility_explanation', 'participant': 'Projekt 4', 'resource': None}
    return chat.answer_intent(payload, request, reference)


def test_utility_explanation_says_when_five_is_the_highest_entered_rating():
    result = utility_case([5, 5], [5, 5])
    analysis = result['evidence']['utility_analyses'][0]
    assert analysis['reason'] == 'no_higher_rating'
    assert analysis['highest_feasible_utility'] == 5
    assert 'dieselbe' in result['answer'] or 'derselben' in result['answer']
    assert 'alternative_resource' not in analysis


def test_utility_explanation_separates_improvement_from_feasibility():
    result = utility_case([8, 5], [10, 0])
    analysis = result['evidence']['utility_analyses'][0]
    assert analysis['reason'] == 'higher_rating_infeasible'
    assert analysis['highest_feasible_utility'] == 5
    assert any('ADAS' in row['description'] for row in analysis['conflict'])


def test_utility_explanation_quantifies_cost_of_genuinely_better_assignment():
    result = utility_case([8, 5], [10, 1])
    analysis = result['evidence']['utility_analyses'][0]
    assert analysis['alternative_utility'] == 8
    assert analysis['alternative']['objective_change'] == -6
    assert 'verschlechtert' in result['answer']


def test_utility_explanation_does_not_claim_lower_rating_is_necessary_in_tie():
    result = utility_case([8, 5], [10, 7])
    analysis = result['evidence']['utility_analyses'][0]
    assert analysis['alternative_utility'] == 8
    assert analysis['alternative']['objective_change'] == 0
    assert 'nicht zwingend' in result['answer']
