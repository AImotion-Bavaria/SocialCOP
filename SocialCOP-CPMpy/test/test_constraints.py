from copy import deepcopy
import pickle
import io
import json
import pytest
from socialcop_web import chat
from socialcop_web.solver import solve_allocation, build_model


def scenario():
    return {"participants": [{"name": "ADAS", "preferences": [9, 4]},
                             {"name": "DigitalCar", "preferences": [8, 6]}],
            "resources": [{"name": "A KW 11", "capacity": 1},
                          {"name": "A KW 12", "capacity": 1}],
            "planning": {"weeks": 2}, "explain": False}


def rule(kind="forbid", **changes):
    value = {"type": kind, "participant": "ADAS", "resources": ["A KW 11"], "minimum": None}
    value.update(changes)
    return value


@pytest.mark.parametrize("restriction,expected", [
    (rule(), "A KW 12"),
    (rule("require"), "A KW 11"),
    (rule("minimum_utility", resources=[], minimum=8), "A KW 11"),
])
def test_custom_rules_constrain_solver_and_export(restriction, expected):
    payload = dict(scenario(), custom_constraints=[restriction])
    result = solve_allocation(payload)
    assert result["status"] == "optimal"
    assert result["assignments"][0]["resource"] == expected
    assert [r["id"] for r in result["applied_constraints"]] == ["custom:0"]
    model, _, _, _, _ = build_model(payload)
    loaded = pickle.loads(pickle.dumps(model))
    assert loaded.solve()
    assert loaded.objective_value() == result["metrics"]["utilitarian"]


@pytest.mark.parametrize("invalid", [
    rule("python"), rule(participant="unknown"), rule(resources=["missing"]),
    rule(resources=[]), rule("minimum_utility", resources=[], minimum=True),
    rule("minimum_utility", resources=[], minimum=11), dict(rule(), code="print(1)"),
])
def test_rule_language_rejects_invalid_values(invalid):
    with pytest.raises(ValueError):
        build_model(dict(scenario(), custom_constraints=[invalid]))


def test_conflicting_proposal_reports_infeasibility_without_mutation(monkeypatch):
    payload = dict(scenario(), locks=[{"participant": 0, "resource": 0}])
    original = deepcopy(payload)
    monkeypatch.setattr(chat, "decompose", lambda *args: {"parts": [], "structure": None, "clarification": None, "options": []})
    monkeypatch.setattr(chat, "translate_parts", lambda *args, **kwargs: rule())
    result = chat.propose_constraint("ADAS darf A KW 11 nicht erhalten", payload)
    assert result["feasible"] is False
    assert result["evidence"]["status"] == "infeasible"
    assert result["evidence"]["effect"]["status"] == "conflict"
    assert {item["id"] for item in result["evidence"]["conflict"]} == {"custom:0", "lock:0:0"}
    assert payload == original


@pytest.mark.parametrize("existing, expected", [([], "restricts"), ([rule()], "implied")])
def test_proposal_compares_admissible_plans_and_reports_scope(monkeypatch, existing, expected):
    payload = dict(scenario(), custom_constraints=existing)
    monkeypatch.setattr(chat, "decompose", lambda *args: {"parts": [], "structure": None, "clarification": None})
    monkeypatch.setattr(chat, "translate_parts", lambda *args: rule())

    result = chat.propose_constraint("ADAS darf A KW 11 nicht erhalten", payload)

    assert result["feasible"]
    assert result["constraint_scope"]["projects"] == ["ADAS"]
    assert result["constraint_scope"]["slots"] == ["A KW 11"]
    effect = result["evidence"]["effect"]
    assert effect["status"] == expected
    if expected == "restricts":
        assert {"project": "ADAS", "slot": "A KW 11"} in effect["witness"]


def test_accepted_rule_also_applies_to_chat_counterfactual():
    payload = dict(scenario(), custom_constraints=[rule()])
    result = chat.answer_intent(payload, {"action": "counterfactual", "participant": "ADAS", "resource": "A KW 11"})
    assert result["evidence"]["status"] == "infeasible"


@pytest.mark.parametrize("question,expected", [
    ("ADAS darf A in KW 11 nicht erhalten.", rule()),
    ("ADAS muss mindestens Bewertung 7 erhalten.", rule("minimum_utility", resources=[], minimum=7)),
])
def test_rule_extraction_uses_type_specific_schema(monkeypatch, question, expected):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    requests = []

    def respond(request, **kwargs):
        payload = json.loads(request.data)
        requests.append(payload)
        result = {"type": "forbid"} if len(requests) == 1 else expected
        return io.BytesIO(json.dumps({"message": {"content": json.dumps(result)}}).encode())

    monkeypatch.setattr(chat, "urlopen", respond)
    assert chat.parse_intent(question, scenario(), mode="constraint") == expected
    fields = requests[1]["format"]["properties"]
    assert fields["type"]["const"] == expected["type"]
    if expected["type"] == "forbid":
        assert fields["minimum"] == {"type": "null"}
        assert fields["resources"]["items"]["enum"] == ["A KW 11"]
    else:
        assert fields["minimum"] == {"const": 7}
        assert fields["resources"]["maxItems"] == 0


def test_missing_slots_has_user_facing_message():
    with pytest.raises(ValueError, match="Bitte Plattform und Kalenderwoche nennen"):
        build_model(dict(scenario(), custom_constraints=[rule(resources=[])]))
