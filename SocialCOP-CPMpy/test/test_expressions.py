import io
import json
import pickle
from itertools import product

import pytest
from cpmpy import Model, boolvar

from socialcop_web.expressions import compile_expression
from socialcop_web.constraints import validate_rule
from socialcop_web import flexible_input, chat
from socialcop_web.solver import solve_allocation, build_model


def scenario():
    return {"participants": [{"name": "A", "preferences": [9, 4, 8, 3]},
                             {"name": "B", "preferences": [7, 6, 5, 8]}],
            "resources": [{"name": "X11", "week_index": 0, "capacity": 1},
                          {"name": "X12", "week_index": 1, "capacity": 1},
                          {"name": "Y11", "week_index": 0, "capacity": 1},
                          {"name": "Y12", "week_index": 1, "capacity": 1}],
            "planning": {"weeks": 2}, "explain": False}


def assigned(project, *resources):
    return {"op": "assigned", "project": project, "resources": list(resources)}


def number(value):
    return {"op": "int", "value": value}


def compare(op, left, right):
    return {"op": op, "left": left, "right": right}


@pytest.mark.parametrize("expression,expected", [
    ({"op": "implies", "if": assigned("A", "X12"), "then":
      compare("lt", {"op": "week", "project": "B"}, {"op": "week", "project": "A"})},
     lambda a, b: a != 1 or b % 2 < a % 2),
    ({"op": "and", "args": [assigned("A", "X11", "X12"), {"op": "not", "arg": assigned("B", "X12")}]},
     lambda a, b: a in (0, 1) and b != 1),
    ({"op": "or", "args": [assigned("A", "X11"), assigned("B", "Y12")]},
     lambda a, b: a == 0 or b == 3),
    (compare("le", {"op": "count", "projects": ["A", "B"], "resources": ["X11", "X12"]}, number(1)),
     lambda a, b: int(a < 2) + int(b < 2) <= 1),
    (compare("ge", {"op": "sum", "args": [{"op": "utility", "project": "A"}, {"op": "utility", "project": "B"}]}, number(14)),
     lambda a, b: [9, 4, 8, 3][a] + [7, 6, 5, 8][b] >= 14),
    ({"op": "forall", "projects": ["A", "B"], "body": compare("ge", {"op": "utility", "project": "$project"}, number(7))},
     lambda a, b: [9, 4, 8, 3][a] >= 7 and [7, 6, 5, 8][b] >= 7),
    ({"op": "exists", "projects": ["A", "B"], "body": assigned("$project", "Y11", "Y12")},
     lambda a, b: a >= 2 or b >= 2),
    ({"op": "not", "arg": compare("eq", number(1), number(1))}, lambda a, b: False),
    ({"op": "implies", "if": compare("ne", number(1), number(1)), "then": assigned("A", "X11")}, lambda a, b: True),
])
def test_expression_semantics_for_every_assignment(expression, expected):
    data = scenario()
    for a, b in product(range(4), repeat=2):
        variables = boolvar(shape=(2, 4))
        constraint, description = compile_expression(expression, data, variables)
        fixes = [variables[i, j] == (j == slot) for i, slot in enumerate((a, b)) for j in range(4)]
        assert bool(Model(fixes + [constraint]).solve()) == expected(a, b)
        assert description


@pytest.mark.parametrize("expression", [
    {"op": "python", "code": "print(1)"},
    {"op": "int", "value": True},
    assigned("unknown", "X11"), assigned("A", "missing"),
    assigned("$project", "X11"),
    {"op": "and", "args": [number(1)]},
    compare("lt", assigned("A", "X11"), number(1)),
    {"op": "not", "arg": assigned("A", "X11"), "code": "ignored"},
    {"op": "forall", "projects": [], "body": assigned("$project", "X11")},
])
def test_invalid_expressions_are_rejected(expression):
    with pytest.raises(ValueError):
        validate_rule({"type": "expression", "expression": expression}, scenario())


def test_depth_is_bounded():
    expression = assigned("A", "X11")
    for _ in range(12):
        expression = {"op": "not", "arg": expression}
    with pytest.raises(ValueError, match="komplex"):
        compile_expression(expression, scenario())


def test_temporal_comparison_requires_model_metadata():
    data = scenario()
    del data["resources"][0]["week_index"]
    with pytest.raises(ValueError, match="Wochenindizes"):
        compile_expression(compare("lt", {"op": "week", "project": "A"}, number(1)), data)


def test_rule_survives_model_export_and_blocks_conflicting_drag():
    data = scenario()
    data["custom_constraints"] = [{"type": "expression", "expression": {"op": "not", "arg": assigned("A", "X11")}}]
    result = solve_allocation(data)
    assert result["assignments"][0]["resource"] != "X11"
    model, _, _, _, _ = build_model(data)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.solve()
    assert restored.objective_value() == result["metrics"]["utilitarian"]
    data["locks"] = [{"participant": 0, "resource": 0}]
    assert solve_allocation(data)["status"] == "infeasible"


def test_llm_is_given_catalog_and_returns_validated_tree(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    expression = assigned("A", "X12")
    data = scenario()
    data["custom_constraints"] = [
        {"type": "expression", "expression": assigned("A", "X11")},
        {"type": "expression", "expression": assigned("B", "X11")},
    ]
    def respond(request, **kwargs):
        body = json.loads(request.data)
        catalog = json.loads(body["messages"][-1]["content"])["catalog"]
        assert catalog["slots"][1]["week_index"] == 1
        assert [rule["id"] for rule in catalog["rule_context"]["related_rules"]] == ["custom:0"]
        return io.BytesIO(json.dumps({"message": {"content": json.dumps({"expression": expression, "clarification": None})}}).encode())
    monkeypatch.setattr(flexible_input, "urlopen", respond)
    assert flexible_input.parse_expression("A muss X12 erhalten", data)["expression"] == expression


def test_conflicting_expression_proposal_explains_conflict_without_adding_rule(monkeypatch):
    data = scenario()
    data["locks"] = [{"participant": 0, "resource": 0}]
    monkeypatch.setattr(chat, "decompose", lambda *args: {"parts": [], "structure": None, "clarification": None, "options": []})
    monkeypatch.setattr(chat, "translate_parts", lambda *args: {"type": "expression", "expression": assigned("A", "X12")})
    proposal = chat.propose_constraint("A muss X12 erhalten", data)
    assert not proposal["feasible"]
    assert "custom:0" in {item["id"] for item in proposal["evidence"]["conflict"]}
    assert proposal["evidence"]["correction_set"]
    assert data.get("custom_constraints") is None


def test_conditional_input_cannot_silently_become_conjunction(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    def respond(request, **kwargs):
        payload = json.loads(request.data)
        variants = payload["format"]["properties"]["expression"]["anyOf"]
        assert variants[1]["properties"]["op"]["const"] == "implies"
        wrong = {"op": "and", "args": [assigned("A", "X12"), assigned("B", "X11")]}
        return io.BytesIO(json.dumps({"message": {"content": json.dumps({"expression": wrong, "clarification": None})}}).encode())
    monkeypatch.setattr(flexible_input, "urlopen", respond)
    with pytest.raises(ValueError, match="Wenn-dann"):
        flexible_input.parse_expression("Wenn A X12 bekommt, dann B X11", scenario())


def test_unsupported_model_concept_requests_clarification(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    def respond(*args, **kwargs):
        content = {"expression": None, "clarification": "Arbeitsstunden sind im Modell nicht vorhanden. Welche Zuweisungsbedingung meinst du?"}
        return io.BytesIO(json.dumps({"message": {"content": json.dumps(content)}}).encode())
    monkeypatch.setattr(flexible_input, "urlopen", respond)
    with pytest.raises(ValueError, match="Arbeitsstunden"):
        flexible_input.parse_expression("A braucht drei Arbeitsstunden", scenario())
