import pytest

from socialcop_web import flexible_input, rule_dialog
from socialcop_web.input_guard import input_clarification
from socialcop_web.constraint_prompts import examples
import json


def scenario():
    return {"participants": [{"name": "Rot", "preferences": [8, 8]}, {"name": "Blau", "preferences": [8, 8]}],
            "resources": [{"name": "Labor KW 11", "week_index": 0, "capacity": 1}, {"name": "Labor KW 12", "week_index": 1, "capacity": 1}]}


@pytest.mark.parametrize("text", ["Rot braucht drei Mitarbeiter.", "Reserviere drei Mitarbeitende fuer Rot.", "Projekt Delta muss Labor KW 11 erhalten.", "Rot braucht ein Budget von 100 Euro."])
def test_unsupported_requests_are_not_reinterpreted(text, monkeypatch):
    for module in (flexible_input, rule_dialog):
        monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: pytest.fail("No inference for explicit missing concepts"))
    with pytest.raises(flexible_input.ClarificationRequired):
        flexible_input.parse_expression(text, scenario())
    assert rule_dialog.decompose(text, scenario())["clarification"]


def test_domain_keyword_in_project_name_is_allowed():
    data = scenario()
    data["participants"][0]["name"] = "Personal Testing"
    assert input_clarification("Personal Testing muss vor Blau stattfinden", data) is None


def test_full_reformulation_recovers_after_guard(monkeypatch):
    for module in (flexible_input, rule_dialog):
        monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: pytest.fail("No inference for ordering"))
    question = "Rot braucht drei Mitarbeiter."
    first = rule_dialog.decompose(question, scenario())
    history = [{"question": first["clarification"], "answer": "Rot muss vor Blau stattfinden."}]
    result = rule_dialog.decompose(question, scenario(), history)
    assert result["clarification"] is None
    assert rule_dialog.translate_parts(result, scenario())["expression"]["op"] == "lt"


def test_conditional_schema_requires_two_parts_or_a_question():
    complete, clarification = rule_dialog._schema(scenario(), conditional=True)["anyOf"]
    assert complete["properties"]["parts"]["minItems"] == complete["properties"]["parts"]["maxItems"] == 2
    assert complete["properties"]["structure"] == {"const": "implies"}
    assert clarification["properties"]["parts"]["maxItems"] == 0
    assert clarification["properties"]["clarification"]["type"] == "string"


def test_unrelated_conditional_examples_are_not_selected_for_assignment():
    messages = examples("Rot muss Labor KW 12 erhalten.")
    assert messages
    assert all(json.loads(message["content"])["expression"]["op"] == "assigned"
               for message in messages if message["role"] == "assistant")


def test_exact_counts_receive_equality_examples():
    messages = examples("Die Anzahl der Projekte auf Labor muss genau zwei sein.")
    expressions = [json.loads(message["content"])["expression"] for message in messages if message["role"] == "assistant"]
    assert len(expressions) == 2
    assert all(expression["op"] == "eq" and expression["left"]["op"] == "count" for expression in expressions)


def test_unmatched_question_has_no_irrelevant_examples():
    assert examples("Hallo") == []
