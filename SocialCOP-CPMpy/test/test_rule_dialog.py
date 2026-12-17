import io
import json
from copy import deepcopy

import pytest

from socialcop_web import rule_dialog, chat


def scenario():
    return {"participants": [{"name": "A", "preferences": [8, 8]}, {"name": "B", "preferences": [8, 8]}],
            "resources": [{"name": "X11", "week_index": 0, "capacity": 1}, {"name": "X12", "week_index": 1, "capacity": 1}],
            "planning": {"weeks": 2}}


def plan():
    return {"parts": [{"text": "A erhaelt X12", "projects": ["A"], "resources": ["X12"]},
                      {"text": "B findet vor A statt", "projects": ["A", "B"], "resources": []}],
            "structure": {"op": "implies", "if": {"op": "part", "index": 0}, "then": {"op": "part", "index": 1}},
            "clarification": None, "options": []}


def test_ambiguous_count_stops_before_translation(monkeypatch):
    monkeypatch.setattr(rule_dialog, "urlopen", lambda *args, **kwargs: pytest.fail("No inference before scope is known"))
    monkeypatch.setattr(chat, "translate_parts", lambda *args: pytest.fail("No constraint before answer"))
    payload = scenario()
    original = deepcopy(payload)
    result = chat.propose_constraint("Hoechstens zwei Projekte auf X", payload)
    assert result["status"] == "needs_clarification"
    assert result["options"] == ["Pro Kalenderwoche", "Insgesamt im Planungshorizont"]
    assert "rule" not in result
    assert payload == original


def test_answer_and_original_reach_decomposition(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    history = [{"question": "Pro Woche oder insgesamt?", "answer": "Insgesamt im Planungshorizont"}]
    def response(request, **kwargs):
        data = json.loads(json.loads(request.data)["messages"][-1]["content"])
        assert data["original_requirement"] == "Hoechstens zwei Projekte auf X"
        assert data["clarifications"] == history
        return io.BytesIO(json.dumps({"message": {"content": json.dumps(plan())}}).encode())
    monkeypatch.setattr(rule_dialog, "urlopen", response)
    assert rule_dialog.decompose("Hoechstens zwei Projekte auf X", scenario(), history) == plan()


def test_parts_are_translated_separately_and_combined_without_llm(monkeypatch):
    calls = []
    def translate(text, payload):
        calls.append(text)
        expression = {"op": "assigned", "project": "A", "resources": ["X12"]} if len(calls) == 1 else {
            "op": "lt", "left": {"op": "week", "project": "B"}, "right": {"op": "week", "project": "A"}}
        return {"type": "expression", "expression": expression}
    monkeypatch.setattr(rule_dialog, "parse_expression", translate)
    result = rule_dialog.translate_parts(plan(), scenario())
    assert calls == [p["text"] for p in plan()["parts"]]
    assert result["expression"]["op"] == "implies"
    assert result["expression"]["if"]["op"] == "assigned"
    assert result["expression"]["then"]["op"] == "lt"


@pytest.mark.parametrize("structure", [
    {"op": "part", "index": 2},
    {"op": "part", "index": 0},
    {"op": "and", "args": [{"op": "part", "index": 0}, {"op": "part", "index": 0}]},
    {"op": "python", "code": "print(1)"},
])
def test_invalid_or_missing_parts_are_rejected(structure):
    with pytest.raises(ValueError):
        rule_dialog.validate_decomposition(dict(plan(), structure=structure), scenario())


def test_unresolved_plan_cannot_be_translated():
    with pytest.raises(ValueError, match="zuerst beantwortet"):
        rule_dialog.translate_parts({"parts": [], "structure": None, "clarification": "Welches Projekt?", "options": []}, scenario())


def test_unknown_entity_is_rejected():
    value = plan()
    value["parts"][0]["projects"] = ["Invented"]
    with pytest.raises(ValueError, match="unbekannte"):
        rule_dialog.validate_decomposition(value, scenario())


def test_history_limits():
    with pytest.raises(ValueError):
        rule_dialog.history_entries([{"question": "?", "answer": ""}])
    with pytest.raises(ValueError):
        rule_dialog.history_entries([{"question": "?", "answer": "x"}] * 7)


def test_model_connective_is_expanded_on_server():
    value = plan()
    value["structure"] = "implies"
    assert rule_dialog.expand_structure(value)["structure"] == plan()["structure"]


def test_clarification_is_successful_api_response_without_rule():
    from socialcop_web.server import SocialCOPHandler
    body = json.dumps({"question": "Hoechstens zwei Projekte auf X", "scenario": scenario()}).encode()
    handler = SocialCOPHandler.__new__(SocialCOPHandler)
    handler.path = "/api/constraints/propose"
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    sent = []
    handler._send = lambda *args: sent.append(args)
    handler.do_POST()
    assert sent[0][0] == 200
    result = json.loads(sent[0][1])
    assert result["status"] == "needs_clarification"
    assert "rule" not in result


def test_conditional_pronoun_is_resolved_against_single_antecedent(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    value = plan()
    value["structure"] = "implies"
    value["parts"][0]["text"] = "Wenn A X12 erhaelt"
    value["parts"][1]["text"] = "B muss vorher stattfinden"
    value["parts"][1]["projects"] = ["B"]
    monkeypatch.setattr(rule_dialog, "urlopen", lambda *args, **kwargs: io.BytesIO(json.dumps({"message": {"content": json.dumps(value)}}).encode()))
    result = rule_dialog.decompose("Wenn A X12 erhaelt, muss B vorher stattfinden", scenario(), deterministic=False)
    assert result["parts"][0]["text"] == "A X12 erhaelt"
    assert result["parts"][1]["text"] == "B muss vor A stattfinden"
    assert result["structure"]["op"] == "implies"
