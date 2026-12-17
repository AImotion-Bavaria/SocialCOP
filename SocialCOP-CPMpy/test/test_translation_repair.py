import io
import json

import pytest

from socialcop_web import flexible_input


def scenario():
    return {"participants": [{"name": "A", "preferences": [5]}],
            "resources": [{"name": "X", "capacity": 1}]}


def install_responses(monkeypatch, outputs):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    calls = []

    def respond(request, **kwargs):
        calls.append((json.loads(request.data), kwargs["timeout"]))
        content = outputs[min(len(calls) - 1, len(outputs) - 1)]
        return io.BytesIO(json.dumps({"message": {"content": content}}).encode())

    monkeypatch.setattr(flexible_input, "urlopen", respond)
    return calls


def valid(project="A"):
    return json.dumps({"expression": {"op": "assigned", "project": project,
                                     "resources": ["X"]}, "clarification": None})


@pytest.mark.parametrize("bad", ["not JSON", valid("Unknown")])
def test_repairs_invalid_output_with_original_context_and_feedback(monkeypatch, bad):
    calls = install_responses(monkeypatch, [bad, valid()])
    result = flexible_input.parse_expression("A muss X erhalten", scenario(), profile="structured_no_shortcuts")
    assert result["expression"]["project"] == "A"
    assert len(calls) == 2
    messages = calls[1][0]["messages"]
    assert messages[-2] == {"role": "assistant", "content": bad}
    assert "validation_error" in json.loads(messages[-1]["content"])
    assert any("catalog" in message["content"] and "A muss X erhalten" in message["content"] for message in messages)
    assert 0 < calls[1][1] <= calls[0][1]


def test_repair_is_bounded_and_invalid_rules_never_return(monkeypatch):
    calls = install_responses(monkeypatch, [valid("Unknown")])
    with pytest.raises(ValueError):
        flexible_input.parse_expression("A muss X erhalten", scenario(), profile="structured_no_shortcuts")
    assert len(calls) == 2


def test_explicit_clarification_is_never_retried(monkeypatch):
    calls = install_responses(monkeypatch, [json.dumps({"expression": None, "clarification": "Welches Projekt?"})])
    with pytest.raises(flexible_input.ClarificationRequired, match="Welches Projekt"):
        flexible_input.parse_expression("Zuweisung festlegen", scenario(), profile="structured_no_shortcuts")
    assert len(calls) == 1


def test_direct_baseline_does_not_repair(monkeypatch):
    calls = install_responses(monkeypatch, ["not JSON"])
    with pytest.raises(ValueError):
        flexible_input.parse_expression("A muss X erhalten", scenario(), profile="direct")
    assert len(calls) == 1


def test_known_but_unrequested_project_is_repaired(monkeypatch):
    data = scenario()
    data['participants'].append({'name': 'B', 'preferences': [5]})
    calls = install_responses(monkeypatch, [valid('B'), valid()])
    result = flexible_input.parse_expression('Bitte reserviere fuer A den Slot X', data, profile='structured_no_shortcuts')
    assert result['expression']['project'] == 'A'
    assert len(calls) == 2
    assert 'nicht angeforderte Projekte' in json.loads(calls[1][0]['messages'][-1]['content'])['validation_error']


def test_production_fallback_keeps_original_and_answers_and_infers_once(monkeypatch):
    from socialcop_web.rule_dialog import prepare_requirement, translate_parts
    calls = install_responses(monkeypatch, [valid()])
    question = 'Bitte reserviere fuer A den Slot X'
    history = [{'question': 'Welches Zeitfenster?', 'answer': 'X'}]
    plan = prepare_requirement(question, scenario(), history)
    payload = json.loads(calls[0][0]['messages'][-1]['content'])
    assert payload['requirement'] == question
    assert payload['clarifications'] == history
    assert translate_parts(plan, scenario())['expression']['project'] == 'A'
    assert len(calls) == 1


def test_necessary_condition_after_verb_constrains_root_schema():
    from socialcop_web.constraint_prompts import conditional_requirement
    assert conditional_requirement('A darf X nur erhalten, wenn B vorher stattfindet')
    assert conditional_requirement('Only if B uses X, A must use Y')
    assert not conditional_requirement('A erhaelt X genau dann, wenn B X erhaelt')
