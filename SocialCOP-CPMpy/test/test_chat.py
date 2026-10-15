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
    assert "gleich gut" in result["answer"]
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
