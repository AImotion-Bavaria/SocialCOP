import pytest
from socialcop_web import chat, rule_dialog, flexible_input
from socialcop_web.temporal_input import week_comparison
from socialcop_web.solver import solve_allocation


def scenario(battery="Battery Validation"):
    return {"participants": [{"name": "Thermal Testing", "preferences": [8, 8]},
                             {"name": battery, "preferences": [8, 8]}],
            "resources": [{"name": "A KW 11", "week_index": 0, "capacity": 1},
                          {"name": "A KW 12", "week_index": 1, "capacity": 1}],
            "planning": {"weeks": 2}, "explain": False}


def test_users_exact_input_clarifies_name_then_applies_correct_comparison(monkeypatch):
    for module in (rule_dialog, flexible_input):
        monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: pytest.fail("Explicit comparisons do not need inference"))
    question = "\u00a0Die Woche von Thermal Testing muss kleiner sein als die von Battery Testing  "
    data = scenario()
    first = chat.propose_constraint(question, data)
    assert first["status"] == "needs_clarification"
    assert "Battery Testing" in first["question"]
    assert first["options"][0] == "Battery Validation"
    assert "rule" not in first
    second = chat.propose_constraint(question, data, [{"question": first["question"], "answer": "Battery Validation"}])
    assert second["feasible"] is True
    expression = second["rule"]["expression"]
    assert expression["op"] == "lt"
    assert expression["right"]["project"] == "Battery Validation"
    result = solve_allocation(dict(data, custom_constraints=[second["rule"]]))
    assert [item["resource"] for item in result["assignments"]] == ["A KW 11", "A KW 12"]


def test_actual_battery_testing_name_needs_no_alias():
    result = chat.propose_constraint("Die Woche von Thermal Testing muss kleiner sein als die von Battery Testing", scenario("Battery Testing"))
    assert result["status"] == "proposal"
    assert result["rule"]["expression"]["right"]["project"] == "Battery Testing"


@pytest.mark.parametrize("question,op", [
    ("Thermal Testing und Battery Validation müssen in derselben Woche stattfinden.", "eq"),
    ("Thermal Testing und Battery Validation duerfen nicht in derselben Woche stattfinden.", "ne"),
    ("Die Planungswochen von Thermal Testing und Battery Validation muessen gleich sein.", "eq"),
    ("Thermal Testing braucht eine andere Kalenderwoche als Battery Validation.", "ne"),
])
def test_week_equality_and_inequality(question, op, monkeypatch):
    monkeypatch.setattr(flexible_input, "urlopen", lambda *args, **kwargs: pytest.fail("No inference needed"))
    rule = flexible_input.parse_expression(question, scenario())
    assert rule["expression"]["op"] == op
    assert rule["expression"]["left"]["project"] == "Thermal Testing"
    assert rule["expression"]["right"]["project"] == "Battery Validation"


def test_week_equality_permission_is_not_a_requirement():
    assert week_comparison("Thermal Testing und Battery Validation dürfen in derselben Woche stattfinden", scenario()) is None


def test_week_equality_is_optional_does_not_mean_forbidden():
    assert week_comparison("Thermal Testing und Battery Validation müssen nicht in derselben Woche stattfinden", scenario()) is None


def test_equality_name_clarification_does_not_loop(monkeypatch):
    for module in (rule_dialog, flexible_input):
        monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: pytest.fail("No inference needed"))
    question = "Thermal Testing und Battery Testing muessen in derselben Woche stattfinden"
    first = chat.propose_constraint(question, scenario())
    second = chat.propose_constraint(question, scenario(), [{"question": first["question"], "answer": "Battery Validation"}])
    assert second["status"] == "proposal"
    assert second["rule"]["expression"]["op"] == "eq"
    # Both projects would need the single platform in the same week: correctly infeasible.
    assert second["feasible"] is False


@pytest.mark.parametrize("phrase,op", [("kleiner", "lt"), ("kleiner oder gleich", "le"),
                                       ("größer", "gt"), ("groesser oder gleich", "ge")])
def test_comparison_direction(phrase, op):
    value = week_comparison(f"Die Woche von Thermal Testing muss {phrase} sein als die von Battery Validation.", scenario())
    assert value["expression"]["op"] == op


def test_unknown_name_is_never_silently_mapped():
    value = week_comparison("Die Woche von Thermal Testing muss kleiner sein als die von Battery Testing", scenario(), [{"question": "unrelated", "answer": "Battery Validation"}])
    assert value["clarification"] is not None


@pytest.mark.parametrize("words,op", [("muss vor", "lt"), ("muss nach", "gt"),
                                    ("darf nicht vor", "ge"), ("darf nicht nach", "le")])
def test_lowercase_ordering_statements(words, op):
    result = chat.propose_constraint(f"thermal testing {words} battery validation sein.", scenario())
    assert result["status"] == "proposal"
    assert result["rule"]["expression"]["op"] == op


def test_exact_reported_clarification_loop_recovers_without_llm(monkeypatch):
    for module in (rule_dialog, flexible_input):
        monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: pytest.fail("No inference needed"))
    question = "thermal testing muss vor battery testing sein."
    followup = "Die Regel konnte noch nicht eindeutig zerlegt werden. Bitte nenne die betroffenen Projekte, Plattformen und den zeitlichen Umfang als vollstaendigen Satz."
    history = [{"question": followup, "answer": "Die Woche von Thermal Testing muss kleiner sein als die von Battery Testing"}] * 2
    result = chat.propose_constraint(question, scenario(), history)
    assert result["status"] == "needs_clarification"
    assert result["question"] == 'Welches vorhandene Projekt meinst du mit "Battery Testing"?'
    history.append({"question": result["question"], "answer": "Battery Validation"})
    result = chat.propose_constraint(question, scenario(), history)
    assert result["status"] == "proposal"
    assert result["rule"]["expression"]["op"] == "lt"
    assignments = solve_allocation(dict(scenario(), custom_constraints=[result["rule"]]))["assignments"]
    assert [a["resource"] for a in assignments] == ["A KW 11", "A KW 12"]


def test_complete_reformulation_overrides_old_ordering():
    result = chat.propose_constraint("thermal testing muss vor battery validation sein.", scenario(), [
        {"question": "Bitte formuliere die Regel erneut.", "answer": "Battery Validation muss vor Thermal Testing sein."}])
    assert result["rule"]["expression"]["left"]["project"] == "Battery Validation"


def test_permission_is_not_parsed_as_mandatory_order():
    assert week_comparison("Thermal Testing darf vor Battery Validation sein.", scenario()) is None
