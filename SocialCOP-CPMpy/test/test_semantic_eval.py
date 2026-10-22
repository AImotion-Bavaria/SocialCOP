from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from socialcop_web.semantic_eval import compare_rule
from socialcop_web import benchmark
from socialcop_web import semantic_eval
from cpmpy.solvers.solver_interface import ExitStatus
from types import SimpleNamespace


def pilot():
    path = Path(__file__).parents[1] / "evaluation" / "build_pilot.py"
    spec = spec_from_file_location("build_pilot", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_cases()


def before(op="lt"):
    return {"type": "expression", "expression": {"op": op, "left": {"op": "week", "project": "Thermal"}, "right": {"op": "week", "project": "Battery"}}}


def test_reference_matches_before_and_detects_reversed_comparison():
    case = pilot()[0]
    assert compare_rule(case["scenario"], before(), case["allowed_assignments"])["equivalent"] is True
    result = compare_rule(case["scenario"], before("gt"), case["allowed_assignments"])
    assert result["equivalent"] is False
    assert result["generated_accepts"] != result["reference_accepts"]


def test_context_cannot_hide_intrinsic_translation_errors():
    case = pilot()[0]
    scenario = deepcopy(case["scenario"])
    scenario["custom_constraints"].append(before())
    # Under the existing strict-before rule, <= and < agree; intrinsically they differ.
    assert compare_rule(scenario, before("le"), case["allowed_assignments"], contextual=True)["equivalent"] is True
    assert compare_rule(scenario, before("le"), case["allowed_assignments"])["equivalent"] is False


def test_empty_reference_and_legacy_rules():
    case = pilot()[0]
    rule = {"type": "minimum_utility", "participant": "Thermal", "resources": [], "minimum": 10}
    assert compare_rule(case["scenario"], rule, [])["equivalent"] is True


def test_unknown_solver_status_is_not_a_proof(monkeypatch):
    case = pilot()[0]
    monkeypatch.setattr(semantic_eval, "Model", lambda *args: SimpleNamespace(
        solve=lambda **kwargs: False,
        status=lambda: SimpleNamespace(exitstatus=ExitStatus.UNKNOWN)))
    result = compare_rule(case["scenario"], before(), case["allowed_assignments"])
    assert result == {"equivalent": None, "status": "unknown"}


def test_implication_does_not_require_its_antecedent():
    case = next(case for case in pilot() if case["id"] == "testing.implication.0")
    antecedent = {"op": "assigned", "project": "Thermal", "resources": ["Labor KW 12"]}
    consequent = before()["expression"]
    consequent["left"], consequent["right"] = consequent["right"], consequent["left"]
    correct = {"type": "expression", "expression": {"op": "implies", "if": antecedent, "then": consequent}}
    mutated = {"type": "expression", "expression": {"op": "and", "args": [antecedent, consequent]}}
    assert compare_rule(case["scenario"], correct, case["allowed_assignments"])["equivalent"] is True
    assert compare_rule(case["scenario"], mutated, case["allowed_assignments"])["equivalent"] is False


def test_dataset_structure_and_family_split():
    cases = pilot()
    assert len(cases) == len({case["id"] for case in cases}) == 120
    development = {case["family"] for case in cases if case["split"] == "development"}
    test = {case["family"] for case in cases if case["split"] == "candidate_test"}
    assert not development & test
    for case in cases:
        if case["allowed_assignments"] is not None:
            assert 0 < len(case["allowed_assignments"]) < 216
            assert all(len(row) == 3 and all(0 <= v < 6 for v in row) for row in case["allowed_assignments"])


def test_bad_output_is_not_successful_abstention(monkeypatch):
    case = next(case for case in pilot() if case["expectation"] == "abstain")
    def invalid(*args):
        raise ValueError("malformed JSON")
    monkeypatch.setattr(benchmark, "translate", invalid)
    row = benchmark.evaluate_case(case, "direct")
    assert row["outcome"] == "invalid_output"
    assert not row["success"]


def test_guessing_ambiguous_meaning_is_not_success(monkeypatch):
    case = next(case for case in pilot() if case["family"] == "ambiguous_scope")
    rule = {"type": "expression", "expression": {"op": "le", "left": {"op": "count", "projects": [p["name"] for p in case["scenario"]["participants"]], "resources": [r["name"] for r in case["scenario"]["resources"][:3]]}, "right": {"op": "int", "value": 2}}}
    monkeypatch.setattr(benchmark, "translate", lambda *args: rule)
    row = benchmark.evaluate_case(case, "structured")
    assert row["intrinsic"]["equivalent"] is True
    assert row["outcome"] == "unchecked_ambiguity"
    assert not row["success"]


def test_scripted_answer_is_revealed_only_after_a_question(monkeypatch):
    case = next(case for case in pilot() if case["family"] == "ambiguous_scope")
    seen = []
    def decompose(question, scenario, history):
        seen.append(deepcopy(history))
        assert question == case["question"]
        assert "allowed_assignments" not in scenario
        return {"clarification": "Pro Woche oder insgesamt?" if not history else None}
    monkeypatch.setattr(benchmark.rule_dialog, "decompose", decompose)
    monkeypatch.setattr(benchmark.rule_dialog, "translate_parts", lambda plan, scenario: before())
    events = []
    assert benchmark.translate(case, "dialogue", events) == before()
    assert seen == [[], [{"question": "Pro Woche oder insgesamt?", "answer": case["scripted_answer"]}]]
    assert sum(event["stage"] == "scripted_user" for event in events) == 1
