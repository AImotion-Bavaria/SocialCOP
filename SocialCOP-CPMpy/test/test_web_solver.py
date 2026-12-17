import pytest

from socialcop_web.solver import solve_allocation


def scenario(objective="utilitarian", **overrides):
    data = {
        "participants": [
            {"name": "A", "preferences": [10, 5]},
            {"name": "B", "preferences": [4, 3]},
        ],
        "resources": [
            {"name": "R1", "capacity": 1},
            {"name": "R2", "capacity": 1},
        ],
        "objective": objective,
        "envy_free": False,
        "minimum_utility": 0,
        "locks": [],
    }
    data.update(overrides)
    return data


def test_web_utilitarian_solution_and_explanations():
    result = solve_allocation(scenario())
    assert result["status"] == "optimal"
    assert result["metrics"] == {
        "utilitarian": 13,
        "rawls": 3,
        "nash": 30,
        "leximin": [3, 10],
        "gini": 0.269,
        "proportional": 1,
        "proportional_total": 2,
        "envy_pairs": 1,
    }
    assert [item["resource"] for item in result["assignments"]] == ["R1", "R2"]
    assert all(item["explanation"] for item in result["assignments"])
    assert all(len(item["alternatives"]) == 1 for item in result["assignments"])


def test_web_rawls_solution_protects_worst_off():
    result = solve_allocation(scenario("rawls"))
    assert result["status"] == "optimal"
    assert result["metrics"]["rawls"] == 4
    assert [item["resource"] for item in result["assignments"]] == ["R2", "R1"]
    counterfactual = result["assignments"][0]["alternatives"][0]
    assert counterfactual["explanation_type"] == "counterfactual"
    assert counterfactual["objective"] == "rawls"
    assert counterfactual["objective_change"] == -1
    assert {change["participant"] for change in counterfactual["reassignments"]} == {"A", "B"}


def test_web_nash_solution():
    result = solve_allocation(scenario("nash"))
    assert result["status"] == "optimal"
    assert result["metrics"]["nash"] == 30


def test_web_leximin_solution():
    result = solve_allocation(scenario("leximin"))
    assert result["status"] == "optimal"
    assert result["metrics"]["leximin"] == [4, 5]


def test_web_envy_free_solution():
    payload = scenario(
        participants=[
            {"name": "A", "preferences": [10, 1]},
            {"name": "B", "preferences": [1, 10]},
        ],
        envy_free=True,
    )
    result = solve_allocation(payload)
    assert result["status"] == "optimal"
    assert result["metrics"]["envy_pairs"] == 0


def test_web_reports_minimal_conflict():
    payload = {
        "participants": [
            {"name": "A", "preferences": [10]},
            {"name": "B", "preferences": [9]},
        ],
        "resources": [{"name": "R", "capacity": 1}],
        "objective": "utilitarian",
    }
    result = solve_allocation(payload)
    assert result["status"] == "infeasible"
    assert {item["id"] for item in result["conflict"]} == {
        "assignment:0", "assignment:1", "capacity:0"
    }
    assert result["correction_set"] == []


def test_web_honours_locked_assignment():
    result = solve_allocation(scenario(locks=[{"participant": 0, "resource": 1}]))
    assert result["status"] == "optimal"
    assert result["assignments"][0]["resource"] == "R2"


def test_web_correction_keeps_fairness_fixed_when_releasing_a_lock_suffices():
    payload = {
        "participants": [{"name": "A", "preferences": [10, 4]}],
        "resources": [{"name": "R1", "capacity": 1}, {"name": "R2", "capacity": 1}],
        "minimum_utility": 8,
        "locks": [{"participant": 0, "resource": 1}],
    }

    result = solve_allocation(payload)

    assert {item["id"] for item in result["conflict"]} == {"assignment:0", "lock:0:1", "minimum-utility"}
    assert [item["id"] for item in result["correction_set"]] == ["lock:0:1"]

    payload["minimum_utility"] = 10
    payload["participants"][0]["preferences"][0] = 9
    result = solve_allocation(payload)

    assert [item["id"] for item in result["correction_set"]] == ["minimum-utility"]


@pytest.mark.parametrize("objective", ["utilitarian", "rawls", "leximin", "nash"])
def test_calendar_move_reallocates_occupied_platform_week(objective):
    payload = scenario(
        objective,
        resources=[
            {"name": "Platform A - KW 10", "capacity": 2},
            {"name": "Platform A - KW 11", "capacity": 2},
        ],
        planning={"start": "2027-03-08", "weeks": 2},
        explain=False,
    )
    initial = solve_allocation(payload)
    assert initial["status"] == "optimal"
    target = next(i for i, resource in enumerate(payload["resources"])
                  if resource["name"] == initial["assignments"][1]["resource"])
    payload["locks"] = [{"participant": 0, "resource": target}]
    moved = solve_allocation(payload)
    assert moved["status"] == "optimal"
    assert moved["assignments"][0]["resource"] == payload["resources"][target]["name"]
    assert len({item["resource"] for item in moved["assignments"]}) == 2
    assert all(item["used"] <= 1 for item in moved["resource_loads"])


def test_calendar_rejects_two_manual_locks_on_same_platform_week():
    result = solve_allocation(scenario(
        resources=[{"name": "Platform A - KW 10", "capacity": 2},
                   {"name": "Platform A - KW 11", "capacity": 2}],
        planning={"start": "2027-03-08", "weeks": 2},
        locks=[{"participant": 0, "resource": 0}, {"participant": 1, "resource": 0}],
        explain=False,
    ))
    assert result["status"] == "infeasible"
    assert {item["id"] for item in result["conflict"]} == {
        "exclusive-slot:0", "lock:0:0", "lock:1:0"
    }


def test_non_calendar_resources_keep_multiple_capacity():
    result = solve_allocation(scenario(
        resources=[{"name": "R1", "capacity": 2}, {"name": "R2", "capacity": 1}],
        explain=False,
    ))
    assert result["status"] == "optimal"
    assert [item["resource"] for item in result["assignments"]] == ["R1", "R1"]


def test_web_explains_impossible_alternative_with_mus():
    result = solve_allocation(scenario(locks=[{"participant": 0, "resource": 0}]))
    alternative = result["assignments"][0]["alternatives"][0]
    assert alternative["resource"] == "R2"
    assert alternative["explanation_type"] == "mus"
    assert alternative["feasible"] is False
    assert {item["id"] for item in alternative["conflict"]} == {
        "assignment:0", "lock:0:0", "counterfactual:0:1"
    }


@pytest.mark.parametrize(
    "change,message",
    [
        ({"participants": []}, "Mindestens eine Person"),
        ({"resources": []}, "Mindestens eine Ressource"),
        ({"objective": "random"}, "Unbekanntes Fairnessziel"),
        ({"minimum_utility": 11}, "Mindestzufriedenheit"),
    ],
)
def test_web_rejects_invalid_requests(change, message):
    with pytest.raises(ValueError, match=message):
        solve_allocation(scenario(**change))
