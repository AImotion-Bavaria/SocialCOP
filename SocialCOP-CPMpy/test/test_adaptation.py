from copy import deepcopy
import io
import json

import pytest

from socialcop_web.adaptation import preview_adaptation
from socialcop_web.server import SocialCOPHandler


def scenario():
    return {"participants": [{"name": "A", "preferences": [10, 7]},
                             {"name": "B", "preferences": [6, 5]}],
            "resources": [{"name": "X", "capacity": 1}, {"name": "Y", "capacity": 1}],
            "objective": "utilitarian"}


@pytest.mark.parametrize("update, changed", [
    ({"minimum_utility": 6}, "minimum_utility"),
    ({"objective": "rawls"}, "objective"),
    ({"custom_constraints": [{"type": "forbid", "participant": "A", "resources": ["X"], "minimum": None}]}, "custom_constraints"),
])
def test_adaptation_rebuilds_model_and_reports_fairness_tradeoff(update, changed):
    baseline = scenario()
    candidate = dict(deepcopy(baseline), **update)
    originals = deepcopy((baseline, candidate))
    result = preview_adaptation(baseline, candidate)
    assert (baseline, candidate) == originals
    assert result["can_apply"]
    assert result["before"]["metrics"]["utilitarian"] == 15
    assert result["after"]["metrics"]["utilitarian"] == 13
    assert result["metric_deltas"]["rawls"] == 1
    assert result["metric_deltas"]["utilitarian"] == -2
    assert [row["field"] for row in result["changes"]] == [changed]
    assert len(result["reassignments"]) == 2


def test_preference_adaptation_and_rule_removal():
    baseline = scenario()
    baseline["custom_constraints"] = [{"type": "forbid", "participant": "A", "resources": ["Y"], "minimum": None}]
    candidate = deepcopy(baseline)
    candidate["custom_constraints"] = []
    candidate["participants"][0]["preferences"] = [4, 9]
    result = preview_adaptation(baseline, candidate)
    assert result["can_apply"]
    assert not result["same_population"]
    assert {row["field"] for row in result["changes"]} == {"participants", "custom_constraints"}
    assert result["after"]["metrics"]["utilitarian"] == 15


@pytest.mark.parametrize("update", [{"minimum_utility": 10}, {"envy_free": True}])
def test_conflicting_adaptation_is_not_applicable(update):
    baseline = scenario()
    result = preview_adaptation(baseline, dict(baseline, **update))
    assert not result["can_apply"]
    assert result["before"]["status"] == "optimal"
    assert result["after"]["status"] == "infeasible"
    assert result["after"]["conflict"]
    assert result["after"]["correction_set"]
    assert not result["metric_deltas"]
    assert not result["reassignments"]


def test_unchanged_model_has_no_changes():
    result = preview_adaptation(scenario(), dict(scenario(), explain=False))
    assert not result["changes"]
    assert all(delta == 0 for delta in result["metric_deltas"].values())


@pytest.mark.parametrize("candidate, code", [(None, 400), ({}, 400), (scenario(), 200)])
def test_preview_endpoint(candidate, code):
    body = json.dumps({"baseline": scenario(), "candidate": candidate}).encode()
    handler = SocialCOPHandler.__new__(SocialCOPHandler)
    handler.path = "/api/model/preview"
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    sent = []
    handler._send = lambda *args: sent.append(args)
    handler.do_POST()
    assert sent[0][0] == code
