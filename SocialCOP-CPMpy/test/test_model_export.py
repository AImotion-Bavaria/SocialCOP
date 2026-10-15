import io
import json
from pathlib import Path
from uuid import uuid4

import pytest
from cpmpy import Model

from socialcop_web.server import SocialCOPHandler
from socialcop_web.solver import solve_allocation


@pytest.fixture
def export_path():
    path = Path(__file__).parent / f"export-test-{uuid4().hex}.pickle"
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


@pytest.mark.parametrize("objective", ["utilitarian", "rawls", "leximin", "nash"])
@pytest.mark.parametrize("conflicting_locks", [False, True])
def test_export_roundtrip_preserves_calendar_model(export_path, objective, conflicting_locks):
    payload = {
        "participants": [
            {"name": "Projekt A", "preferences": [10, 5]},
            {"name": "Projekt B", "preferences": [4, 3]},
        ],
        "resources": [
            {"name": "Plattform - KW 10", "capacity": 2},
            {"name": "Plattform - KW 11", "capacity": 2},
        ],
        "planning": {"start": "2027-03-08", "weeks": 2},
        "objective": objective,
        "locks": [{"participant": 0, "resource": 1}],
        "explain": False,
    }
    if conflicting_locks:
        payload["locks"].append({"participant": 1, "resource": 1})
    expected = solve_allocation(payload)
    body = json.dumps(payload).encode()
    handler = SocialCOPHandler.__new__(SocialCOPHandler)
    handler.path = "/api/model/export"
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    sent = []
    handler._send = lambda *args: sent.append(args)
    handler.do_POST()
    status, data, content_type, filename = sent[0]
    assert status == 200
    assert content_type == "application/octet-stream"
    assert filename == "socialcop-model.pickle"
    export_path.write_bytes(data)
    model = Model.from_file(export_path)
    assert model.socialcop_scenario == payload
    assert model.objective_ is not None
    assert model.objective_is_min is False
    assert bool(model.solve(solver="ortools")) == (expected["status"] == "optimal")
    if not conflicting_locks:
        assert model.socialcop_assigned.value().tolist() == [[False, True], [True, False]]


def test_export_rejects_invalid_model():
    body = json.dumps({"participants": [], "resources": []}).encode()
    handler = SocialCOPHandler.__new__(SocialCOPHandler)
    handler.path = "/api/model/export"
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    sent = []
    handler._send = lambda *args: sent.append(args)
    handler.do_POST()
    assert sent[0][0] == 400
    assert "error" in json.loads(sent[0][1])
