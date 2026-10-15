import io
import json

import pytest

from socialcop_web import llm
from socialcop_web.server import SocialCOPHandler


@pytest.mark.parametrize("models, ready", [([{"name": "llama3.2:3b"}], True), ([], False)])
def test_status_checks_installed_model(monkeypatch, models, ready):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setattr(llm, "urlopen", lambda *args, **kwargs: io.BytesIO(json.dumps({"models": models}).encode()))
    result = llm.local_status()
    assert result["reachable"] is True
    assert result["ready"] is ready


def test_status_handles_offline_ollama(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    def offline(*args, **kwargs):
        raise OSError("offline")
    monkeypatch.setattr(llm, "urlopen", offline)
    assert llm.local_status()["ready"] is False
    assert llm.local_status()["reachable"] is False


@pytest.mark.parametrize("resource, expected", [("A", "optimal"), ("B", "infeasible"), ("unknown", None)])
def test_direct_explanation_honors_rules_without_llm(monkeypatch, resource, expected):
    def no_network(*args, **kwargs):
        pytest.fail("Structured explanation must not call an LLM")
    monkeypatch.setattr(llm, "urlopen", no_network)
    scenario = {
        "participants": [{"name": "Thermal", "preferences": [8, 10]}],
        "resources": [{"name": "A", "capacity": 1}, {"name": "B", "capacity": 1}],
        "custom_constraints": [{"type": "forbid", "participant": "Thermal", "resources": ["B"], "minimum": None}],
    }
    body = json.dumps({"scenario": scenario, "intent": {
        "action": "counterfactual", "participant": "Thermal", "resource": resource,
    }}).encode()
    handler = SocialCOPHandler.__new__(SocialCOPHandler)
    handler.path = "/api/explain"
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    sent = []
    handler._send = lambda *args: sent.append(args)
    handler.do_POST()
    status, data, _ = sent[0]
    result = json.loads(data)
    if expected is None:
        assert status == 400
    else:
        assert status == 200
        assert result["evidence"]["status"] == expected
        if expected == "infeasible":
            assert result["evidence"]["conflict"]
            assert result["evidence"]["correction_set"]
