import json
import io
from copy import deepcopy
from urllib.error import URLError

import pytest

from socialcop_web import llm


@pytest.fixture(autouse=True)
def clean_provider_environment(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT_SECONDS", raising=False)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_llm_configuration_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert llm.configuration()["configured"] is False


def test_llm_requires_server_side_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        llm.explain("Warum?", {"status": "optimal"})


def test_llm_explains_only_solver_evidence(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    captured = {}

    def fake_urlopen(request, timeout):
        captured["body"] = json.loads(request.data)
        captured["authorization"] = request.headers["Authorization"]
        captured["timeout"] = timeout
        return FakeResponse({"output_text": "Die Kapazitätsregel verhindert die Verschiebung."})

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    result = llm.explain(
        "Warum nicht?",
        {"status": "infeasible", "conflict": [{"description": "Kapazität 1"}], "ignored": "secret"},
    )

    assert result["model"] == "test-model"
    assert result["provider"] == "openai"
    assert result["grounding"] == "CPMpy/MUS/MCS/CFE"
    assert "Kapazitätsregel" in result["answer"]
    assert captured["authorization"] == "Bearer test-key"
    assert "Kapazität 1" in captured["body"]["input"]
    assert "secret" not in captured["body"]["input"]


def test_local_ollama_needs_no_api_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "local-test-model")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        return FakeResponse({"message": {"content": "Lokal erklärte Entscheidung."}})

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    result = llm.explain("Warum?", {"status": "optimal", "metrics": {"rawls": 7}})

    assert result["provider"] == "ollama"
    assert result["model"] == "local-test-model"
    assert result["answer"] == "Lokal erklärte Entscheidung."
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["body"]["stream"] is False


@pytest.mark.parametrize("configured,expected", [(None, 180), ("300", 300)])
def test_ollama_timeout_and_generation_limits(monkeypatch, configured, expected):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    if configured:
        monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", configured)

    def fake_urlopen(request, timeout):
        assert timeout == expected
        payload = json.loads(request.data)
        assert payload["keep_alive"] == "15m"
        assert payload["options"]["num_predict"] == 512
        return FakeResponse({"message": {"content": "Antwort"}})

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    llm.explain("Warum?", {"status": "optimal"})


@pytest.mark.parametrize("wrapped", [False, True])
def test_ollama_timeout_has_actionable_message(monkeypatch, wrapped):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    def fake_urlopen(request, timeout):
        error = TimeoutError("timed out")
        raise URLError(error) if wrapped else error

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    with pytest.raises(TimeoutError, match="180 Sekunden.*OLLAMA_TIMEOUT_SECONDS"):
        llm.explain("Warum?", {})


def test_compacting_evidence_does_not_modify_solver_result():
    context = {"assignments": [{"alternatives": [{"resource": str(i)} for i in range(15)]}]}
    original = deepcopy(context)
    evidence = llm._compact_evidence(context)
    assert len(evidence["assignments"][0]["alternatives"]) == 3
    assert context == original


def test_http_timeout_is_not_reported_as_solver_failure(monkeypatch):
    from socialcop_web import server

    def timed_out(*args):
        raise TimeoutError("Ollama hat nicht rechtzeitig geantwortet.")

    monkeypatch.setattr(server, "chat", timed_out)
    body = json.dumps({"question": "Warum?", "context": {}}).encode()
    handler = server.SocialCOPHandler.__new__(server.SocialCOPHandler)
    handler.path = "/api/chat"
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    sent = []
    handler._send = lambda *args: sent.append(args)
    handler.do_POST()
    assert sent[0][0] == 504
    assert json.loads(sent[0][1])["error"] == "Ollama hat nicht rechtzeitig geantwortet."


def test_question_selects_late_project_and_counterfactual():
    assignments = [{"participant": f"Team {i}", "alternatives": []} for i in range(20)]
    alternatives = [{"resource": f"Versuchstraeger A - KW {i}", "feasible": False,
                     "conflict": [{"description": "Nicht verfuegbar"}]} for i in range(1, 25)]
    alternatives[21] = {"resource": "Versuchstraeger A - KW 22", "feasible": True,
                        "objective_change": 0, "reassignments": [{"participant": "ADAS Integration",
                        "from": "KW 10", "to": "KW 22"}]}
    assignments.append({"participant": "ADAS Integration", "alternatives": alternatives})
    evidence = llm._compact_evidence({"assignments": assignments},
                                    "Warum bekommt ADAS Versuchstraeger A in KW 22 nicht?")
    selected = evidence["assignments"][0]
    assert selected["participant"] == "ADAS Integration"
    assert selected["alternatives"][0] == alternatives[21]
    assert evidence["selection"]["omitted_assignments"] == 15


def test_truncated_answer_is_marked(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setattr(llm, "urlopen", lambda *args, **kwargs:
                        FakeResponse({"message": {"content": "Unvollstaendig"}, "done_reason": "length"}))
    assert llm.explain("Warum?", {})["truncated"] is True


def test_solver_facts_distinguish_equal_objective_from_unchanged_assignment():
    evidence = {"assignments": [{"participant": "ADAS", "resource": "KW 11",
                "alternatives": [{"resource": "KW 12", "feasible": True,
                "objective_change": 0, "reassignments": [
                    {"participant": "ADAS", "from": "KW 11", "to": "KW 12"},
                    {"participant": "DigitalCar", "from": "KW 12", "to": "KW 11"}]}]}]}
    facts = llm._evidence_facts(evidence)
    assert "ADAS auf KW 12: ZULAESSIG" in facts
    assert "DigitalCar von KW 12 nach KW 11" in facts
    assert "0 = gleich gut, trotz Umplanung" in facts
