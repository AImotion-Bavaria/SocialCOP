"""Opt-in, auditable pilot evaluation. No benchmark references enter LLM prompts."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import time
from importlib.metadata import version
from urllib.request import urlopen

from . import flexible_input, rule_dialog
from .llm import configuration
from .semantic_eval import compare_rule


METHODS = ("direct", "structured", "decomposed", "dialogue", "structured_no_shortcuts", "dialogue_no_shortcuts")


@contextmanager
def trace_requests():
    """Record actual model calls, outputs and budgets, including failures."""
    calls = []
    originals = [(module, module.urlopen) for module in (flexible_input, rule_dialog)]
    def wrapper(original):
        def request(req, **kwargs):
            body = json.loads(req.data)
            record = {"request_sha256": hashlib.sha256(req.data).hexdigest(),
                      "model": body["model"], "options": body["options"],
                      "format": "schema" if isinstance(body["format"], dict) else body["format"]}
            calls.append(record)
            started = time.monotonic()
            try:
                with original(req, **kwargs) as response:
                    raw = response.read()
                result = json.loads(raw)
                record.update({key: result.get(key) for key in ("model", "done_reason", "prompt_eval_count", "eval_count", "total_duration")})
                record["response"] = result.get("message", {}).get("content")
                return io.BytesIO(raw)
            except Exception as exc:
                record["error"] = str(exc)
                raise
            finally:
                record["seconds"] = round(time.monotonic() - started, 4)
        return request
    for module, original in originals:
        module.urlopen = wrapper(original)
    try:
        yield calls
    finally:
        for module, original in originals:
            module.urlopen = original


def translate(case, method, events):
    scenario, question = case["scenario"], case["question"]
    if method in ("direct", "structured", "structured_no_shortcuts"):
        return flexible_input.parse_expression(question, scenario, profile=method)
    history = []
    for attempt in range(2):
        plan = (rule_dialog.decompose(question, scenario, history, deterministic=False)
                if method == "dialogue_no_shortcuts" else rule_dialog.decompose(question, scenario, history))
        events.append({"stage": "decomposition", "plan": plan})
        if plan["clarification"] is None:
            return (rule_dialog.translate_parts(plan, scenario, profile="structured_no_shortcuts")
                    if method == "dialogue_no_shortcuts" else rule_dialog.translate_parts(plan, scenario))
        events.append({"stage": "clarification", "question": plan["clarification"]})
        if method not in ("dialogue", "dialogue_no_shortcuts") or attempt or not case.get("scripted_answer"):
            raise flexible_input.ClarificationRequired(plan["clarification"])
        history.append({"question": plan["clarification"], "answer": case["scripted_answer"]})
        events.append({"stage": "scripted_user", **history[-1]})
    raise RuntimeError("Dialogue round budget exhausted")


def evaluate_case(case, method):
    row = {key: case[key] for key in ("id", "family", "domain", "split", "expectation")}
    row.update(method=method, events=[], outcome="error", success=False)
    start = time.monotonic()
    with trace_requests() as calls:
        try:
            rule = translate(case, method, row["events"])
            row["rule"] = rule
            if case["allowed_assignments"] is None:
                row["outcome"] = "unsupported_accepted"
            else:
                row["intrinsic"] = compare_rule(case["scenario"], rule, case["allowed_assignments"])
                row["contextual"] = compare_rule(case["scenario"], rule, case["allowed_assignments"], contextual=True)
                clarified = any(event["stage"] == "scripted_user" for event in row["events"])
                row["success"] = row["intrinsic"]["equivalent"] is True and (case["expectation"] != "clarify" or clarified)
                row["outcome"] = "correct" if row["success"] else "unchecked_ambiguity" if case["expectation"] == "clarify" and not clarified else "semantic_mismatch" if row["intrinsic"]["equivalent"] is False else "unknown"
        except flexible_input.ClarificationRequired as exc:
            row.update(outcome="needs_clarification", error=str(exc), success=case["expectation"] == "abstain")
        except ValueError as exc:
            row.update(outcome="invalid_output", error=str(exc))
        except RuntimeError as exc:
            row.update(outcome="infrastructure_error", error=str(exc))
        row["calls"] = calls
    row["seconds"] = round(time.monotonic() - start, 4)
    return row


def summarize(rows):
    summary = {}
    for method in METHODS:
        subset = [row for row in rows if row["method"] == method]
        if not subset:
            continue
        supported = [row for row in subset if row["expectation"] != "abstain"]
        summary[method] = {"cases": len(subset), "task_successes": sum(row["success"] for row in subset),
                           "supported_cases": len(supported),
                           "semantic_equivalent": sum(row.get("intrinsic", {}).get("equivalent") is True for row in supported),
                           "llm_calls": sum(len(row["calls"]) for row in subset),
                           "seconds": round(sum(row["seconds"] for row in subset), 2),
                           "outcomes": {outcome: sum(row["outcome"] == outcome for row in subset) for outcome in sorted({row["outcome"] for row in subset})}}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--split", choices=["development", "candidate_test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--order-seed", type=int, default=42, help="Shuffle case/method pairs; not the model seed")
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    cases = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    cases = [case for case in cases if (not args.cases or case["id"] in args.cases) and (not args.split or case["split"] == args.split)]
    if args.limit is not None:
        cases = cases[:args.limit]
    if not cases:
        parser.error("No cases selected")
    if args.cases and set(args.cases) != {case["id"] for case in cases}:
        parser.error("Some requested case IDs are missing or filtered out")
    if configuration()["provider"] != "ollama":
        parser.error("Set LLM_PROVIDER=ollama")
    try:
        with urlopen(configuration()["base_url"] + "/api/tags", timeout=5) as response:
            tags = json.load(response).get("models", [])
        model_artifact = next((entry for entry in tags if entry.get("name") in {
            configuration()["model"], configuration()["model"] + ":latest"}), None)
    except OSError as exc:
        model_artifact = {"lookup_error": str(exc)}
    code = Path(__file__).parent
    metadata = {"record": "metadata", "started_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_sha256": hashlib.sha256(raw).hexdigest(), "methods": args.methods, "order_seed": args.order_seed,
                "cases": [case["id"] for case in cases], "configuration": configuration(),
                "model_artifact": model_artifact, "platform": platform.platform(),
                "timeout_seconds": os.environ.get("OLLAMA_TIMEOUT_SECONDS", "180"),
                "python": platform.python_version(), "cpmpy": version("cpmpy"), "ortools": version("ortools"),
                "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(code.glob("*.py"))},
                "limitations": "Unreviewed synthetic pilot; correlated templates; scripted clarification; differing call budgets; no human study or general accuracy claim."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        stream.flush()
        jobs = [(case, method) for case in cases for method in args.methods]
        random.Random(args.order_seed).shuffle(jobs)
        for case, method in jobs:
                row = evaluate_case(case, method)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"{case['id']} / {method}: {row['outcome']} ({row['seconds']}s)", flush=True)
        report = summarize(rows)
        stream.write(json.dumps({"record": "summary", "results": report}, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
