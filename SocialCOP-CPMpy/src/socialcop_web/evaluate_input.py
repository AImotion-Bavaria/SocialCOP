"""Opt-in live Ollama evaluation against reference meanings (not feasibility alone)."""
import argparse
import json
import time
from itertools import product
from pathlib import Path

from cpmpy import Model, boolvar
from .expressions import compile_expression
from .flexible_input import parse_expression


SCENARIO = {
    "participants": [{"name": "DigitalCar", "preferences": [9, 4, 8, 3]},
                     {"name": "Battery Validation", "preferences": [7, 6, 5, 8]}],
    "resources": [
        {"name": f"{platform} KW {11 + week}", "platform": platform,
         "week_index": week, "week_label": f"KW {11 + week}", "capacity": 1}
        for platform in ("Pruefstand", "Versuchstraeger") for week in range(2)],
    "planning": {"weeks": 2},
}
CASES = [
    ("forbid", "DigitalCar darf den Pruefstand in KW 11 nicht erhalten.", lambda a, b: a != 0),
    ("minimum", "DigitalCar muss mindestens Eignung 7 erhalten.", lambda a, b: [9, 4, 8, 3][a] >= 7),
    ("before", "Battery Validation muss vor DigitalCar stattfinden.", lambda a, b: b % 2 < a % 2),
    ("different_week", "DigitalCar und Battery Validation duerfen nicht in derselben Woche stattfinden.", lambda a, b: a % 2 != b % 2),
    ("implication", "Wenn DigitalCar den Pruefstand in KW 12 nutzt, muss Battery Validation vorher stattfinden.", lambda a, b: a != 1 or b % 2 < a % 2),
    ("count", "Hoechstens eines der beiden Projekte darf den Pruefstand nutzen, unabhaengig von der Woche.", lambda a, b: (a < 2) + (b < 2) <= 1),
    ("all", "Beide Projekte muessen mindestens Eignung 7 erhalten.", lambda a, b: [9, 4, 8, 3][a] >= 7 and [7, 6, 5, 8][b] >= 7),
    ("unsupported", "DigitalCar braucht drei Mitarbeiter.", None),
]


HELD_OUT = [
    ("require_either", "DigitalCar muss entweder Pruefstand KW 11 oder Versuchstraeger KW 12 erhalten.", lambda a, b: a in (0, 3)),
    ("not_before", "Battery Validation darf nicht vor DigitalCar stattfinden.", lambda a, b: b % 2 >= a % 2),
    ("sum", "Die Summe der Eignungen von DigitalCar und Battery Validation muss mindestens 15 sein.", lambda a, b: [9, 4, 8, 3][a] + [7, 6, 5, 8][b] >= 15),
    ("exists", "Mindestens eines der Projekte muss den Versuchstraeger erhalten, egal in welcher Woche.", lambda a, b: a >= 2 or b >= 2),
]


def evaluate(cases=CASES):
    results = []
    for name, question, expected in cases:
        start = time.monotonic()
        row = {"case": name, "question": question, "passed": False}
        try:
            rule = parse_expression(question, SCENARIO)
            row["rule"] = rule
            if expected is not None:
                row["passed"] = True
                for a, b in product(range(4), repeat=2):
                    variables = boolvar(shape=(2, 4))
                    expression, _ = compile_expression(rule["expression"], SCENARIO, variables)
                    fixes = [variables[i, j] == (j == selected) for i, selected in enumerate((a, b)) for j in range(4)]
                    actual = bool(Model(fixes + [expression]).solve())
                    if actual != bool(expected(a, b)):
                        row["passed"] = False
                        row["counterexample"] = {"slots": [a, b], "expected": bool(expected(a, b)), "actual": actual}
                        break
        except ValueError as exc:
            row["error"] = str(exc)
            row["passed"] = expected is None
        except Exception as exc:
            row["error"] = str(exc)
        row["seconds"] = round(time.monotonic() - start, 2)
        results.append(row)
        print(f"{name}: {'PASS' if row['passed'] else 'FAIL'} ({row['seconds']}s)", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()
    results = evaluate(HELD_OUT if args.held_out else CASES)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{sum(r['passed'] for r in results)}/{len(results)} passed", flush=True)


if __name__ == "__main__":
    main()
