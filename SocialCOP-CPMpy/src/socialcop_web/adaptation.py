"""Preview user-driven revisions of the supported allocation model.

Inputs are declarative scenarios, never generated Python. Neither input is
mutated. A client explicitly adopts a feasible candidate after reviewing it.
"""
from copy import deepcopy

from .solver import solve_allocation


def preview_adaptation(baseline, candidate):
    if not isinstance(baseline, dict) or not isinstance(candidate, dict):
        raise ValueError("Ausgangsmodell und Entwurf müssen Szenarien sein.")
    before = solve_allocation(dict(deepcopy(baseline), explain=False))
    after = solve_allocation(dict(deepcopy(candidate), explain=False))
    fields = {
        "participants": ("Projekte und Präferenzen", []),
        "resources": ("Plattformen und Verfügbarkeit", []),
        "planning": ("Planungshorizont", {}),
        "objective": ("Fairnessziel", "utilitarian"),
        "minimum_utility": ("Mindesteignung", 0),
        "envy_free": ("Neidfreiheit", False),
        "custom_constraints": ("Zusatzregeln", []),
        "locks": ("Manuelle Fixierungen", []),
    }
    changes = [{"field": field, "label": label,
                "before": deepcopy(baseline.get(field, default)),
                "after": deepcopy(candidate.get(field, default))}
               for field, (label, default) in fields.items()
               if baseline.get(field, default) != candidate.get(field, default)]
    comparable = before["status"] == after["status"] == "optimal"
    deltas = {key: after["metrics"][key] - before["metrics"][key]
              for key in ("utilitarian", "rawls", "envy_pairs", "gini")} if comparable else {}
    old_assignments = {row["participant"]: row["resource"] for row in before.get("assignments", [])}
    new_assignments = {row["participant"]: row["resource"] for row in after.get("assignments", [])}
    reassignments = [{"participant": name, "from": old_assignments.get(name), "to": new_assignments.get(name)}
                     for name in dict.fromkeys([*old_assignments, *new_assignments])
                     if old_assignments.get(name) != new_assignments.get(name)] if comparable else []
    return {"status": "preview", "can_apply": after["status"] == "optimal",
            "changes": changes, "before": before, "after": after,
            "metric_deltas": deltas, "reassignments": reassignments,
            "same_population": baseline.get("participants", []) == candidate.get("participants", [])}
