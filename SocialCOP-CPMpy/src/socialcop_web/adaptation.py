"""Preview user-driven revisions of the supported allocation model.

Inputs are declarative scenarios, never generated Python. Neither input is
mutated. A client explicitly adopts a feasible candidate after reviewing it.
"""
from copy import deepcopy

from .solver import solve_allocation
from .intent_rules import intent_effects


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
        "project_groups": ("Gruppen und Mitgliedschaften", []),
    }
    changes = [{"field": field, "label": label,
                "before": deepcopy(baseline.get(field, default)),
                "after": deepcopy(candidate.get(field, default))}
               for field, (label, default) in fields.items()
               if baseline.get(field, default) != candidate.get(field, default)]
    comparable = (before["status"] == after["status"] == "optimal"
                  and before.get('metric_scope', 'participant') == after.get('metric_scope', 'participant')
                  and baseline.get('planning', {}).get('days') == candidate.get('planning', {}).get('days'))
    deltas = {key: after["metrics"][key] - before["metrics"][key]
              for key in ("utilitarian", "rawls", "envy_pairs", "gini")} if comparable else {}
    old_assignments = {(row['participant'], row.get('day')): row['resource'] for row in before.get('assignments', [])}
    new_assignments = {(row['participant'], row.get('day')): row['resource'] for row in after.get('assignments', [])}
    reassignments = [{"participant": key[0], **({'day': key[1]} if key[1] is not None else {}),
                      "from": old_assignments.get(key), "to": new_assignments.get(key)}
                     for key in dict.fromkeys([*old_assignments, *new_assignments])
                     if old_assignments.get(key) != new_assignments.get(key)] if comparable else []
    return {"status": "preview", "can_apply": after["status"] == "optimal",
            "intent_effects": intent_effects(baseline, candidate),
            "changes": changes, "before": before, "after": after,
            "metric_deltas": deltas, "reassignments": reassignments, 'metrics_comparable': comparable,
            "same_population": baseline.get("participants", []) == candidate.get("participants", [])}
