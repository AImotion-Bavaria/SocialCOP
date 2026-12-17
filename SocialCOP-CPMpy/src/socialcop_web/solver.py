"""CPMpy model and explainability helpers for the web demonstrator."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import mul
from typing import Any

from cpmpy import Model, all as cp_all, boolvar, min as cp_min

from socialcop_cpmpy import mcs, mus
from socialcop_cpmpy.social import envy_free_constraints
from .constraints import compile_rules


@dataclass(frozen=True)
class ConstraintGroup:
    key: str
    description: str
    constraints: tuple[Any, ...]


def _validate(payload: dict[str, Any]) -> None:
    participants = payload.get("participants")
    resources = payload.get("resources")
    if not isinstance(participants, list) or not participants:
        raise ValueError("Mindestens eine Person wird benötigt.")
    if not isinstance(resources, list) or not resources:
        raise ValueError("Mindestens eine Ressource wird benötigt.")
    if len(participants) > 50 or len(resources) > 500:
        raise ValueError("Der Prototyp unterstützt höchstens 50 Projekte und 500 Ressourcen-Zeitfenster.")
    resource_count = len(resources)
    groups = payload.get('project_groups', [])
    names = [p.get('name') for p in participants]
    if not isinstance(groups, list) or len(groups) > 50:
        raise ValueError('Höchstens 50 Projektgruppen sind erlaubt.')
    seen = set()
    for group in groups:
        if not isinstance(group, dict) or set(group) != {'name', 'projects'}:
            raise ValueError('Eine Projektgruppe braucht name und projects.')
        name, members = group['name'], group['projects']
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100 or name.casefold() in seen:
            raise ValueError('Projektgruppen brauchen eindeutige Namen mit 1 bis 100 Zeichen.')
        seen.add(name.casefold())
        if not isinstance(members, list) or any(not isinstance(member, str) or names.count(member) != 1 for member in members) or len(set(members)) != len(members):
            raise ValueError('Eine Gruppe darf nur eindeutige vorhandene Projekte enthalten.')
    for resource in resources:
        if not str(resource.get("name", "")).strip():
            raise ValueError("Jede Ressource benötigt einen Namen.")
        capacity = resource.get("capacity")
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 0:
            raise ValueError("Kapazitäten müssen nichtnegative ganze Zahlen sein.")
    for participant in participants:
        if not str(participant.get("name", "")).strip():
            raise ValueError("Jede Person benötigt einen Namen.")
        preferences = participant.get("preferences")
        if not isinstance(preferences, list) or len(preferences) != resource_count:
            raise ValueError("Jede Person benötigt genau eine Bewertung pro Ressource.")
        if any(not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 10 for v in preferences):
            raise ValueError("Bewertungen müssen ganze Zahlen zwischen 0 und 10 sein.")
    objective = payload.get("objective", "utilitarian")
    if objective not in {"utilitarian", "rawls", "nash", "leximin"}:
        raise ValueError("Unbekanntes Fairnessziel.")


def _build(payload: dict[str, Any]) -> tuple[Any, list[Any], list[list[Any]], list[ConstraintGroup]]:
    from .daily import day_slots, build_daily
    if day_slots(payload) is not None:
        return build_daily(payload, ConstraintGroup)
    participants = payload["participants"]
    resources = payload["resources"]
    assigned = boolvar(shape=(len(participants), len(resources)), name="assigned")
    groups: list[ConstraintGroup] = []

    for i, participant in enumerate(participants):
        groups.append(ConstraintGroup(
            f"assignment:{i}",
            f"{participant['name']} muss genau eine Ressource erhalten.",
            (sum(assigned[i, :]) == 1,),
        ))
    for j, resource in enumerate(resources):
        groups.append(ConstraintGroup(
            f"capacity:{j}",
            f"{resource['name']} hat nur {resource['capacity']} verfügbare Plätze.",
            (sum(assigned[:, j]) <= resource["capacity"],),
        ))
        if "planning" in payload:
            groups.append(ConstraintGroup(
                f"exclusive-slot:{j}",
                f"{resource['name']} darf pro Kalenderwoche nur ein Projekt erhalten.",
                (sum(assigned[:, j]) <= 1,),
            ))

    # In the OSIRIS-X scenario, rating 0 marks technical incompatibility.
    for i, participant in enumerate(participants):
        for j, preference in enumerate(participant["preferences"]):
            if preference == 0:
                groups.append(ConstraintGroup(
                    f"compatibility:{i}:{j}",
                    f"{resources[j]['name']} ist für {participant['name']} technisch oder zeitlich nicht kompatibel.",
                    (assigned[i, j] == 0,),
                ))

    for lock in payload.get("locks", []):
        i, j = lock.get("participant"), lock.get("resource")
        if not isinstance(i, int) or not isinstance(j, int):
            raise ValueError("Fixierte Zuweisungen müssen gültige Indizes enthalten.")
        if not 0 <= i < len(participants) or not 0 <= j < len(resources):
            raise ValueError("Eine fixierte Zuweisung verweist auf einen unbekannten Eintrag.")
        groups.append(ConstraintGroup(
            f"lock:{i}:{j}",
            f"{participants[i]['name']} ist fest auf {resources[j]['name']} gesetzt.",
            (assigned[i, j] == 1,),
        ))

    groups.extend(ConstraintGroup(*rule) for rule in compile_rules(payload, assigned))
    preferences = [participant["preferences"] for participant in participants]
    utilities = [
        sum(preferences[i][j] * assigned[i, j] for j in range(len(resources)))
        for i in range(len(participants))
    ]
    shares = [
        [
            sum(preferences[i][r] * assigned[j, r] for r in range(len(resources)))
            for j in range(len(participants))
        ]
        for i in range(len(participants))
    ]

    minimum = payload.get("minimum_utility", 0)
    if not isinstance(minimum, int) or isinstance(minimum, bool) or not 0 <= minimum <= 10:
        raise ValueError("Die Mindestzufriedenheit muss zwischen 0 und 10 liegen.")
    if minimum:
        groups.append(ConstraintGroup(
            "minimum-utility",
            f"Alle Personen müssen mindestens eine Zufriedenheit von {minimum} erreichen.",
            tuple(utility >= minimum for utility in utilities),
        ))
    if payload.get("envy_free", False):
        groups.append(ConstraintGroup(
            "envy-free",
            "Niemand darf die Zuweisung einer anderen Person bevorzugen.",
            tuple(envy_free_constraints(shares)),
        ))
    return assigned, utilities, shares, groups


def _constraints(groups: list[ConstraintGroup]) -> list[Any]:
    return [constraint for group in groups for constraint in group.constraints]


def _constraint_priority(group):
    kind = group.key.split(":", 1)[0]
    if kind in {"minimum-utility", "envy-free"}:
        return "fair"
    if kind in {"custom", "lock"}:
        return "soft"
    return "hard"


def _explanation_inputs(groups):
    selectors = boolvar(shape=(len(groups),), name="explain_rule")
    by_selector = dict(zip(selectors, groups))
    candidates = {"soft": [], "fair": [], "hard": []}
    for selector, group in by_selector.items():
        candidates[_constraint_priority(group)].append(selector)
    definitions = [selector.implies(cp_all(group.constraints)) for selector, group in by_selector.items()]
    return candidates["soft"], candidates["fair"], candidates["hard"], definitions, by_selector


def constraint_overview(payload):
    """Describe the constraint groups used by the current solver model."""
    _, _, _, _, groups = build_model(payload)
    overview = {"soft": [], "fair": [], "hard": []}
    for group in groups:
        overview[_constraint_priority(group)].append({"id": group.key, "description": group.description})
    return overview


def _minimal_conflict(groups: list[ConstraintGroup]) -> list[dict[str, str]]:
    """Find a layered MUS and include the fixed rules that witness the conflict."""
    soft, fair, hard, definitions, by_selector = _explanation_inputs(groups)
    fixed = definitions + hard
    core = mus(soft, fair, fixed)
    background = hard + fair if Model(fixed + fair).solve(solver="ortools") else hard
    conflict = set(core + mus(background, [], definitions + core))
    return [
        {"id": group.key, "description": group.description}
        for selector, group in by_selector.items() if selector in conflict
    ]


def _objective(model: Model, objective: str, utilities: list[Any]) -> None:
    if objective == "utilitarian":
        model.maximize(sum(utilities))
    elif objective == "rawls":
        model.maximize(cp_min(utilities))
    elif objective == "nash":
        model.maximize(reduce(mul, utilities))
    else:
        base = len(utilities) + 1
        model.maximize(sum(
            (utility >= threshold) * (base ** (10 - threshold))
            for utility in utilities
            for threshold in range(1, 11)
        ))


def _metric_values(values: list[int], preferences: list[list[int]] | None = None) -> dict[str, Any]:
    product = 1
    for value in values:
        product *= value
    mean = sum(values) / len(values)
    gini = 0.0 if mean == 0 else sum(abs(a - b) for a in values for b in values) / (2 * len(values) ** 2 * mean)
    metrics: dict[str, Any] = {
        "utilitarian": sum(values),
        "rawls": min(values),
        "nash": product,
        "leximin": sorted(values),
        "gini": round(gini, 3),
    }
    if preferences is not None:
        thresholds = [sum(row) / len(values) for row in preferences]
        metrics["proportional"] = sum(value >= threshold for value, threshold in zip(values, thresholds))
        metrics["proportional_total"] = len(values)
    return metrics


def _objective_value(objective: str, metrics: dict[str, Any]) -> int:
    if objective != "leximin":
        return int(metrics[objective])
    values = metrics["leximin"]
    base = len(values) + 1
    return sum(base ** (10 - threshold) for value in values for threshold in range(1, value + 1))


def _minimal_correction(groups: list[ConstraintGroup]) -> list[dict[str, str]]:
    """Find a correction with technical rules and the requested outcome fixed."""
    soft, fair, hard, definitions, by_selector = _explanation_inputs(groups)
    fixed = definitions + hard
    if not Model(fixed).solve(solver="ortools"):
        return []
    correction = set(mcs(soft, fair, fixed))
    return [
        {"id": group.key, "description": group.description}
        for selector, group in by_selector.items() if selector in correction
    ]


def build_model(payload: dict[str, Any]) -> tuple[Model, Any, list[Any], list[list[Any]], list[ConstraintGroup]]:
    """Build the same CPMpy model for solving and native model export."""
    _validate(payload)
    from .intent_rules import review_intents, IntentReviewRequired
    reviews = review_intents(payload)
    if any(review['status'] != 'equivalent_in_context' for review in reviews):
        raise IntentReviewRequired(reviews)
    assigned, utilities, shares, groups = _build(payload)
    model = Model(_constraints(groups))
    _objective(model, payload.get("objective", "utilitarian"), utilities)
    return model, assigned, utilities, shares, groups


def solve_allocation(payload: dict[str, Any]) -> dict[str, Any]:
    """Solve an allocation and return metrics plus stakeholder-facing explanations."""
    from .intent_rules import IntentReviewRequired
    try:
        model, assigned, utilities, shares, groups = build_model(payload)
    except IntentReviewRequired as exc:
        return {'status': 'needs_clarification', 'message': str(exc), 'intent_reviews': exc.reviews}

    if not model.solve(solver="ortools"):
        return {
            "status": "infeasible",
            "message": "Die gewählten Anforderungen können nicht gleichzeitig erfüllt werden.",
            "conflict": _minimal_conflict(groups),
            "correction_set": _minimal_correction(groups),
        }

    participants = payload["participants"]
    resources = payload["resources"]
    matrix = [[bool(assigned[i, j].value()) for j in range(len(resources))] for i in range(len(participants))]
    if payload.get('planning', {}).get('mode') == 'daily':
        from .daily import daily_result
        return daily_result(payload, matrix, _metric_values, groups)
    utility_values = [int(utility.value()) for utility in utilities]
    preferences = [participant["preferences"] for participant in participants]
    original_metrics = _metric_values(utility_values, preferences)
    resource_for = [row.index(True) for row in matrix]
    loads = [sum(matrix[i][j] for i in range(len(participants))) for j in range(len(resources))]
    envy_pairs = [
        {
            "from": participants[i]["name"],
            "to": participants[j]["name"],
            "difference": participants[i]["preferences"][resource_for[j]] - utility_values[i],
        }
        for i in range(len(participants))
        for j in range(len(participants))
        if i != j and participants[i]["preferences"][resource_for[j]] > utility_values[i]
    ]

    assignments = []
    objective_label = {
        "utilitarian": "möglichst hohe Gesamtzufriedenheit",
        "rawls": "Schutz der am wenigsten zufriedenen Person",
        "nash": "ausgewogener Kompromiss",
        "leximin": "lexikografische Verbesserung der Schlechtestgestellten",
    }[payload.get("objective", "utilitarian")]
    for i, participant in enumerate(participants):
        selected = resource_for[i]
        alternatives = []
        if payload.get("explain", True) is False:
            assignments.append({
                "participant": participant["name"],
                "resource": resources[selected]["name"],
                "utility": utility_values[i],
                "explanation": "",
                "alternatives": [],
            })
            continue
        for j, resource in enumerate(resources):
            if j == selected:
                continue
            counterfactual_group = ConstraintGroup(
                f"counterfactual:{i}:{j}",
                f"Angenommener Wunsch: {participant['name']} soll {resource['name']} erhalten.",
                (assigned[i, j] == 1,),
            )
            counterfactual_groups = groups + [counterfactual_group]
            forced_model = Model(_constraints(counterfactual_groups))
            _objective(forced_model, payload.get("objective", "utilitarian"), utilities)
            feasible = bool(forced_model.solve(solver="ortools"))
            if not feasible:
                alternatives.append({
                    "resource": resource["name"],
                    "utility_change": participant["preferences"][j] - utility_values[i],
                    "feasible": False,
                    "explanation_type": "mus",
                    "conflict": _minimal_conflict(counterfactual_groups),
                    "explanation": "Dieser Wunsch ist unmöglich. Die aufgeführten Regeln bilden zusammen eine minimale Konfliktmenge (MUS).",
                })
                continue

            alternative_matrix = [
                [bool(assigned[p, r].value()) for r in range(len(resources))]
                for p in range(len(participants))
            ]
            alternative_resources = [row.index(True) for row in alternative_matrix]
            alternative_utilities = [int(utility.value()) for utility in utilities]
            alternative_metrics = _metric_values(alternative_utilities, preferences)
            changed = [
                {
                    "participant": participants[p]["name"],
                    "from": resources[resource_for[p]]["name"],
                    "to": resources[alternative_resources[p]]["name"],
                }
                for p in range(len(participants))
                if resource_for[p] != alternative_resources[p]
            ]
            objective = payload.get("objective", "utilitarian")
            objective_change = _objective_value(objective, alternative_metrics) - _objective_value(objective, original_metrics)
            alternatives.append({
                "resource": resource["name"],
                "utility_change": participant["preferences"][j] - utility_values[i],
                "feasible": True,
                "explanation_type": "counterfactual",
                "objective": objective,
                "objective_change": objective_change,
                "metrics": alternative_metrics,
                "reassignments": changed,
                "explanation": (
                    "Diese Gegenwelt ist zulässig. Sie zeigt die bestmögliche Verteilung, "
                    "wenn der gewünschte Platz fest vorgegeben wird."
                ),
            })
        assignments.append({
            "participant": participant["name"],
            "resource": resources[selected]["name"],
            "utility": utility_values[i],
            "explanation": (
                f"{participant['name']} erhält {resources[selected]['name']} "
                f"(Bewertung {utility_values[i]}/10). Die Zuweisung erfüllt alle aktiven "
                f"Kapazitäts- und Fairnessbedingungen. Gewähltes Ziel: {objective_label}.") ,
            "alternatives": alternatives,
        })

    return {
        "status": "optimal",
        "assignments": assignments,
        "applied_constraints": [{"id": group.key, "description": group.description}
                                for group in groups if group.key.startswith("custom:")],
        "metrics": {**original_metrics, "envy_pairs": len(envy_pairs)},
        "envy": envy_pairs,
        "resource_loads": [
            {"resource": resource["name"], "used": loads[j], "capacity": resource["capacity"]}
            for j, resource in enumerate(resources)
        ],
    }
