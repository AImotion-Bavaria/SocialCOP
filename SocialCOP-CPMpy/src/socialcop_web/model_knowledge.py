"""Build a scenario-scoped, factual knowledge snapshot for rule translation."""
from copy import deepcopy
import re
import unicodedata


def knowledge_snapshot(scenario):
    daily = scenario.get("planning", {}).get("mode") == "daily"
    if daily:
        semantics = ("Jede Person erhaelt pro Planungstag genau eine Ressource. "
                     "week ist nicht verfuegbar; utility summiert Bewertungen ueber alle Tage. "
                     "Einzelne Tage anhand der Slotdaten unterscheiden.")
    else:
        semantics = ("Jedes Projekt erhaelt genau einen Slot. Zeitvergleiche nutzen "
                     "week_index; Kalenderwochen anhand der Slotdaten aufloesen.")
    return {
        "projects": [p["name"] for p in scenario["participants"]],
        "project_groups": deepcopy(scenario.get("project_groups", [])),
        "slots": [{key: r[key] for key in ("name", "platform", "week_index", "week_label", "date", "day", "capacity") if key in r}
                  for r in scenario["resources"]],
        "planning": deepcopy(scenario.get("planning", {})),
        "semantics": semantics,
        "existing_constraints": deepcopy(scenario.get("custom_constraints", [])),
        "domain_knowledge": scenario.get("domain_knowledge", ""),
        "documentation": scenario.get("documentation", []),
    }


_REFERENCE_FIELDS = {
    "participant": "project", "project": "project", "projects": "project",
    "group": "group", "platform": "platform", "resources": "slot",
}

_SIL_PROJECT = ("project", "DigitalCar")
_SIL_PLATFORM = ("platform", "SIL-Testumgebung")
_VEHICLE_PLATFORM = ("platform", "Versuchsträger A")
_PLANNING_GUIDANCE = ("guidance", "SIL-Freigabe vor dem Fahrzeugtest")
_SIL_RELEASE = ("activity", "SIL-Freigabe")
_VEHICLE_TEST = ("activity", "Fahrzeugtest")
_EXAMPLE_SOURCE = ("source", "Beispielvorgabe für DigitalCar")

_SIL_EXAMPLE = {
    "title": _PLANNING_GUIDANCE[1],
    "description": "Für DigitalCar muss die SIL-Freigabe vor dem Fahrzeugtest abgeschlossen sein.",
    "source": "Synthetische Beispielvorgabe für das SocialCOP-Szenario",
    "scope_question": "Muss die Freigabe in einer früheren Kalenderwoche liegen oder reicht ein früherer Termin in derselben Woche?",
    "model_note": "Die Vorgabe dient als Kontext. Für eine Prüfung der Reihenfolge braucht CPMpy zwei getrennt modellierte Aktivitäten und eine festgelegte Zeitauflösung.",
}


def _references(value):
    if isinstance(value, dict):
        for field, child in value.items():
            if field in _REFERENCE_FIELDS:
                names = child if isinstance(child, list) else [child]
                yield from ((_REFERENCE_FIELDS[field], name) for name in names if isinstance(name, str))
            yield from _references(child)
    elif isinstance(value, list):
        for child in value:
            yield from _references(child)


def _normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _entity_links(scenario):
    links = {}
    for participant in scenario["participants"]:
        links["project", participant["name"]] = []
    for group in scenario.get("project_groups", []):
        links["group", group["name"]] = [("project", name) for name in group["projects"]]
    for slot in scenario["resources"]:
        entity = ("slot", slot["name"])
        links[entity] = [
            (kind, slot[field]) for kind, field in (("day", "day"), ("week", "week_label"))
            if slot.get(field)
        ]
        if slot.get("platform"):
            links.setdefault(("platform", slot["platform"]), []).append(entity)
    return links


def _rule_references(rule, links):
    return set(_references(rule)) & links.keys()


def _contains_week_reference(value):
    if isinstance(value, dict):
        return value.get("op") == "week" or any(_contains_week_reference(child) for child in value.values())
    return isinstance(value, list) and any(_contains_week_reference(child) for child in value)


def constraint_scope(scenario, rule):
    """Describe the scope present in the validated rule."""
    links = _entity_links(scenario)
    references = _rule_references(rule, links)
    groups = sorted(name for kind, name in references if kind == "group")
    projects = sorted(name for kind, name in references if kind == "project")
    if rule.get("scope") == "dynamic":
        projects = sorted(child[1] for group in groups for child in links["group", group])
    slots = sorted(name for kind, name in references if kind == "slot")
    platforms = {name for kind, name in references if kind == "platform"}
    platforms.update(slot["platform"] for slot in scenario["resources"] if slot["name"] in slots and slot.get("platform"))
    return {
        "projects": projects,
        "groups": groups,
        "platforms": sorted(platforms),
        "slots": slots,
        "scope": rule.get("scope") or ("week_comparison" if _contains_week_reference(rule) else None),
        "all_projects": rule.get("kind") == "platform_count",
    }


def _has_sil_example(links):
    return all(entity in links for entity in (_SIL_PROJECT, _SIL_PLATFORM, _VEHICLE_PLATFORM))


def _sil_planning_knowledge(links, selected, text):
    if not _has_sil_example(links):
        return []
    mentions_activity = any(_normalize(term[1]) in text for term in (_SIL_RELEASE, _VEHICLE_TEST))
    mentions_allocation = _SIL_PROJECT in selected and bool({_SIL_PLATFORM, _VEHICLE_PLATFORM} & selected)
    return [_SIL_EXAMPLE.copy()] if mentions_activity or mentions_allocation else []


def knowledge_graph(scenario, documents=(), document_links=None):
    """Expose scenario references and planning knowledge used during translation."""
    from .constraints import describe_rule

    links = _entity_links(scenario)
    nodes = set(links)
    for children in links.values():
        nodes.update(children)
    result = {
        "nodes": [{"key": entity, "label": entity[1]} for entity in sorted(nodes)],
        "edges": [(entity, child) for entity, children in links.items() for child in children],
    }
    for index, rule in enumerate(scenario.get("custom_constraints", [])):
        key = ("rule", f"custom:{index}")
        result["nodes"].append({
            "key": key, "label": f"Regel {index + 1}",
            "description": describe_rule(rule, scenario),
        })
        result["edges"].extend((key, target) for target in sorted(_rule_references(rule, links)))
    if _has_sil_example(links):
        result["nodes"].extend([
            {"key": _PLANNING_GUIDANCE, "label": _SIL_EXAMPLE["title"],
             "description": " ".join(_SIL_EXAMPLE[field] for field in ("description", "scope_question", "model_note"))},
            {"key": _SIL_RELEASE, "label": _SIL_RELEASE[1], "description": "Voraussetzung für den Fahrzeugtest."},
            {"key": _VEHICLE_TEST, "label": _VEHICLE_TEST[1], "description": "Beginnt nach der SIL-Freigabe."},
            {"key": _EXAMPLE_SOURCE, "label": _EXAMPLE_SOURCE[1], "description": _SIL_EXAMPLE["source"]},
        ])
        result["edges"].extend([
            (_PLANNING_GUIDANCE, _SIL_PROJECT, "Gilt für"),
            (_PLANNING_GUIDANCE, _VEHICLE_TEST, "Betrifft"),
            (_PLANNING_GUIDANCE, _EXAMPLE_SOURCE, "Quelle"),
            (_VEHICLE_TEST, _SIL_RELEASE, "Setzt voraus"),
            (_VEHICLE_TEST, _VEHICLE_PLATFORM, "Findet statt auf"),
            (_SIL_RELEASE, _SIL_PLATFORM, "Erfolgt auf"),
        ])
    for document in documents:
        key = ("document", document["id"])
        text = document["text"]
        result["nodes"].append({"key": key, "label": document["title"],
                                "description": text[:1000], "filename": document["filename"]})
        references = _mentioned_entities(links, _normalize(text))
        result["edges"].extend((key, target, "Erwähnt") for target in sorted(references))
        result["edges"].extend((key, ("document", target), "Verlinkt")
                               for target in (document_links or {}).get(document["id"], ()))
        if document["id"] == "example:planungswissen" and _has_sil_example(links):
            result["edges"].append((_PLANNING_GUIDANCE, key, "Dokumentiert in"))
    return result


def add_constraint_nodes(graph, scenario, constraints):
    """Include solver constraints while keeping per-slot and per-day groups inspectable."""
    for priority, titles in (
        ("fair", {"minimum-utility": "Mindesteignung", "envy-free": "Neidfreiheit"}),
        ("hard", {"assignment": "Zuweisung", "capacity": "Kapazität", "compatibility": "Kompatibilität",
                  "exclusive-slot": "Exklusive Zeitfenster", "utility": "Eignungsberechnung"}),
    ):
        active_kinds = {rule["id"].partition(":")[0] for rule in constraints[priority]}
        for kind in sorted(active_kinds):
            key = (priority, kind)
            graph["nodes"].append({"key": key, "label": titles.get(kind, kind)})
            target_kind = "platform" if kind in {"capacity", "exclusive-slot"} else "project"
            targets = [node["key"] for node in graph["nodes"] if node["key"][0] == target_kind]
            if priority == "hard" and target_kind == "project":
                indices = {int(rule["id"].split(":")[1]) for rule in constraints[priority]
                           if rule["id"].startswith(kind + ":")}
                targets = [("project", person["name"]) for index, person in enumerate(scenario["participants"])
                           if index in indices]
            elif not targets and target_kind == "platform":
                targets = [node["key"] for node in graph["nodes"] if node["key"][0] == "slot"]
            graph["edges"].extend((key, target, "Gilt für") for target in targets)

    daily = scenario.get("planning", {}).get("mode") == "daily"
    for rule in constraints["soft"]:
        if not rule["id"].startswith("lock:"):
            continue
        indices = [int(value) for value in rule["id"].split(":")[1:]]
        if daily:
            lock = scenario["locks"][indices[0]]
            participant, resource = lock["participant"], lock["resource"]
        else:
            participant, resource = indices
        project = scenario["participants"][participant]["name"]
        slot = scenario["resources"][resource]["name"]
        key = ("lock", rule["id"])
        graph["nodes"].append({"key": key, "label": f"Fixierung · {project}", "description": rule["description"]})
        graph["edges"].extend(((key, ("project", project), "Fixiert"), (key, ("slot", slot), "Auf Zeitfenster")))


def _mentioned_entities(links, text):
    return {
        entity for entity in links
        if re.search(r"(?<!\w)" + re.escape(_normalize(entity[1])) + r"(?!\w)", text)
    }


def rule_context(scenario, requirement, *, candidate=None):
    """Find scenario entities and existing rules linked to the requirement."""
    links = _entity_links(scenario)

    text = _normalize(requirement)
    selected = _mentioned_entities(links, text)
    if candidate is not None:
        selected.update(_rule_references(candidate, links))
    covered = selected | {child for entity in selected for child in links[entity]}

    related_rules = []
    for index, rule in enumerate(scenario.get("custom_constraints", [])):
        references = _rule_references(rule, links)
        rule_coverage = references | {
            child for entity in references for child in links[entity]
            if child[0] in ("project", "slot") and not (entity[0] == "group" and rule.get("scope") == "snapshot")
        }
        if covered & rule_coverage:
            related_rules.append({
                "id": f"custom:{index}",
                "references": [list(entity) for entity in sorted(references)],
                "rule": deepcopy(rule),
            })

    return {
        "matches": [list(entity) for entity in sorted(selected)],
        "links": [[list(entity), list(child)] for entity in sorted(covered) if entity in links for child in links[entity]],
        "related_rules": related_rules,
        "planning_knowledge": _sil_planning_knowledge(links, selected, text),
    }
