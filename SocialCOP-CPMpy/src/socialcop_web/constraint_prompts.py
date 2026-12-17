"""Versioned few-shot examples for the local constraint translator."""
import json
import re

PROMPT_VERSION = "constraint-v4"


def conditional_requirement(question):
    """Detect necessary conditions as well as ordinary leading conditionals."""
    if re.search(r'genau dann|dann und nur dann|if and only if', question, re.I):
        return False  # Equivalence needs both directions, not one implication.
    return bool(re.match(r'\s*(wenn|falls|sofern|if|only if)\b', question, re.I)
                or re.search(r'\bnur\b[^.!?;]*\bwenn\b|\bonly if\b|\bsetzt voraus\b', question, re.I))


def examples(question):
    catalog = {
        "projects": ["Projekt Rot", "Projekt Blau"],
        "slots": [{"name": f"{platform} KW {week}", "platform": platform,
                   "week_index": week - 20, "week_label": f"KW {week}"}
                  for platform in ("Labor", "Fahrzeug") for week in (20, 21)],
    }
    def num(n): return {"op": "int", "value": n}
    def week(project): return {"op": "week", "project": project}
    def utility(project): return {"op": "utility", "project": project}
    def assigned(): return {"op": "assigned", "project": "Projekt Rot", "resources": ["Labor KW 21"]}
    def cmp(op, left, right): return {"op": op, "left": left, "right": right}
    samples = [
        (r"nur\b.*\bwenn|only if", "Projekt Rot darf Labor KW 21 nur erhalten, wenn Projekt Blau vorher stattfindet.", {"op": "implies", "if": assigned(), "then": cmp("lt", week("Projekt Blau"), week("Projekt Rot"))}),
        (r"nur\b.*\bwenn|only if", "Nur wenn Projekt Blau vor Projekt Rot stattfindet, darf Projekt Rot Labor KW 21 erhalten.", {"op": "implies", "if": assigned(), "then": cmp("lt", week("Projekt Blau"), week("Projekt Rot"))}),
        (r"genau|anzahl", "Genau ein Projekt muss insgesamt Labor nutzen, unabhaengig von der Woche.", cmp("eq", {"op": "count", "projects": catalog["projects"], "resources": ["Labor KW 20", "Labor KW 21"]}, num(1))),
        (r"genau|anzahl", "Die Anzahl der Projekte auf Fahrzeug ueber den ganzen Planungshorizont muss genau zwei sein.", cmp("eq", {"op": "count", "projects": catalog["projects"], "resources": ["Fahrzeug KW 20", "Fahrzeug KW 21"]}, num(2))),
        (r"nicht|verbot", "Projekt Rot darf Labor in KW 21 nicht nutzen.", {"op": "not", "arg": assigned()}),
        (r"mindestens|eignung|bewertung", "Nur Projekt Rot muss mindestens Eignung 6 erhalten.", cmp("ge", utility("Projekt Rot"), num(6))),
        (r"vor|nach|frueher|fr?her", "Projekt Blau muss vor Projekt Rot stattfinden.", cmp("lt", week("Projekt Blau"), week("Projekt Rot"))),
        (r"derselben|gleichen|gleichzeitig", "Projekt Rot und Projekt Blau duerfen nicht in derselben Woche stattfinden.", cmp("ne", week("Projekt Rot"), week("Projekt Blau"))),
        (r"wenn|falls|sofern", "Wenn Projekt Rot Labor in KW 21 nutzt, muss Projekt Blau vorher stattfinden.", {"op": "implies", "if": assigned(), "then": cmp("lt", week("Projekt Blau"), week("Projekt Rot"))}),
        (r"hoechstens|h?chstens|anzahl|maximal", "Maximal ein Projekt darf Labor nutzen, in beliebiger Woche.", cmp("le", {"op": "count", "projects": catalog["projects"], "resources": ["Labor KW 20", "Labor KW 21"]}, num(1))),
        (r"alle|beide|jedes", "Alle Projekte brauchen mindestens Eignung 6.", {"op": "forall", "projects": catalog["projects"], "body": cmp("ge", utility("$project"), num(6))}),
        (r"mitarbeiter|budget|stunden|dauer", "Projekt Rot braucht zwei Mitarbeiter.", None),
        (r"erhalten|erhaelt|erhält|zuweis|nutzt|nutzen", "Projekt Rot muss Labor in KW 21 erhalten.", assigned()),
    ]
    relevant = [pair for pair in enumerate(samples) if re.search(pair[1][0], question, re.I)]
    ranked = sorted(relevant, key=lambda pair: -len(re.findall(pair[1][0], question.casefold())))
    messages = []
    for _, (_, text, expression) in ranked[:2]:
        messages.extend([
            {"role": "user", "content": json.dumps({"catalog": catalog, "requirement": text}, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps({"expression": expression, "clarification": "Mitarbeiter sind keine Variable des Modells. Welche Zuweisungsbedingung meinst du?" if expression is None else None}, ensure_ascii=False)},
        ])
    return messages


def output_schema(scenario, conditional=False):
    """Constrain generated syntax, while the compiler still checks types and names."""
    project = {"type": "string", "enum": [p["name"] for p in scenario["participants"]] + ["$project"]}
    projects = {"type": "array", "minItems": 1, "maxItems": len(scenario["participants"]),
                "items": {"type": "string", "enum": [p["name"] for p in scenario["participants"]]}}
    resources = {"type": "array", "minItems": 1, "maxItems": len(scenario["resources"]),
                 "items": {"type": "string", "enum": [r["name"] for r in scenario["resources"]]}}
    boolean = {"$ref": "#/$defs/boolean"}
    integer = {"$ref": "#/$defs/integer"}
    def node(ops, **fields):
        return {"type": "object", "additionalProperties": False,
                "properties": {"op": {"type": "string", "enum": ops}, **fields},
                "required": ["op", *fields]}
    implication = node(["implies"], **{"if": boolean, "then": boolean})
    definitions = {
        "boolean": {"anyOf": [
            node(["assigned"], project=project, resources=resources),
            node(["eq", "ne", "lt", "le", "gt", "ge"], left=integer, right=integer),
            node(["and", "or"], args={"type": "array", "minItems": 1, "maxItems": 50, "items": boolean}),
            node(["not"], arg=boolean), implication,
            node(["forall", "exists"], projects=projects, body=boolean),
        ]},
        "integer": {"anyOf": [
            node(["int"], value={"type": "integer", "minimum": -10000, "maximum": 10000}),
            node(["week", "utility"], project=project),
            node(["count"], projects=projects, resources=resources),
            node(["sum"], args={"type": "array", "minItems": 1, "maxItems": 50, "items": integer}),
        ]},
    }
    # A leading conditional must remain an implication, not a conjunction.
    if conditional:
        implication["properties"]["op"] = {"const": "implies"}
    return {"type": "object", "$defs": definitions, "additionalProperties": False,
            "required": ["expression", "clarification"], "properties": {
                "expression": {"anyOf": [{"type": "null"}, implication if conditional else boolean]},
                "clarification": {"type": ["string", "null"]}}}
