"""Validated rule language translated to CPMpy expressions, never Python code."""
from .expressions import compile_expression
from .intent_rules import resolve_intent, describe_intent


def rule_schema(payload):
    """Separate variants prevent the language model from mixing unrelated fields."""
    project = {"type": "string", "enum": list(dict.fromkeys(p["name"] for p in payload["participants"]))}
    slots = {"type": "array", "minItems": 1, "maxItems": len(payload["resources"]), "uniqueItems": True, "items": {
        "type": "string", "enum": list(dict.fromkeys(r["name"] for r in payload["resources"]))}}

    def variant(kind, participant, resources, minimum):
        return {"type": "object", "additionalProperties": False,
                "properties": {"type": {"const": kind}, "participant": participant,
                               "resources": resources, "minimum": minimum},
                "required": ["type", "participant", "resources", "minimum"]}

    return {"anyOf": [
        variant("require", project, slots, {"type": "null"}),
        variant("forbid", project, slots, {"type": "null"}),
        variant("minimum_utility", project, {"type": "array", "maxItems": 0, "items": {"type": "string"}},
                {"type": "integer", "minimum": 0, "maximum": 10}),
        variant("clarify", {"type": "null"}, {"type": "array", "maxItems": 0, "items": {"type": "string"}}, {"type": "null"}),
    ]}


def validate_rule(rule, payload):
    if isinstance(rule, dict) and rule.get('type') == 'intent':
        validate_rule(resolve_intent(rule, payload), payload)
        return rule
    if isinstance(rule, dict) and rule.get("type") == "expression":
        if set(rule) != {"type", "expression"}:
            raise ValueError("Eine flexible Regel braucht genau type und expression.")
        compile_expression(rule["expression"], payload)
        return rule
    if not isinstance(rule, dict) or set(rule) != {"type", "participant", "resources", "minimum"}:
        raise ValueError("Eine Regel braucht type, participant, resources und minimum.")
    kind = rule["type"]
    if kind not in ("require", "forbid", "minimum_utility"):
        raise ValueError("Unterstuetzt: erlaubte Zeitfenster, verbotene Zeitfenster, Mindestbewertung.")
    names = [p["name"] for p in payload["participants"]]
    if not isinstance(rule["participant"], str) or names.count(rule["participant"]) != 1:
        raise ValueError("Die Regel muss genau ein bekanntes Projekt benennen.")
    resources = rule["resources"]
    if not isinstance(resources, list) or any(not isinstance(r, str) for r in resources):
        raise ValueError("Zeitfenster muessen eine Liste bekannter Namen sein.")
    if len(set(resources)) != len(resources):
        raise ValueError("Zeitfenster duerfen nicht doppelt vorkommen.")
    catalog = [r["name"] for r in payload["resources"]]
    if any(catalog.count(r) != 1 for r in resources):
        raise ValueError("Unbekanntes oder mehrdeutiges Plattform-Zeitfenster.")
    if kind == "minimum_utility":
        if resources or type(rule["minimum"]) is not int or not 0 <= rule["minimum"] <= 10:
            raise ValueError("Mindestbewertung: ganze Zahl 0 bis 10, ohne Zeitfenster.")
    elif not resources:
        raise ValueError("Keine passenden Zeitfenster erkannt. Bitte Plattform und Kalenderwoche nennen.")
    elif rule["minimum"] is not None:
        raise ValueError("Die Eingabe wurde gleichzeitig als Zuweisung und Mindestbewertung erkannt. Bitte nur eine Regel auf einmal formulieren.")
    return rule


def describe_rule(rule, payload=None):
    if rule['type'] == 'intent':
        return describe_intent(rule)
    if rule["type"] == "expression":
        return compile_expression(rule["expression"], payload)[1]
    project = rule["participant"]
    if rule["type"] == "minimum_utility":
        return f"{project}: Mindestbewertung {rule['minimum']}/10."
    slots = "; ".join(rule["resources"])
    if rule["type"] == "require":
        return f"{project} muss eines dieser Zeitfenster erhalten: {slots}."
    return f"{project} darf keines dieser Zeitfenster erhalten: {slots}."


def compile_rules(payload, assigned):
    rules = payload.get("custom_constraints", [])
    if not isinstance(rules, list) or len(rules) > 50:
        raise ValueError("Hoechstens 50 zusaetzliche Regeln sind erlaubt.")
    for index, rule in enumerate(rules):
        validate_rule(rule, payload)
        if rule['type'] == 'intent':
            expression, _ = compile_expression(resolve_intent(rule, payload)['expression'], payload, assigned)
            yield f'custom:{index}', describe_intent(rule), (expression,)
            continue
        if rule["type"] == "expression":
            expression, description = compile_expression(rule["expression"], payload, assigned)
            yield f"custom:{index}", description, (expression,)
            continue
        i = next(i for i, p in enumerate(payload["participants"]) if p["name"] == rule["participant"])
        if rule["type"] == "minimum_utility":
            if payload.get('planning', {}).get('mode') == 'daily':
                from .daily import day_slots
                for day, indices in day_slots(payload).items():
                    expression = sum(payload['participants'][i]['preferences'][j] * assigned[i, j]
                                     for j in indices) >= rule['minimum']
                    yield f'custom:{index}:{day}', describe_rule(rule) + f' Am {day}.', (expression,)
                continue
            expression = sum(value * assigned[i, j] for j, value in enumerate(payload["participants"][i]["preferences"])) >= rule["minimum"]
        else:
            slots = [j for j, r in enumerate(payload["resources"]) if r["name"] in rule["resources"]]
            if rule['type'] == 'require' and payload.get('planning', {}).get('mode') == 'daily':
                for day in dict.fromkeys(payload['resources'][j]['day'] for j in slots):
                    expression = sum(assigned[i, j] for j in slots if payload['resources'][j]['day'] == day) == 1
                    yield f'custom:{index}:{day}', describe_rule(rule) + f' Am {day}.', (expression,)
                continue
            expression = sum(assigned[i, j] for j in slots) == (1 if rule["type"] == "require" else 0)
        yield f"custom:{index}", describe_rule(rule), (expression,)
