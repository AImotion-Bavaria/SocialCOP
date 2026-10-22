"""Resolve bounded platform-count rules without reinterpreting scope answers."""
import re
from .input_values import integer_value, matching_names


OPTIONS = ["Pro Kalenderwoche", "Insgesamt im Planungshorizont"]
NUMBERS = {"null": 0, "ein": 1, "eins": 1, "ein projekt": 1,
           "zwei": 2, "drei": 3, "vier": 4, "fuenf": 5, "fünf": 5,
           "sechs": 6, "sieben": 7, "acht": 8, "neun": 9, "zehn": 10}


def _text(value):
    return " ".join(value.split()).strip().rstrip(".! ")


def _parse(text, scenario, history=()):
    text = _text(text)
    scope = None
    for label, pattern in (("total", r"insgesamt(?: im Planungshorizont)?"),
                           ("weekly", r"(?:(?:pro|je) (?:Kalenderwoche|Woche)|jede Woche|wöchentlich|woechentlich)")):
        prefix = re.match(pattern + r"\s+", text, re.I)
        suffix = re.search(r"\s+" + pattern + r"$", text, re.I)
        if prefix or suffix:
            scope = label
            text = text[prefix.end():] if prefix else text[:suffix.start()]
            break
    match = re.fullmatch(r"(?:höchstens|hoechstens|maximal|max\.?|nicht mehr als) (\d+|\w+) Projekte? (?:auf (.+)|(?:dürfen|duerfen) (.+) nutzen)", text, re.I)
    if not match:
        return None
    number, first, second = match.groups()
    number = integer_value(number)
    platforms = {r.get("platform") for r in scenario["resources"] if r.get("platform")}
    matches = matching_names(first or second, platforms)
    if number is None or not matches:
        return None
    if len(matches) != 1:
        prompt = f'Welche vorhandene Plattform meinst du mit "{first or second}"?'
        answers = [e['answer'].strip() for e in history if e['question'] == prompt]
        if answers:
            matches = [p for p in platforms if p == answers[-1]]
        if len(matches) != 1:
            return {'clarification': prompt, 'options': sorted(matches or platforms)[:3]}
    return number, matches[0], scope


def platform_count(question, scenario, history=()):
    parsed = _parse(question, scenario, history)
    if isinstance(parsed, dict):
        return parsed
    if parsed is None:
        return None
    number, platform, scope = parsed
    prompt = (f'Gilt die Höchstzahl von {number} Projekten auf „{platform}“ '
              'pro Kalenderwoche oder insgesamt im Planungshorizont?')
    retry = prompt + ' Bitte wähle eine der beiden Optionen.'
    for entry in history:
        if entry["question"] not in (prompt, retry):
            continue
        answer = _text(entry["answer"])
        short = answer.casefold()
        if short in ("pro kalenderwoche", "pro woche", "je woche", "jede woche", "wöchentlich", "woechentlich"):
            scope = "weekly"
        elif short in ("insgesamt", "insgesamt im planungshorizont"):
            scope = "total"
        else:
            # Accept a complete restatement only if count and platform agree.
            normalized = re.sub(r",\s*unabh(?:ä|ae)ngig von der Woche$", "", answer, flags=re.I)
            normalized = re.sub(r"^(Insgesamt im Planungshorizont) (?:dürfen|duerfen) ", r"\1 ", normalized, flags=re.I)
            normalized = re.sub(r"(Projekte?) (.+) nutzen$", r"\1 auf \2", normalized, flags=re.I)
            restated = _parse(normalized, scenario)
            scope = restated[2] if isinstance(restated, tuple) and restated[:2] == parsed[:2] else None
        if scope is None:
            prompt = retry
    if scope is None:
        return {"clarification": prompt, "options": OPTIONS.copy()}
    slots = [r for r in scenario["resources"] if r.get("platform") == platform]
    if scope == "weekly" and any(type(r.get("week_index")) is not int for r in slots):
        return {"clarification": "Für diese Plattform fehlen Wochenangaben im Modell. Bitte ergänze die Zeitfenster der Plattform.", "options": []}
    projects = [p["name"] for p in scenario["participants"]]
    groups = [slots] if scope == "total" else [[r for r in slots if r["week_index"] == week] for week in sorted({r["week_index"] for r in slots})]
    expressions = [{"op": "le", "left": {"op": "count", "projects": projects,
                    "resources": [r["name"] for r in group]}, "right": {"op": "int", "value": number}} for group in groups]
    return {"clarification": None, "projects": projects,
            "text": f'{OPTIONS[1 if scope == "total" else 0]} höchstens {number} Projekte auf {platform}',
            "expression": expressions[0] if len(expressions) == 1 else {"op": "and", "args": expressions}}
