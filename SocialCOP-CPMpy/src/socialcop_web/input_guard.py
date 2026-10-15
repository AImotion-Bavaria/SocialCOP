"""Conservative checks for explicit unsupported concepts, not semantic proof."""
import re


def input_clarification(question, scenario):
    text = question
    # A supported project/platform name may itself contain a domain keyword.
    names = [p["name"] for p in scenario["participants"]]
    catalog = names + [r.get("platform", r["name"]) for r in scenario["resources"]]
    for name in sorted(set(catalog), key=len, reverse=True):
        text = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", "BEKANNT", text, flags=re.I)
    missing = re.search(r"\b(Mitarbeiter(?:innen|n)?|Mitarbeitende[nr]?|Personal|Budget|Euro|Stunden|Dauer)\b", text, re.I)
    if missing:
        return f'"{missing.group(0)}" ist keine Variable dieses Modells. Es unterstützt Projekte, Plattformen, Wochen und Eignungen. Welche Bedingung über diese Größen meinst du?'
    subject = re.match(r"\s*(?:Unbekanntes\s+)?Projekt\s+(.+?)\s+(?:muss|darf|braucht)\b", question, re.I)
    if subject:
        name = subject[1].strip()
        if not any(p.casefold() in {name.casefold(), ("Projekt " + name).casefold()} for p in names):
            return f'Welches vorhandene Projekt meinst du mit "{name}"? Bitte formuliere die vollständige Regel mit dem exakten Projektnamen erneut.'
    return None
