"""Exact parsing of explicitly stated week comparisons; no fuzzy name replacement."""
import re
from .input_values import matching_names


def week_comparison(question, scenario, history=()):
    text = " ".join(question.split()).strip().rstrip(".! ")
    alternative = re.fullmatch(r'(.+?)\s+findet\s+(vor|nach)\s+(.+?)\s+statt', text, re.I)
    if alternative:
        text = f'{alternative[1]} muss {alternative[2]} {alternative[3]} stattfinden'
    alternative = re.fullmatch(r'(.+?)\s+muss\s+(früher|frueher|später|spaeter)\s+als\s+(.+?)\s+stattfinden', text, re.I)
    if alternative:
        direction = 'vor' if alternative[2].casefold() in {'früher', 'frueher'} else 'nach'
        text = f'{alternative[1]} muss {direction} {alternative[3]} stattfinden'
    match = re.fullmatch(
        r"(?:die\s+)?(?:planungswoche|woche)\s+von\s+(.+?)\s+muss\s+"
        r"(kleiner(?:\s+oder\s+gleich)?|gr(?:ö|oe)(?:ß|ss)er(?:\s+oder\s+gleich)?)\s+"
        r"sein\s+als\s+(?:die\s+)?(?:(?:planungswoche|woche)\s+)?(?:von\s+)?(.+)",
        text, re.I,
    )
    if match:
        left, comparison, right = match.groups()
        less = comparison.casefold().startswith("kleiner")
        equal = "gleich" in comparison.casefold()
        op = ("le" if equal else "lt") if less else ("ge" if equal else "gt")
    else:
        relation = re.fullmatch(r"(.+?)\s+(muss|darf)\s+(nicht\s+)?(vor|nach)\s+(.+?)\s+(?:sein|stattfinden|liegen)", text, re.I)
        if not relation:
            same = re.fullmatch(r"(.+?)\s+und\s+(.+?)\s+(müssen|muessen|dürfen|duerfen)\s+(nicht\s+)?in\s+(?:derselben|der gleichen)\s+Woche\s+stattfinden", text, re.I)
            equal_weeks = re.fullmatch(r"Die\s+Planungswochen\s+von\s+(.+?)\s+und\s+(.+?)\s+(?:müssen|muessen)\s+gleich\s+sein", text, re.I)
            different = re.fullmatch(r"(.+?)\s+braucht\s+eine\s+andere\s+Kalenderwoche\s+als\s+(.+)", text, re.I)
            if same:
                left, right, modal, negative = same.groups()
                if modal.casefold() in {"dürfen", "duerfen"} and not negative:
                    return None
                if modal.casefold() in {"müssen", "muessen"} and negative:
                    return None  # "Need not be in the same week" does not forbid it.
                op = "ne" if negative else "eq"
            elif equal_weeks or different:
                left, right = (equal_weeks or different).groups()
                op = "eq" if equal_weeks else "ne"
            else:
                return None
        else:
            left, modal, negative, direction, right = relation.groups()
            if modal.casefold() == "darf" and not negative:
                return None  # Permission is not a mandatory ordering constraint.
            op = ("ge" if negative else "lt") if direction.casefold() == "vor" else ("le" if negative else "gt")
        less, equal = op in ("lt", "le"), op in ("le", "ge")
    names = [p["name"] for p in scenario["participants"]]
    resolved = []
    for name in (left, right):
        name = name.strip(' "„“')
        candidates = matching_names(name, names)
        followup = f'Welches vorhandene Projekt meinst du mit "{name}"?'
        if len(candidates) != 1:
            answers = [entry["answer"].strip() for entry in history if entry["question"].casefold() == followup.casefold()]
            if answers:
                candidates = [n for n in names if n.casefold() == answers[-1].casefold()]
        if len(candidates) != 1:
            # Offer likely names first, but require an explicit user choice.
            tokens = set(name.casefold().split())
            first_word = name.casefold().split()[0]
            options = sorted(dict.fromkeys(names), key=lambda n: (
                -(n.casefold().split()[0] == first_word),
                -len(tokens & set(n.casefold().split())), n.casefold()))[:3]
            return {"clarification": followup, "options": options}
        resolved.append(candidates[0])
    phrase = ("kleiner" if less else "groesser") + (" oder gleich" if equal else "")
    return {
        "clarification": None,
        "projects": resolved,
        "text": (f"{resolved[0]} und {resolved[1]} {'duerfen nicht' if op == 'ne' else 'muessen'} in derselben Woche stattfinden"
                 if op in {"eq", "ne"} else f"Die Woche von {resolved[0]} muss {phrase} sein als die von {resolved[1]}"),
        "expression": {"op": op, "left": {"op": "week", "project": resolved[0]},
                       "right": {"op": "week", "project": resolved[1]}},
    }


def clarified_week_comparison(question, scenario, history):
    """Use complete reformulations when requested; retain targeted name answers."""
    effective = question
    for entry in history:
        prompt = entry["question"].casefold()
        rephrase_requested = any(fragment in prompt for fragment in (
            "vollstaendigen satz", "vollständigen satz", "vollstaendige saetze",
            "formuliere die regel", "regel neu formulieren",
        ))
        if rephrase_requested and week_comparison(entry["answer"], scenario, history) is not None:
            effective = entry["answer"]
    return week_comparison(effective, scenario, history)
