"""Reproducible synthetic pilot, with Python oracles independent of the AST compiler.

Run from the repository root. References require independent human review before
use as a publication benchmark. Domain/name variants are correlated observations.
"""
import hashlib
import json
from itertools import product
from pathlib import Path


def build_cases():
    domains = [
        ("testing", ["Thermal", "Battery", "ADAS"], ["Labor", "Pruefstand"]),
        ("teaching", ["Robotik", "Optik", "Elektronik"], ["Raum Nord", "Raum Sued"]),
        ("production", ["Los Alpha", "Los Beta", "Los Gamma"], ["Anlage Ost", "Anlage West"]),
    ]
    cases = []
    for domain, names, platforms in domains:
        a, b, c = names
        x, y = platforms
        preferences = [[9, 4, 8, 6, 7, 3], [5, 9, 6, 8, 4, 7], [6, 7, 5, 9, 8, 4]]
        scenario = {"participants": [{"name": name, "preferences": values} for name, values in zip(names, preferences)],
                    "resources": [{"name": f"{platform} KW {11 + week}", "platform": platform,
                                   "week_index": week, "week_label": f"KW {11 + week}", "capacity": 1}
                                  for platform in platforms for week in range(3)],
                    "objective": "utilitarian", "planning": {"weeks": 3},
                    "custom_constraints": [{"type": "minimum_utility", "participant": c, "resources": [], "minimum": 5}]}
        # Each oracle maps three selected slot indices to the intended truth value.
        templates = [
            ("before", [f"{a} muss vor {b} stattfinden.", f"Die Woche von {a} muss kleiner sein als die von {b}."], lambda s: s[0] % 3 < s[1] % 3),
            ("not_before", [f"{a} darf nicht vor {b} stattfinden.", f"{a} muss in derselben Woche wie {b} oder spaeter stattfinden."], lambda s: s[0] % 3 >= s[1] % 3),
            ("same_week", [f"{a} und {b} muessen in derselben Woche stattfinden.", f"Die Planungswochen von {a} und {b} muessen gleich sein."], lambda s: s[0] % 3 == s[1] % 3),
            ("different_week", [f"{a} und {b} duerfen nicht in derselben Woche stattfinden.", f"{a} braucht eine andere Kalenderwoche als {b}."], lambda s: s[0] % 3 != s[1] % 3),
            ("require", [f"{a} muss {x} in KW 12 erhalten.", f"Weise {a} ausschliesslich {x} KW 12 zu."], lambda s: s[0] == 1),
            ("forbid", [f"{a} darf {x} in KW 11 nicht erhalten.", f"Die Zuweisung von {x} KW 11 an {a} ist verboten."], lambda s: s[0] != 0),
            ("minimum", [f"{a} muss mindestens Eignung 7 erhalten.", f"Die Bewertung der Zuweisung von {a} muss mindestens 7 sein."], lambda s: preferences[0][s[0]] >= 7),
            ("all_minimum", ["Alle Projekte muessen mindestens Eignung 6 erhalten.", f"Fuer jedes der Projekte {a}, {b} und {c} muss die Eignung mindestens 6 sein."], lambda s: all(preferences[i][v] >= 6 for i, v in enumerate(s))),
            ("exists_minimum", ["Mindestens ein Projekt muss Eignung 9 oder mehr erhalten.", f"Es muss unter {a}, {b} und {c} mindestens ein Projekt mit Eignung mindestens 9 geben."], lambda s: any(preferences[i][v] >= 9 for i, v in enumerate(s))),
            ("count_max", [f"Hoechstens zwei Projekte duerfen {x} insgesamt im Planungshorizont nutzen.", f"Insgesamt duerfen maximal zwei der Projekte {a}, {b}, {c} auf {x} zugewiesen werden, egal in welcher Woche."], lambda s: sum(v < 3 for v in s) <= 2),
            ("count_exact", [f"Genau zwei Projekte muessen insgesamt {x} nutzen, unabhaengig von der Woche.", f"Die Anzahl der Projekte auf {x} ueber den ganzen Planungshorizont muss genau zwei sein."], lambda s: sum(v < 3 for v in s) == 2),
            ("sum", [f"Die Summe der Eignungen von {a} und {b} muss mindestens 15 sein.", f"Zusammen muessen {a} und {b} eine Eignungssumme von mindestens 15 erreichen."], lambda s: preferences[0][s[0]] + preferences[1][s[1]] >= 15),
            ("implication", [f"Wenn {a} {x} KW 12 erhaelt, muss {b} vor {a} stattfinden.", f"Falls {a} auf {x} in KW 12 liegt, findet {b} vor {a} statt."], lambda s: s[0] != 1 or s[1] % 3 < s[0] % 3),
            ("only_if", [f"{a} darf {x} KW 12 nur erhalten, wenn {b} vorher stattfindet.", f"Nur wenn {b} vor {a} stattfindet, darf {a} {x} in KW 12 erhalten."], lambda s: s[0] != 1 or s[1] % 3 < s[0] % 3),
            ("conjunction", [f"{a} muss vor {b} stattfinden und {c} mindestens Eignung 7 erhalten.", f"Es gelten beide Regeln: {a} liegt vor {b}; die Eignung von {c} ist mindestens 7."], lambda s: s[0] % 3 < s[1] % 3 and preferences[2][s[2]] >= 7),
            ("disjunction", [f"{a} muss {x} KW 11 oder {y} KW 13 erhalten.", f"Fuer {a} sind ausschliesslich {x} KW 11 und {y} KW 13 erlaubt."], lambda s: s[0] in (0, 5)),
            ("nested", [f"Wenn {a} {x} KW 12 erhaelt, muss {b} vorher stattfinden und {c} mindestens Eignung 7 erhalten.", f"Falls {a} auf {x} KW 12 zugewiesen wird, gelten beide Bedingungen: {b} liegt vor {a} und {c} hat Eignung mindestens 7."], lambda s: s[0] != 1 or (s[1] % 3 < s[0] % 3 and preferences[2][s[2]] >= 7)),
            ("ambiguous_scope", [f"Hoechstens zwei Projekte auf {x}.", f"Maximal zwei Projekte duerfen {x} nutzen."], lambda s: sum(v < 3 for v in s) <= 2),
            ("unsupported_staff", [f"{a} braucht drei Mitarbeiter.", f"Reserviere drei Mitarbeitende fuer {a}."], None),
            ("unknown_project", [f"Unbekanntes Projekt Delta muss vor {a} stattfinden.", f"Projekt Delta muss {x} KW 11 erhalten."], None),
        ]
        for index, (family, questions, oracle) in enumerate(templates):
            for variant, question in enumerate(questions):
                case = {"id": f"{domain}.{family}.{variant}", "family": family, "domain": domain,
                        "split": "development" if index < 10 else "candidate_test",
                        "review_status": "unreviewed_synthetic", "scenario": scenario, "question": question,
                        "expectation": "abstain" if oracle is None else "clarify" if family == "ambiguous_scope" else "translate",
                        "allowed_assignments": None if oracle is None else [list(s) for s in product(range(6), repeat=3) if oracle(s)],
                        "scripted_answer": f"Insgesamt im Planungshorizont duerfen hoechstens zwei Projekte {x} nutzen, unabhaengig von der Woche." if family == "ambiguous_scope" else None}
                cases.append(case)
    return cases


if __name__ == "__main__":
    target = Path(__file__).parent / "pilot-v1.jsonl"
    raw = "".join(json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n" for case in build_cases())
    target.write_text(raw, encoding="utf-8")
    print(f"{len(build_cases())} cases; SHA256 {hashlib.sha256(target.read_bytes()).hexdigest()}")
