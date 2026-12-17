"""Typed, composable constraints over the existing allocation model."""
from cpmpy import all as cp_all, any as cp_any


def compile_expression(expression, payload, assigned=None):
    """Validate every branch, then translate it without evaluating generated code."""
    projects = [p["name"] for p in payload["participants"]]
    resources = [r["name"] for r in payload["resources"]]
    budget = [0]

    def project_index(name, binding):
        if name == "$project":
            if binding is None:
                raise ValueError("Projektvariable ausserhalb einer Quantifizierung.")
            name = binding
        if not isinstance(name, str) or projects.count(name) != 1:
            raise ValueError("Unbekanntes oder mehrdeutiges Projekt.")
        return projects.index(name)

    def indices(names, catalog):
        if not isinstance(names, list) or not names or len(names) > len(catalog):
            raise ValueError("Bitte eine nichtleere Auswahl bekannter Namen angeben.")
        if any(not isinstance(name, str) or catalog.count(name) != 1 for name in names):
            raise ValueError("Unbekannter oder mehrdeutiger Name in der Regel.")
        if len(set(names)) != len(names):
            raise ValueError("Doppelte Namen in einer Auswahl.")
        return [catalog.index(name) for name in names]

    def visit(node, depth=0, binding=None):
        budget[0] += 1
        if budget[0] > 1000 or depth > 10:
            raise ValueError("Regel zu komplex: maximal 10 Ebenen und 1000 ausgewertete Ausdruecke.")
        if not isinstance(node, dict) or not isinstance(node.get("op"), str):
            raise ValueError("Jeder Ausdruck braucht eine bekannte Operation.")
        op = node["op"]
        fields = {
            "int": {"value"}, "assigned": {"project", "resources"},
            "week": {"project"}, "utility": {"project"},
            "count": {"projects", "resources"}, "sum": {"args"},
            "and": {"args"}, "or": {"args"}, "not": {"arg"},
            "implies": {"if", "then"}, "forall": {"projects", "body"},
            "exists": {"projects", "body"},
            **{key: {"left", "right"} for key in ("eq", "ne", "lt", "le", "gt", "ge")},
        }
        if op not in fields or set(node) != fields[op] | {"op"}:
            raise ValueError("Unbekannte Operation oder unpassende Felder in der Regel.")

        def child(value, expected, child_binding=binding):
            kind, result, description = visit(value, depth + 1, child_binding)
            if kind != expected:
                raise ValueError("Zahlen und logische Bedingungen wurden unzulaessig kombiniert.")
            return result, description

        if op == "int":
            if type(node["value"]) is not int or not -10000 <= node["value"] <= 10000:
                raise ValueError("Zahlen muessen ganze Zahlen zwischen -10000 und 10000 sein.")
            return "int", node["value"], str(node["value"])
        if op in ("assigned", "week", "utility"):
            i = project_index(node["project"], binding)
            name = projects[i]
            if op == "assigned":
                slots = indices(node["resources"], resources)
                result = cp_any([assigned[i, j] for j in slots]) if assigned is not None else False
                return "bool", result, f"{name} erhaelt eines von [{'; '.join(node['resources'])}]"
            if op == "utility":
                values = payload["participants"][i]["preferences"]
                result = sum(value * assigned[i, j] for j, value in enumerate(values)) if assigned is not None else 0
                return "int", result, f"Eignung({name})"
            if payload.get('planning', {}).get('mode') == 'daily':
                raise ValueError('Ein Wochenwert pro Projekt ist bei taeglichen Zuweisungen nicht eindeutig. Bitte konkrete Zeitfenster verwenden.')
            values = [r.get("week_index") for r in payload["resources"]]
            if any(type(v) is not int or not 0 <= v < 52 for v in values):
                raise ValueError("Zeitvergleiche brauchen Wochenindizes aus dem Planungsmodell.")
            result = sum(value * assigned[i, j] for j, value in enumerate(values)) if assigned is not None else 0
            return "int", result, f"Planungswoche({name}, ab 0)"
        if op == "count":
            people = indices(node["projects"], projects)
            slots = indices(node["resources"], resources)
            result = sum(assigned[i, j] for i in people for j in slots) if assigned is not None else 0
            return "int", result, f"Anzahl Zuweisungen [{'; '.join(node['projects'])}] auf [{'; '.join(node['resources'])}]"
        if op in ("forall", "exists"):
            people = indices(node["projects"], projects)
            expanded = [child(node["body"], "bool", projects[i]) for i in people]
            result = cp_all([v for v, _ in expanded]) if op == "forall" else cp_any([v for v, _ in expanded])
            return "bool", result, ("Alle" if op == "forall" else "Mindestens eine") + " Bedingungen: (" + "; ".join(d for _, d in expanded) + ")"
        if op in ("and", "or", "sum"):
            args = node["args"]
            if not isinstance(args, list) or not 1 <= len(args) <= 50:
                raise ValueError("Eine Verknuepfung braucht 1 bis 50 Ausdruecke.")
            kind = "int" if op == "sum" else "bool"
            expanded = [child(arg, kind) for arg in args]
            values = [value for value, _ in expanded]
            result = sum(values) if op == "sum" else cp_all(values) if op == "and" else cp_any(values)
            separator = {"sum": " + ", "and": " UND ", "or": " ODER "}[op]
            return kind, result, "(" + separator.join(d for _, d in expanded) + ")"
        if op == "not":
            value, description = child(node["arg"], "bool")
            return "bool", (not value if isinstance(value, bool) else ~value) if assigned is not None else False, f"NICHT ({description})"
        if op == "implies":
            antecedent, left = child(node["if"], "bool")
            consequent, right = child(node["then"], "bool")
            result = cp_any([not antecedent if isinstance(antecedent, bool) else ~antecedent, consequent]) if assigned is not None else False
            return "bool", result, f"WENN ({left}), DANN ({right})"
        left, left_text = child(node["left"], "int")
        right, right_text = child(node["right"], "int")
        operations = {"eq": lambda: left == right, "ne": lambda: left != right,
                      "lt": lambda: left < right, "le": lambda: left <= right,
                      "gt": lambda: left > right, "ge": lambda: left >= right}
        symbols = {"eq": "=", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
        return "bool", operations[op](), f"{left_text} {symbols[op]} {right_text}"

    kind, result, description = visit(expression)
    if kind != "bool":
        raise ValueError("Eine Regel muss eine logische Bedingung sein.")
    return result, description
