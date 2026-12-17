"""Solver witnesses for two explicit count interpretations; never select an intent."""
import math
import time

from cpmpy import Model
from cpmpy.solvers.solver_interface import ExitStatus

from .count_input import OPTIONS, platform_count
from .expressions import compile_expression
from .solver import build_model


def _solve(model, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return ExitStatus.UNKNOWN
    model.solve(solver='ortools', time_limit=remaining)
    return model.status().exitstatus


def scope_evidence(question, scenario, history=(), *, timeout=3.0):
    """Compare within all current hard constraints, excluding the objective.

    Only UNSAT proves absence of a distinguishing assignment. No rule or scenario
    is modified. The caller must obtain an explicit selection, or explicitly
    retain an unresolved intent and revalidate equivalence on every solve.
    """
    unresolved = platform_count(question, scenario, history)
    if not unresolved or not unresolved['clarification'] or unresolved.get('options') != OPTIONS:
        return None
    unknown = {'status': 'unknown', 'message': 'Der Unterschied konnte nicht abschließend geprüft werden. Bitte wähle den gewünschten Zeitumfang ausdrücklich.'}
    if not math.isfinite(timeout) or timeout <= 0:
        return unknown
    deadline = time.monotonic() + timeout
    try:
        candidates = [platform_count(question, scenario, [{'question': unresolved['clarification'], 'answer': choice}]) for choice in OPTIONS]
        if any(c is None or c['clarification'] is not None for c in candidates):
            return {'status': 'unavailable', 'message': 'Für den Vergleich fehlen eindeutige Plattform- oder Wochenangaben. Es wurde keine Bedeutung ausgewählt.'}
        base, assigned, _, _, _ = build_model(scenario)
        expressions = [compile_expression(c['expression'], scenario, assigned)[0] for c in candidates]
        comparison = Model(list(base.constraints) + [expressions[0] != expressions[1]])
        status = _solve(comparison, deadline)
        if status in (ExitStatus.FEASIBLE, ExitStatus.OPTIMAL):
            # Recheck the two count meanings directly from the returned assignment,
            # independently of the expression compiler used to find it.
            witness = []
            selected = []
            for i, project in enumerate(scenario['participants']):
                values = list(assigned[i, :].value())
                if any(v is None for v in values) or sum(bool(v) for v in values) != 1:
                    return unknown
                j = next(j for j, value in enumerate(values) if value)
                selected.append(scenario['resources'][j])
                witness.append({'project': project['name'], 'slot': scenario['resources'][j]['name']})
            count = candidates[1]['expression']
            names = set(count['left']['resources'])
            limit = count['right']['value']
            on_platform = [slot for slot in selected if slot['name'] in names]
            totals = {}
            for slot in on_platform:
                week = slot['week_index']
                totals[week] = totals.get(week, 0) + 1
            weekly = all(value <= limit for value in totals.values())
            total = len(on_platform) <= limit
            if not weekly or total:
                return unknown
            return {'status': 'distinguishable', 'witness': witness,
                    'interpretations': [{'scope': OPTIONS[0], 'allows_witness': weekly},
                                        {'scope': OPTIONS[1], 'allows_witness': total}],
                    'total_on_platform': len(on_platform), 'limit': limit,
                    'message': 'CPMpy hat eine Belegung gefunden, die alle bisherigen Regeln erfüllt: Pro Kalenderwoche wäre sie erlaubt, insgesamt wäre sie verboten. Soll eine solche Belegung erlaubt bleiben? Wähle dafür „Pro Kalenderwoche“, andernfalls „Insgesamt im Planungshorizont“. Das Beispiel wird nicht als Plan übernommen.'}
        if status != ExitStatus.UNSATISFIABLE:
            return unknown
        baseline_status = _solve(Model(list(base.constraints)), deadline)
        if baseline_status == ExitStatus.UNSATISFIABLE:
            return {'status': 'baseline_infeasible', 'message': 'Bereits das bestehende Modell ist unerfüllbar. Deshalb lässt sich kein zulässiges Vergleichsbeispiel zeigen. Die Mehrdeutigkeit bleibt offen.'}
        if baseline_status not in (ExitStatus.FEASIBLE, ExitStatus.OPTIMAL):
            return unknown
        return {'status': 'equivalent_in_context', 'message': 'Unter den aktuellen Regeln erlauben beide Bedeutungen dieselben Belegungen. Nach späteren Modelländerungen können sie sich unterscheiden. Wähle den Zeitumfang oder speichere die Bedeutung ausdrücklich als offen. Eine offene Bedeutung wird vor jeder Berechnung erneut geprüft; es wird nichts automatisch ausgewählt.'}
    except Exception:
        # Evidence is optional; solver/compiler failure must not invent a witness
        # or fall through to an automatic interpretation.
        return {'status': 'error', 'message': 'Das Vergleichsbeispiel konnte wegen eines Prüfungsfehlers nicht erstellt werden. Die Regel bleibt ungeklärt; bitte wähle den Zeitumfang ausdrücklich.'}
