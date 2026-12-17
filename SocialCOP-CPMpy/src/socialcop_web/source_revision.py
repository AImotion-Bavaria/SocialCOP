"""Research prototype: compare a source-linked rule revision without adopting it."""
import json
import math
import re
import time
from pathlib import Path

from cpmpy import Model
from cpmpy.solvers.solver_interface import ExitStatus

from . import brain
from .expressions import compile_expression
from .solver import build_model


def _source_reference(reference):
    if not isinstance(reference, dict) or set(reference) != {'source', 'excerpt'}:
        raise ValueError('Quellenverweis braucht source und excerpt.')
    identifier, excerpt = reference['source'], reference['excerpt']
    if not isinstance(identifier, str) or not re.fullmatch(r'[0-9a-f]{24}', identifier):
        raise ValueError('Ungueltige Quellenkennung.')
    if not isinstance(excerpt, str) or not 1 <= len(excerpt.strip()) <= 2000:
        raise ValueError('Der Quellenauszug braucht 1 bis 2000 Zeichen.')
    path = brain.root() / 'sources' / (identifier + '.json')
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if brain._source_id(data['title'], data['text']) != identifier:
            raise ValueError('Die Quelle stimmt nicht mit ihrer Kennung ueberein.')
        if excerpt not in data['text']:
            raise ValueError('Der Auszug steht nicht in der angegebenen Quelle.')
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('Die angegebene Quelle konnte nicht gelesen werden.') from exc
    return {'source': identifier, 'excerpt': excerpt, 'title': data['title']}


def review_revision(scenario, rule_index, proposed_expression, old_source, new_source, *, timeout=3.0):
    """Recompute evidence for a supplied candidate; never change or adopt a rule.

    Source links and supersession are assertions made by the caller, not verified
    semantic entailments. The existing rule is excluded from the comparison base.
    """
    old_ref, new_ref = _source_reference(old_source), _source_reference(new_source)
    if old_ref['source'] == new_ref['source']:
        raise ValueError('Alte und neue Quelle muessen unterschiedliche Snapshots sein.')
    if not isinstance(scenario, dict):
        raise ValueError('Ein Szenario ist erforderlich.')
    rules = scenario.get('custom_constraints', [])
    if not isinstance(rules, list) or type(rule_index) is not int or not 0 <= rule_index < len(rules):
        raise ValueError('Bitte eine vorhandene Regel auswaehlen.')
    rule = rules[rule_index]
    if not isinstance(rule, dict) or set(rule) != {'type', 'expression'} or rule['type'] != 'expression':
        raise ValueError('Der Vergleich unterstuetzt nur vorhandene Ausdrucksregeln.')
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Das Zeitlimit muss positiv und endlich sein.')
    baseline = dict(scenario, custom_constraints=rules[:rule_index] + rules[rule_index + 1:])
    # Build and type-check before solving: a failed expression is never compared.
    base, assigned, _, _, _ = build_model(baseline)
    old = compile_expression(rule['expression'], baseline, assigned)[0]
    new = compile_expression(proposed_expression, baseline, assigned)[0]
    deadline = time.monotonic() + timeout
    result = {'old_source': old_ref, 'new_source': new_ref, 'rule_index': rule_index,
              'scope': 'current_feasible_set', 'adopted': False,
              'note': 'Quellenbezug und Interpretation sind nicht formal verifiziert; erneute Pruefung nach jeder Aenderung.'}

    def solve(constraints):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return ExitStatus.UNKNOWN
        model = Model(constraints)
        model.solve(solver='ortools', time_limit=remaining)
        return model.status().exitstatus

    constraints = list(base.constraints)
    feasible = solve(constraints)
    if feasible == ExitStatus.UNSATISFIABLE:
        return {**result, 'status': 'base_infeasible'}
    if feasible not in (ExitStatus.FEASIBLE, ExitStatus.OPTIMAL):
        return {**result, 'status': 'unknown'}
    comparison = solve(constraints + [old != new])
    if comparison == ExitStatus.UNSATISFIABLE:
        return {**result, 'status': 'equivalent_in_context'}
    if comparison not in (ExitStatus.FEASIBLE, ExitStatus.OPTIMAL):
        return {**result, 'status': 'unknown'}
    values = assigned.value()
    if values is None:
        return {**result, 'status': 'unknown'}
    assignments = [{'participant': p['name'], 'resource': r['name']}
                   for i, p in enumerate(baseline['participants'])
                   for j, r in enumerate(baseline['resources']) if values[i, j]]
    old_value, new_value = old.value(), new.value()
    if old_value is None or new_value is None or bool(old_value) == bool(new_value):
        return {**result, 'status': 'unknown'}
    return {**result, 'status': 'distinguishable', 'witness': assignments,
            'old_allows': bool(old_value), 'new_allows': bool(new_value)}
