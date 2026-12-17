"""Exact finite-domain semantic comparison against independent truth tables."""
from cpmpy import Model, Table, intvar, all as cp_all
from cpmpy.solvers.solver_interface import ExitStatus

from .constraints import compile_rules
from .solver import build_model


def compare_rule(scenario, rule, allowed_assignments, *, contextual=False, timeout=10):
    """Find a distinguishing assignment, or prove none exists in this instance.

    Intrinsic comparison assumes only exactly one slot per project. Contextual
    comparison also includes existing rules, compatibility and capacities.
    UNKNOWN is never treated as an equivalence proof.
    """
    if scenario.get('planning', {}).get('mode') == 'daily':
        raise ValueError('Die archivierte Wahrheitstabelle erwartet genau einen Slot pro Projekt und unterstuetzt keine Tagesplaene.')
    base, assigned, _, _, _ = build_model(scenario)
    n, m = assigned.shape
    selected = intvar(0, m - 1, shape=n, name="reference_slot")
    links = [assigned[i, j] == (selected[i] == j) for i in range(n) for j in range(m)]
    generated = cp_all([constraint for _, _, constraints in compile_rules(
        dict(scenario, custom_constraints=[rule]), assigned) for constraint in constraints])
    expected = Table(selected, allowed_assignments) if allowed_assignments else cp_all([False])
    model = Model(links + (list(base.constraints) if contextual else []) + [generated != expected])
    found = model.solve(solver="ortools", time_limit=timeout)
    if found:
        return {"equivalent": False, "status": "counterexample",
                "witness": [int(value) for value in selected.value()],
                "generated_accepts": bool(generated.value()), "reference_accepts": bool(expected.value())}
    if model.status().exitstatus == ExitStatus.UNSATISFIABLE:
        return {"equivalent": True, "status": "proved_for_instance"}
    return {"equivalent": None, "status": "unknown"}
