"""Conflict explanations for social constraint models."""

from cpmpy import Model
from cpmpy.tools.explain import mcs as cpmpy_mcs
from cpmpy.tools.explain import mus as cpmpy_mus
from cpmpy.transformations.normalize import toplevel_list


def mus(soft, fair, hard, *, solver="ortools"):
    """Return a minimal conflict with hard constraints held fixed.

    Prefer a conflict among soft constraints with fairness held fixed. If
    fairness and hard constraints are already infeasible without the soft
    constraints, include fairness constraints as candidates.
    As in CPMpy, the full model must be infeasible. An empty result means the
    hard constraints are already infeasible on their own.
    """
    candidates, fixed = _constraint_groups(soft, fair, hard, solver)
    return cpmpy_mus(candidates, hard=fixed, solver=solver)


def mcs(soft, fair, hard, *, solver="ortools"):
    """Return a smallest set of eligible constraints whose removal restores feasibility.

    Fairness stays fixed whenever soft removals suffice. Otherwise, both
    soft and fairness constraints are eligible for removal. Return an empty
    list for an already feasible model. Raise ValueError if hard constraints
    alone are infeasible.
    """
    candidates, fixed = _constraint_groups(soft, fair, hard, solver)
    if fixed is hard and not Model(hard).solve(solver=solver):
        raise ValueError("Hard constraints are infeasible. No correction set exists.")
    if not candidates:
        return []
    return cpmpy_mcs(candidates, hard=fixed, solver=solver)


def _constraint_groups(soft, fair, hard, solver):
    candidates = toplevel_list(soft, merge_and=False)
    if Model(hard, fair).solve(solver=solver):
        return candidates, [hard, fair]

    return candidates + toplevel_list(fair, merge_and=False), hard
