"""Native CPMpy weekly desk allocation, using OR-Tools CP-SAT."""

import cpmpy as cp
from cpmpy.solvers.solver_interface import ExitStatus

from . import objective_scale


def solve(week, weights, total, filled):
    n = len(weights)
    scale = objective_scale(n)
    present = cp.boolvar(shape=(n, 5), name="present")
    coverage = cp.intvar(0, 100, name="coverage")
    model = cp.Model([cp.sum(present[:, d]) <= week.desks for d in range(5)])
    utilities, terms = [], []
    for i, request in enumerate(week.requests):
        row = present[i]
        count = cp.sum(row)
        model += count >= 5 - week.max_wfh
        miss = sum(~row[d] for d in week.wanted[i])
        consecutive = cp.any(row[:-1] & row[1:]) if week.breaks[i] else 0
        missing_partners = sum(~cp.any(row & present[j]) for j in week.partners[i])
        utility = cp.intvar(0, 11 + n, name=f"utility_{i}")
        model += utility == 11 + n - miss - abs(count - request) - consecutive - missing_partners
        utilities.append(utility)
        shortfall = cp.intvar(0, 5, name=f"shortfall_{i}")
        model += shortfall == cp.max([0, request - count])
        model += coverage * (int(total[i]) + request) <= 100 * (int(filled[i]) + request - shortfall)
        terms.append(int(weights[i]) * utility - 200 * shortfall * shortfall)
    model.maximize((101 * cp.min(utilities) + coverage) * scale + cp.sum(terms))
    model.solve(solver="ortools", time_limit=20, num_search_workers=1)
    if model.status().exitstatus != ExitStatus.OPTIMAL:
        raise RuntimeError(f"Unproven allocation objective: {model.status()}")
    # Desks are interchangeable. Number the occupied ones in randomized slot order.
    slots = [[None] * 5 for _ in range(n)]
    for day in range(5):
        number = 0
        for i in range(n):
            if present[i, day].value():
                number += 1
                slots[i][day] = f"Table{number}"
    return slots, [int(v.value()) for v in utilities]
