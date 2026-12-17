"""Native CPMpy weekly desk allocation, using OR-Tools CP-SAT."""

import cpmpy as cp
from cpmpy.solvers.solver_interface import ExitStatus

from . import objective_scale


def optimize(model):
    model.solve(solver="ortools", time_limit=20, num_search_workers=1)
    if model.status().exitstatus != ExitStatus.OPTIMAL:
        raise RuntimeError(f"Unproven allocation objective: {model.status()}")


def solve(week, weights, total, filled, *, repayment=None):
    n = len(weights)
    scale = objective_scale(n, signed_bits=64)
    present = cp.boolvar(shape=(n, 5), name="present")
    coverage = cp.intvar(0, 100, name="coverage")
    model = cp.Model([cp.sum(present[:, d]) <= week.desks for d in range(5)])
    utilities, terms = [], []
    for i, request in enumerate(week.requests):
        row = present[i]
        count = cp.sum(row)
        minimum = 5 - week.max_wfh
        # Tight capacity forces every person to attend exactly the minimum.
        if n * minimum == 5 * week.desks:
            model += count == minimum
        else:
            model += count >= minimum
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
    primary = 101 * cp.min(utilities) + coverage
    if repayment is not None:
        debt, eligible = repayment
        paid = cp.sum([cp.min([int(debt[i]), 100 * cp.sum(present[i, eligible[i]])])
                       for i in range(n) if debt[i]])
        model.maximize(primary * (int(debt.sum()) + 1) + paid)
        optimize(model)
        # Keep the best repayment attainable at the optimal primary score.
        model += paid >= int(paid.value())
    model.maximize(primary * scale + cp.sum(terms))
    optimize(model)
    # Desks are interchangeable. Number the occupied ones in randomized slot order.
    slots = [[None] * 5 for _ in range(n)]
    for day in range(5):
        number = 0
        for i in range(n):
            if present[i, day].value():
                number += 1
                slots[i][day] = f"Table{number}"
    return slots, [int(v.value()) for v in utilities]
