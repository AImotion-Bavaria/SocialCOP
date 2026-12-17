"""MiniZinc implementation of the weekly allocation objective."""
from datetime import timedelta
from minizinc import Instance, Status
from . import objective_scale


def solve_with_history(model, solver, weights, total, filled, *, repayment=None):
    """Maximize Rawls, coverage (%) and finally a regularized PPO score."""
    scale = objective_scale(len(weights))
    model.add_string("""
        array[Agents] of int: past_demand;
        array[Agents] of int: past_credit;
        array[Agents] of 0..200: priority;
        int: scale;
        var 0..100: coverage_floor;
        var 0..(11 + n_agents): worst_utility = min(utilities);
        constraint forall(a in Agents)(
            coverage_floor * (past_demand[a] + requested_days[a])
            <= 100 * (past_credit[a] + min(got_table[a], requested_days[a]))
        );
    """)
    model["scale"] = scale
    model["past_demand"] = total.astype(int).tolist()
    model["past_credit"] = filled.astype(int).tolist()
    model["priority"] = weights.tolist()
    if repayment is not None:
        debt, eligible = repayment
        model["debt"] = debt.tolist()
        model["eligible"] = eligible.tolist()
        model.add_string("""
            array[Agents] of int: debt;
            array[Agents, Days] of bool: eligible;
            var 0..sum(debt): paid = sum(a in Agents)(
                min(debt[a], 100 * sum(d in Days where eligible[a,d])(
                    bool2int(occurs(assigned[a,d])))));
        """)
        with Instance(solver, model).branch() as first:
            first.add_string("""
                solve maximize (101 * worst_utility + coverage_floor) * (sum(debt) + 1) + paid;
            """)
            best = first.solve(time_limit=timedelta(seconds=20))
            if best.status != Status.OPTIMAL_SOLUTION:
                raise RuntimeError(f"Unproven repayment objective: {best.status}")
            # Derived variables may be omitted from MiniZinc's solution output.
            optimum = int(best.objective) % (int(debt.sum()) + 1)
        model.add_string(f"constraint paid >= {optimum};")
    model.add_string("""
        solve maximize (101 * worst_utility + coverage_floor) * scale
            + sum(a in Agents)(priority[a] * utilities[a]
                - 200 * (max(0, requested_days[a] - got_table[a]) ^ 2));
    """)
    result = Instance(solver, model).solve(time_limit=timedelta(seconds=20))
    if result.status != Status.OPTIMAL_SOLUTION:
        raise RuntimeError(f"Unproven allocation objective: {result.status}")
    return result


def solve(week, weights, total, filled, *, repayment=None):
    """The common adapter has already put every input in randomized slot order."""
    from pathlib import Path
    from minizinc import Model, Solver

    model = Model(Path(__file__).with_name("weekly.mzn"))
    model["desk_count"] = week.desks
    model["n_agents"] = len(weights)
    model["max_wfh_days"] = week.max_wfh
    model["requested_days"] = week.requests
    model["wanted_days"] = [{d + 1 for d in row} for row in week.wanted]
    model["wanted_breaks"] = week.breaks
    model["desired_partners"] = [{j + 1 for j in row} for row in week.partners]
    result = solve_with_history(model, Solver.lookup("chuffed"), weights, total, filled, repayment=repayment)
    schedule = [[f"Table{desk}" if desk is not None else None for desk in row]
                for row in result["assigned"]]
    return schedule, result["utilities"]
