"""MiniZinc implementation of the weekly allocation objective."""
from datetime import timedelta
from minizinc import Instance, Status
from . import objective_scale


def solve_with_history(model, solver, weights, total, filled):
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
        solve maximize (101 * worst_utility + coverage_floor) * scale
            + sum(a in Agents)(priority[a] * utilities[a]
                - 200 * (max(0, requested_days[a] - got_table[a]) ^ 2));
    """)
    model["scale"] = scale
    model["past_demand"] = total.astype(int).tolist()
    model["past_credit"] = filled.astype(int).tolist()
    model["priority"] = weights.tolist()
    result = Instance(solver, model).solve(time_limit=timedelta(seconds=20))
    if result.status != Status.OPTIMAL_SOLUTION:
        raise RuntimeError(f"Unproven allocation objective: {result.status}")
    return result




def solve(week, weights, total, filled):
    """The common adapter has already put every input in randomized slot order."""
    from pathlib import Path
    from minizinc import Model, Solver

    source = Path(__file__).resolve().parents[4] / "SocialCOP-MiniZinc/src/models/table_assignment"
    model = Model(source / "table_assignment_generic.mzn")
    days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    names = ", ".join(f"Table{i + 1}" for i in range(week.desks))
    wanted = ", ".join("{" + ", ".join(days[d] for d in row) + "}" for row in week.wanted)
    model.add_string(f"Tables = {{{names}}}; wanted_days = [{wanted}];")
    model["n_agents"] = len(weights)
    model["max_wfh_days"] = week.max_wfh
    model["wanted_number_days"] = [{d} for d in week.requests]
    model["wanted_breaks"] = week.breaks
    model["desired_partners"] = [{j + 1 for j in row} for row in week.partners]
    model.add_string("array[Agents] of int: requested_days = [sum(wanted_number_days[a]) | a in Agents];")
    result = solve_with_history(model, Solver.lookup("chuffed"), weights, total, filled)
    return result["assigned"], result["utilities"]
