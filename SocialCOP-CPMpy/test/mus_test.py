from cpmpy import Model, boolvar
from cpmpy.tools.explain import mus

thermal, battery = boolvar(
    shape=2,
    name=["thermal_KW12", "battery_KW12"]
)

# Fixed rule: one platform can serve at most one project in KW 12.
hard = [thermal + battery <= 1]

# User requests: both projects want that platform in KW 12.
requests = [
    thermal == 1,
    battery == 1,
]

if not Model(hard + requests).solve(solver="ortools"):
    conflict = mus(requests, hard=hard, solver="ortools")

    print("Conflicting requests:")
    for constraint in conflict:
        print(constraint)