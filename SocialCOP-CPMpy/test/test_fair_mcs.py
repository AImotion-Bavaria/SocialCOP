import pytest
from cpmpy import Model, boolvar

from socialcop_cpmpy import mcs


def test_prefers_soft_removals_even_when_removing_fairness_is_cheaper():
    first, second = boolvar(shape=2)
    soft = [first, second]
    fair = [~(first | second)]

    correction = mcs(soft, fair, [])

    assert {id(rule) for rule in correction} == {id(rule) for rule in soft}


def test_removing_mixed_correction_restores_feasibility():
    first, second = boolvar(shape=2)
    soft = [second]
    fair = [first]
    hard = [~first, ~second]

    correction = mcs(soft, fair, hard)

    assert {id(rule) for rule in correction} == {id(first), id(second)}
    assert Model(hard).solve()
    assert all(not Model(hard, rule).solve() for rule in correction)


def test_feasible_model_needs_no_correction():
    assert mcs([], [], []) == []


def test_infeasible_hard_constraints_have_no_correction():
    assigned = boolvar()

    with pytest.raises(ValueError, match="Hard constraints are infeasible"):
        mcs([], [], [assigned, ~assigned])
