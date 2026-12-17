import pytest
from cpmpy import boolvar

from socialcop_cpmpy import mus


def test_fairness_creates_a_conflict_between_soft_requests():
    first, second, unrelated = boolvar(shape=3)
    fair = [first == second]
    hard = [first + second <= 1]

    conflict = mus([first, unrelated], fair, hard)

    assert len(conflict) == 1
    assert conflict[0] is first
    with pytest.raises(AssertionError, match="model must be UNSAT"):
        mus([first, unrelated], [], hard)


def test_searches_soft_and_fair_when_removing_all_soft_cannot_restore_feasibility():
    first, second = boolvar(shape=2)
    other_request = ~first

    conflict = mus([first, other_request], [second], [~second])

    assert {id(constraint) for constraint in conflict} in (
        {id(first), id(other_request)},
        {id(second)},
    )


def test_fairness_can_conflict_with_hard_constraints_on_its_own():
    assigned = boolvar()

    conflict = mus([], [assigned], [~assigned])

    assert len(conflict) == 1
    assert conflict[0] is assigned


def test_infeasible_hard_constraints_have_an_empty_conflict():
    assigned = boolvar()

    assert mus([], [], [assigned, ~assigned]) == []
