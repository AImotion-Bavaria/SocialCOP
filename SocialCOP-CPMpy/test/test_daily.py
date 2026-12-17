from copy import deepcopy
from itertools import product
from math import prod

import pytest

from socialcop_web.solver import solve_allocation
from socialcop_web.adaptation import preview_adaptation
from socialcop_web.chat import answer_intent


def scenario():
    return {'participants': [{'name': 'A', 'preferences': [10, 2, 6, 9]},
                             {'name': 'B', 'preferences': [8, 9, 10, 3]}],
            'resources': [{'name': f'{resource}-{day}', 'day': day, 'capacity': 1}
                          for day in ('2027-05-12', '2027-05-13') for resource in ('X', 'Y')],
            'planning': {'mode': 'daily', 'days': ['2027-05-12', '2027-05-13']},
            'objective': 'utilitarian', 'explain': False}


@pytest.mark.parametrize('objective', ['utilitarian', 'rawls', 'nash', 'leximin'])
@pytest.mark.parametrize('minimum', [0, 7, 10])
def test_daily_matches_enumerated_objective(objective, minimum):
    s = scenario()
    s.update(objective=objective, minimum_utility=minimum)
    choices = []
    for a, b in product((0, 1), repeat=2):
        indices = (a, 1-a, 2+b, 3-b)
        values = [s['participants'][i % 2]['preferences'][j] for i, j in enumerate(indices)]
        if min(values) < minimum:
            continue
        key = {'utilitarian': sum(values), 'rawls': min(values), 'nash': prod(values),
               'leximin': tuple(sorted(values))}[objective]
        choices.append(key)
    result = solve_allocation(s)
    assert result['status'] == ('optimal' if choices else 'infeasible')
    if choices:
        assert len(result['assignments']) == 4
        assert len({(r['participant'], r['day']) for r in result['assignments']}) == 4
        value = result['metrics'][objective]
        assert (tuple(value) if isinstance(value, list) else value) == max(choices)
        assert all(r['used'] <= r['capacity'] for r in result['resource_loads'])


def test_daily_forbid_lock_minimum_and_preview_keep_each_day():
    before = scenario()
    after = deepcopy(before)
    after['locks'] = [{'participant': 0, 'resource': 1}, {'participant': 0, 'resource': 2}]
    saved = deepcopy((before, after))
    result = preview_adaptation(before, after)
    assert (before, after) == saved
    assert result['can_apply']
    assert len(result['reassignments']) == 4
    assert {r['day'] for r in result['reassignments']} == {'2027-05-12', '2027-05-13'}
    after['custom_constraints'] = [{'type': 'forbid', 'participant': 'A', 'resources': ['Y-2027-05-12'], 'minimum': None}]
    assert not preview_adaptation(before, after)['can_apply']
    after.pop('custom_constraints')
    after['custom_constraints'] = [{'type': 'minimum_utility', 'participant': 'A', 'resources': [], 'minimum': 5}]
    assert solve_allocation(after)['status'] == 'infeasible'  # 2 on day one; total 8 must not hide it


def test_daily_require_allows_one_named_option_per_referenced_day():
    s = scenario()
    s['custom_constraints'] = [{'type': 'require', 'participant': 'A',
                               'resources': ['Y-2027-05-12', 'X-2027-05-13'], 'minimum': None}]
    result = solve_allocation(s)
    assert result['status'] == 'optimal'
    assert {r['resource'] for r in result['assignments'] if r['participant'] == 'A'} == {'Y-2027-05-12', 'X-2027-05-13'}


def test_daily_envy_and_counterfactual_report_all_days():
    s = scenario()
    s['envy_free'] = True
    assert solve_allocation(s)['metrics']['envy_pairs'] == 0
    s.pop('envy_free')
    answer = answer_intent(s, {'action': 'counterfactual', 'participant': 'A', 'resource': 'Y-2027-05-12'})
    assert answer['evidence']['status'] == 'optimal'
    assert len(answer['evidence']['reassignments']) == 2
    assert all(r['day'] == '2027-05-12' for r in answer['evidence']['reassignments'])


@pytest.mark.parametrize('days', [[], ['2027-05-12', '2027-05-12'], ['2027-02-30'], ['20270512']])
def test_daily_rejects_invalid_days(days):
    s = scenario()
    s['planning']['days'] = days
    with pytest.raises(ValueError):
        solve_allocation(s)


def test_daily_capacity_is_not_artificially_one_and_days_are_not_comparable():
    s = scenario()
    s['resources'][0]['capacity'] = 2
    s['locks'] = [{'participant': 0, 'resource': 0}, {'participant': 1, 'resource': 0}]
    assert solve_allocation(s)['status'] == 'optimal'
    after = deepcopy(s)
    after['planning']['days'] = ['2027-05-12']
    after['resources'] = after['resources'][:2]
    for p in after['participants']:
        p['preferences'] = p['preferences'][:2]
    result = preview_adaptation(s, after)
    assert result['can_apply'] and not result['metrics_comparable']
    assert result['metric_deltas'] == {}


def test_daily_rejects_missing_day_and_overflowing_nash_encoding():
    s = scenario()
    s['resources'][0].pop('day')
    with pytest.raises(ValueError, match='Planungstag'):
        solve_allocation(s)
    s = scenario()
    s['objective'] = 'nash'
    s['participants'] *= 5
    with pytest.raises(ValueError, match='18 Person-Tage'):
        solve_allocation(s)


def test_daily_does_not_reuse_single_assignment_reference_evaluator():
    from socialcop_web.semantic_eval import compare_rule
    with pytest.raises(ValueError, match='Tagesplaene'):
        compare_rule(scenario(), {}, [])


def test_daily_nash_supports_eighteen_bounded_participant_days():
    s = scenario()
    s['objective'] = 'nash'
    days = [f'2027-05-{day:02d}' for day in range(1, 10)]
    s['planning']['days'] = days
    s['resources'] = [{'name': f'{r}-{day}', 'day': day, 'capacity': 1} for day in days for r in ('X', 'Y')]
    s['participants'] = [{'name': 'A', 'preferences': [10, 9] * 9},
                         {'name': 'B', 'preferences': [9, 10] * 9}]
    result = solve_allocation(s)
    assert result['status'] == 'optimal'
    assert len(result['assignments']) == 18
    assert result['metrics']['nash'] == 10 ** 18
