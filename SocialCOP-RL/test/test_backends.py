"""Check actual schedules, not just model status or the learned priorities."""

from dataclasses import replace
import importlib.util
import shutil
import unittest

import numpy as np

from socialcop_rl.desks import examples, make_env

HAS_MINIZINC = bool(shutil.which("minizinc") and importlib.util.find_spec("minizinc"))


def check_schedule(case, week, info, history, weights):
    schedule = info["schedule"]
    case.assertEqual(len(schedule), len(week.requests))
    for day in zip(*schedule, strict=True):
        desks = [d for d in day if d is not None]
        case.assertLessEqual(len(desks), week.desks)
        case.assertEqual(len(desks), len(set(desks)))
    days = [{d for d, desk in enumerate(row) if desk is not None} for row in schedule]
    utility = []
    for i, present in enumerate(days):
        case.assertEqual(len(schedule[i]), 5)
        case.assertGreaterEqual(len(present), 5 - week.max_wfh)
        missed = len(set(week.wanted[i]) - present)
        deviation = abs(len(present) - week.requests[i])
        no_break = week.breaks[i] and any(d + 1 in present for d in present)
        missing = sum(not (present & days[j]) for j in week.partners[i])
        utility.append(11 + len(days) - missed - deviation - no_break - missing)
    received = np.array(list(map(len, days)))
    np.testing.assert_array_equal(info["received"], received)
    np.testing.assert_array_equal(info["utilities"], utility)
    demand, credit = history
    shortfall = np.maximum(week.requests - received, 0)
    total = demand + week.requests
    covered = credit + week.requests - shortfall
    floor = min((int(100 * c // t) for c, t in zip(covered, total) if t), default=100)
    return min(utility), floor, int(weights @ utility - 200 * (shortfall @ shortfall))


class DeskTest(unittest.TestCase):
    def score(self, backend, week):
        env = make_env(backend, [week])
        env.reset(seed=42)
        env.total = np.array([4., 3., 1., 2., 0.])
        env.filled = np.array([2., 1., 1., 0., 0.])
        history = env.total.copy(), env.filled.copy()
        weights = np.array([0, 50, 100, 150, 200])
        _, _, done, _, info = env.step_with_order(weights / 100 - 1, [2, 4, 0, 1, 3])
        self.assertTrue(done)
        return check_schedule(self, week, info, history, weights)

    def test_cpmpy(self):
        for week in examples().values():
            self.score("cpmpy", week)

    def test_labels_and_directed_partners(self):
        week = replace(examples()["2"], partners=[[1, 2], [4], [], [0], [3]])
        order = np.array([4, 3, 0, 2, 1])
        outcomes = []
        for perm in [np.arange(5), order]:
            env = make_env(weeks=[week.permute(perm)])
            env.reset(seed=7)
            _, reward, _, _, info = env.step_with_order(
                np.linspace(-1, 1, 5)[perm], np.argsort(perm)[[1, 3, 0, 4, 2]])
            outcomes.append((reward, np.array(info["schedule"])[np.argsort(perm)]))
        self.assertAlmostEqual(outcomes[0][0], outcomes[1][0])
        np.testing.assert_array_equal(outcomes[0][1], outcomes[1][1])

    @unittest.skipUnless(HAS_MINIZINC, "Optional MiniZinc installation with Chuffed required")
    def test_identical_optimum_for_both_solvers(self):
        weeks = examples()
        weeks["partners"] = replace(weeks["2"], partners=[[1, 2], [4], [], [0], [3]])
        for name, week in weeks.items():
            with self.subTest(week=name):
                self.assertEqual(self.score("cpmpy", week), self.score("minizinc", week))

    def test_equal_chances_for_monday(self):
        env = make_env(weeks=[examples()["one_desk"]])
        winners = []
        for i in range(5):
            env.reset()
            _, _, _, _, info = env.step_with_order(np.zeros(5), np.roll(np.arange(5), i))
            winners.extend(j for j, row in enumerate(info["schedule"]) if row[0] is not None)
        self.assertCountEqual(winners, range(5))
