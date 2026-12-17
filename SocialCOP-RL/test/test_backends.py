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


class DeskChecks:
    def test_identity_across_rosters(self):
        from uuid import uuid4
        from socialcop_rl.desks import Stakeholder, Week
        from socialcop_rl.policy import TemporalAllocationPolicy
        from socialcop_rl.session import AllocationSession

        a, b, c = [Stakeholder(uuid4(), 1, (0,)) for _ in range(3)]
        first = Week.from_stakeholders(1, 4, [a, b])
        second = Week.from_stakeholders(1, 4, [b, c])
        third = Week.from_stakeholders(1, 4, [c, a])
        env = make_env(self.backend, [first, second, third], temporal=True, compensate=True)
        try:
            obs, _ = env.reset()
            self.assertEqual(set(obs), {"required", "received", "valuation", "balance"})
            obs, _, _, _, info = env.step_with_order([1., -1.], [1, 0])
            self.assertEqual(info["ids"], (a.id, b.id))
            self.assertEqual(info["next_ids"], (b.id, c.id))
            np.testing.assert_allclose(obs["balance"], np.tanh([-0.5, 0]))
            np.testing.assert_allclose(obs["valuation"], [info["utilities"][1] / 13, 0])
            saved = env.history[a.id]
            obs, _, _, _, _ = env.step_with_order([-1., 1.], [0, 1])
            self.assertEqual(env.history[a.id], saved)
            np.testing.assert_allclose(obs["balance"], np.tanh([-0.5, 0.5]))
            self.assertEqual(obs["valuation"][1], saved.utility)
            env.step_with_order([-1., 1.], [1, 0])
            self.assertEqual(env.history[c.id].wins, 1)
            env.reset()
            self.assertEqual(env.history, {})
            policy = TemporalAllocationPolicy(env.observation_space, env.action_space, lambda _: 0.)
        finally:
            env.close()

        session = AllocationSession(policy, self.backend, compensate=True, seed=7)
        self.assertEqual(set(session.allocate(first)), {a.id, b.id})
        saved = session.history[a.id]
        session.allocate(Week.from_stakeholders(1, 4, [b]))
        self.assertEqual(session.history[a.id], saved)
        session.allocate(Week.from_stakeholders(1, 4, [c, b, a]))
        self.assertEqual([session.history[p.id].total for p in (a, b, c)], [2, 3, 1])
        self.assertAlmostEqual(session.history[a.id].claims, saved.claims + 1/3)

    def test_compensation_overrides_opposing_policy_and_resets(self):
        week = examples()["one_desk"]
        env = make_env(self.backend, [week] * 5, temporal=True, compensate=True)
        try:
            action = np.array([1., -1., -1., -1., -1.])
            order = [2, 4, 1, 0, 3]
            env.reset()
            for _ in range(5):
                _, _, _, _, info = env.step_with_order(action, order)
                np.testing.assert_array_equal(info["received"], np.ones(5))
            np.testing.assert_array_equal(info["wins"], np.ones(5))
            env.reset()
            _, _, _, _, info = env.step_with_order(action, order)
            np.testing.assert_array_equal(info["wins"], [1, 0, 0, 0, 0])
        finally:
            env.close()

    def test_mixed_temporal_replay(self):
        from socialcop_rl.policy import TemporalAllocationPolicy
        from socialcop_rl.replay_audit import replay

        env = make_env(self.backend, temporal=True)
        try:
            policy = TemporalAllocationPolicy(env.observation_space, env.action_space, lambda _: 0.0)
            report = replay(policy, self.backend, seed=42, rounds=4, compensate=True)
            np.testing.assert_allclose(report["claims"], [0.4 + 0.25 + 0.5 + 2/3,
                                                         0.4 + 0.25 + 2/3, 0.4,
                                                         0.4 + 0.25 + 2/3, 0.4 + 0.25 + 0.5])
        finally:
            env.close()

    def score(self, week):
        env = make_env(self.backend, [week])
        env.reset(seed=42)
        env.total = np.array([4., 3., 1., 2., 0.])
        env.filled = np.array([2., 1., 1., 0., 0.])
        history = env.total.copy(), env.filled.copy()
        weights = np.array([0, 50, 100, 150, 200])
        _, _, done, _, info = env.step_with_order(weights / 100 - 1, [2, 4, 0, 1, 3])
        self.assertTrue(done)
        return check_schedule(self, week, info, history, weights)

    def test_weekly_schedules(self):
        weeks = examples()
        weeks["partners"] = replace(weeks["2"], partners=[[1, 2], [4], [], [0], [3]])
        for name, week in weeks.items():
            with self.subTest(week=name):
                self.score(week)

    def test_one_desk_objective(self):
        # Everyone gets one day. Monday adds one utility point to the
        # highest-weight person's 15. The lowest past-plus-current credit is 1/3.
        self.assertEqual(self.score(examples()["one_desk"]), (15, 33, 15 * 500 + 200))

    def test_labels_and_directed_partners(self):
        week = replace(examples()["2"], partners=[[1, 2], [4], [], [0], [3]])
        order = np.array([4, 3, 0, 2, 1])
        outcomes = []
        for perm in [np.arange(5), order]:
            env = make_env(self.backend, weeks=[week.permute(perm)])
            env.reset(seed=7)
            _, reward, _, _, info = env.step_with_order(
                np.linspace(-1, 1, 5)[perm], np.argsort(perm)[[1, 3, 0, 4, 2]])
            outcomes.append((reward, np.array(info["schedule"])[np.argsort(perm)]))
        self.assertAlmostEqual(outcomes[0][0], outcomes[1][0])
        np.testing.assert_array_equal(outcomes[0][1], outcomes[1][1])

    def test_ledger_uses_person_order_and_resets(self):
        env = make_env(self.backend, [examples()["one_desk"]] * 2, temporal=True)
        obs, _ = env.reset(seed=42)
        np.testing.assert_array_equal(obs["balance"], np.zeros(5))
        expected = np.zeros(5)
        for order in ([2, 4, 0, 1, 3], [3, 1, 4, 2, 0]):
            obs, _, _, _, info = env.step_with_order(np.zeros(5), order)
            expected += [int(row[0] is not None) - 0.2 for row in info["schedule"]]
            np.testing.assert_allclose(info["balance"], expected)
            np.testing.assert_allclose(obs["balance"], np.tanh(expected))
        np.testing.assert_array_equal(env.reset()[0]["balance"], np.zeros(5))

    def test_equal_chances_for_monday(self):
        env = make_env(self.backend, weeks=[examples()["one_desk"]])
        winners = []
        for i in range(5):
            env.reset()
            _, _, _, _, info = env.step_with_order(np.zeros(5), np.roll(np.arange(5), i))
            winners.extend(j for j, row in enumerate(info["schedule"]) if row[0] is not None)
        self.assertCountEqual(winners, range(5))


@unittest.skipUnless(importlib.util.find_spec("cpmpy"), "Install the cpmpy extra")
class CPMpyTest(DeskChecks, unittest.TestCase):
    backend = "cpmpy"

    def test_large_population(self):
        from socialcop_rl.population_audit import preferred_day_week
        week = preferred_day_week(100, split=True)
        env = make_env(self.backend, [week], temporal=True)
        env.reset(seed=42)
        _, _, _, _, info = env.step(np.zeros(100))
        np.testing.assert_array_equal(info["received"], np.ones(100))
        self.assertEqual(sum(info["wins"]), 40)
        self.assertAlmostEqual(sum(info["claims"]), 40)


@unittest.skipUnless(HAS_MINIZINC, "Install the minizinc extra and Chuffed")
class MiniZincTest(DeskChecks, unittest.TestCase):
    backend = "minizinc"
