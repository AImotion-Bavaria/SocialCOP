from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from socialcop_rl.allocation import FairAllocationEnv, read_requests


class Fixture:
    def __init__(self):
        folder = Path(__file__).resolve().parents[1] / "src/models/table_assignment"
        files = [f"{i}_generic_preferences.dzn" for i in range(4)]
        self.experiment = SimpleNamespace(path=folder, model_inst=(None, files), num_agents=5)
        self.action_space = spaces.Box(-1, 1, (5,), dtype=np.float64)
        self.observation_space = spaces.Dict({
            key: spaces.Box(0, 1, (5,), dtype=np.float64)
            for key in ("required", "received", "valuation")
        })
        self.requests = [read_requests(folder / "data" / f, 5) for f in files]

    def allocate(self, action, *, history, person_at):
        self.person_at = person_at.copy()
        return self.requests[self.index], np.asarray(action) + 1, np.full(5, 12.0)

    def close(self):
        pass


class AllocationTest(unittest.TestCase):
    def test_current_demand_and_history(self):
        env = FairAllocationEnv(Fixture())
        first, _ = env.reset()
        np.testing.assert_array_equal(first["required"], [1, 0, 0, 0, 0])
        second, _, _, _, _ = env.step(np.zeros(5))
        np.testing.assert_allclose(second["required"], [0.8, 0.2, 0.8, 0.2, 0.2])
        np.testing.assert_allclose(second["received"], [0.2, 1, 1, 1, 1])
        np.testing.assert_array_equal(first["received"], np.ones(5))
        third, _, _, _, _ = env.step(np.ones(5))
        np.testing.assert_allclose(third["received"], [3/9, 1, 0.5, 1, 1])
        self.assertTrue(env.observation_space.contains(third))

    def test_oversupply_never_earns_extra_credit(self):
        env = FairAllocationEnv(Fixture())
        env.reset()
        env.step(np.zeros(5))
        _, exact, _, _, _ = env.step(np.zeros(5))
        env.reset()
        env.step(np.zeros(5))
        _, excess, _, _, info = env.step(np.array([0, 1, 0, 1, 1]))
        self.assertLess(excess, exact)
        self.assertEqual(info["excess_days"], 3)

    def test_seeded_order_and_horizon(self):
        env = FairAllocationEnv(Fixture(), shuffle=True)
        previous = None
        for _ in range(2):
            env.reset(seed=19)
            order = []
            for i in range(4):
                _, _, done, _, _ = env.step(np.zeros(5))
                order.append(env.base.index)
                self.assertEqual(done, i == 3)
            self.assertCountEqual(order, range(4))
            if previous is not None:
                self.assertEqual(order, previous)
            previous = order
            with self.assertRaises(RuntimeError):
                env.step(np.zeros(5))

    def test_fresh_reproducible_lottery(self):
        env = FairAllocationEnv(Fixture())
        draws = []
        for _ in range(2):
            env.reset(seed=42)
            week_orders = []
            for week in range(4):
                env.step(np.zeros(5))
                self.assertCountEqual(env.base.person_at, range(5))
                week_orders.append(tuple(env.base.person_at))
            self.assertGreater(len(set(week_orders)), 1)
            draws.append(week_orders)
        self.assertEqual(draws[0], draws[1])

    def test_rejects_duplicate_slots(self):
        env = FairAllocationEnv(Fixture())
        env.reset()
        with self.assertRaisesRegex(ValueError, "permutation"):
            env.step_with_order(np.zeros(5), [0, 1, 2, 3, 3])

    def test_gym_api(self):
        check_env(FairAllocationEnv(Fixture(), shuffle=True), skip_render_check=True)
