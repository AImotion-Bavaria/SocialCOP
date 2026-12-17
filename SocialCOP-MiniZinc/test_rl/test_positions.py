"""Exercise the actual policy, slot mapping, MiniZinc model and returned schedule."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from stable_baselines3 import PPO

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC), str(SRC / "experiments")]
from audit_positions import check_lottery, desk_experiment
from experiment_runner_normalized import GiniEnv
from socialcop_rl.allocation import FairAllocationEnv
from socialcop_rl.policy import MonotoneAllocationPolicy


def write_week(path, order):
    # Reindex a directed preference graph on both axes. DZN uses one-based IDs.
    partner = np.array([1, 3, 0, 4, 2])
    inverse = np.argsort(order)
    fields = {
        "wanted_days": ["{Mon}", "{Tue}", "{Wed}", "{Thu}", "{Fri}"],
        "wanted_number_days": ["{4}", "{1}", "{3}", "{2}", "{1}"],
        "wanted_breaks": ["false", "true", "true", "false", "false"],
        "desired_partners": ["{%d}" % (inverse[i] + 1) for i in partner],
    }
    text = "Tables = {A, B}; n_agents = 5; max_wfh_days = 4;\n"
    for name, values in fields.items():
        text += name + " = [" + ", ".join(values[i] for i in order) + "];\n"
    path.write_text(text)


class PositionTest(unittest.TestCase):
    def test_one_desk_all_positions(self):
        env = FairAllocationEnv(GiniEnv(desk_experiment(), None))
        model = PPO(MonotoneAllocationPolicy, env, seed=42, device="cpu")
        rotations = [np.roll(np.arange(5), i) for i in range(5)]
        np.testing.assert_array_equal(check_lottery(model, env, rotations), np.ones(5))

    def test_relabeling_people_preserves_assignments(self):
        model = None
        with tempfile.TemporaryDirectory() as tmp:
            for index, order in enumerate((np.arange(5), np.array([2, 4, 1, 0, 3]))):
                path = Path(tmp) / f"week{index}.dzn"
                write_week(path, order)
                exp = desk_experiment()
                exp.model_inst = (exp.model_inst[0], [str(path)])
                env = FairAllocationEnv(GiniEnv(exp, None))
                env.reset(seed=13)
                env.total = np.array([3, 1, 2, 4, 5], dtype=float)[order]
                env.filled = np.array([2, 1, 0, 3, 1], dtype=float)[order]
                env.coverage = env.filled / env.total
                if model is None:
                    model = PPO(MonotoneAllocationPolicy, env, seed=42, device="cpu")
                action, _ = model.predict(env.observe(), deterministic=True)
                # Couple both draws so exactly the same people occupy the same slots.
                slots = np.argsort(order)[[1, 4, 0, 2, 3]]
                obs, reward, _, _, info = env.step_with_order(action, slots)
                restored = np.argsort(order)
                outputs = [action, info["received"], info["utilities"], info["schedule"], *obs.values()]
                outputs = [np.asarray(v)[restored] for v in outputs]
                if index == 0:
                    expected, expected_reward = outputs, reward
                else:
                    self.assertAlmostEqual(expected_reward, reward)
                    for left, right in zip(expected, outputs):
                        if left.dtype.kind == "f":
                            np.testing.assert_allclose(left, right, atol=1e-6)
                        else:
                            np.testing.assert_array_equal(left, right)
