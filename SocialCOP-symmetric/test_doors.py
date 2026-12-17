import unittest
from io import BytesIO

import numpy as np
from stable_baselines3 import PPO
import torch

from door_bandit import DoorBanditEnv
from experiment import build, evaluate, transfer


class DoorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_seed_exclusion_and_rewards(self):
        env = DoorBanditEnv(5, 1)
        obs, _ = env.reset(seed=42)
        np.testing.assert_array_equal(obs, env.reset(seed=42)[0])
        for _ in range(50):
            obs, _ = env.reset()
            self.assertEqual(obs.sum(), 1)
            self.assertEqual(obs[0], 0)
            self.assertEqual(env.step(obs.argmax())[1:4], (100, True, False))
            env.reset()
            self.assertEqual(env.step(0)[1], -1)

    def test_controls(self):
        pooled = build("pooled", 5, 42).policy
        probs = pooled.get_distribution(torch.eye(5)).distribution.probs
        torch.testing.assert_close(probs, probs[:1].expand_as(probs))
        self.assertAlmostEqual(evaluate(pooled)["greedy"], 0.2)
        for policy in (pooled, build("mlp", 5, 42).policy):
            with self.assertRaises(ValueError):
                transfer(policy, 6)
            self.assertGreater(evaluate(policy)["actor_error"], 1e-4)

    def test_equivariance_training_reload_and_transfer(self):
        for kind in ("sets", "attention"):
            with self.subTest(kind=kind):
                model = build(kind, 5, 42, first=1)
                before = model.policy.mlp_extractor.actor[-1].weight.detach().clone()
                model.learn(128)
                self.assertFalse(torch.equal(before, model.policy.mlp_extractor.actor[-1].weight))
                with BytesIO() as data:
                    model.save(data)
                    data.seek(0)
                    policy = PPO.load(data, device="cpu").policy
                for n, permutations in [(5, 120), (6, 720), (100, 120)]:
                    target = transfer(policy, n)
                    for key, value in model.policy.state_dict().items():
                        self.assertTrue(torch.equal(value, target.state_dict()[key]))
                    result = evaluate(target)
                    self.assertEqual(result["permutations"], permutations)
                    self.assertLess(result["actor_error"], 1e-5)
                    self.assertLess(result["scaled_critic_error"], 1e-5)
                    # Direct check independent of the one-hot permutation shortcut.
                    x = torch.rand(3, n)
                    order = torch.randperm(n)
                    p = target.get_distribution(x).distribution.probs
                    moved = target.get_distribution(x[:, order]).distribution.probs
                    torch.testing.assert_close(moved, p[:, order])
                    torch.testing.assert_close(target.predict_values(x[:, order]), target.predict_values(x))


if __name__ == "__main__":
    unittest.main()
