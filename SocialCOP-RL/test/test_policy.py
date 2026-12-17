"""Policy properties, including after optimization and serialization."""

import itertools
from pathlib import Path
import sys
from io import BytesIO
import unittest

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import PPO
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from socialcop_rl.policy import AttentionAllocationPolicy, EquivariantPolicy, FairAllocationPolicy, MonotoneAllocationPolicy, TemporalAllocationPolicy


class AllocationFixture(gym.Env):
    def __init__(self, count=5, temporal=False):
        self.observation_space = spaces.Dict({
            key: spaces.Box(0, 1, (count,), dtype=np.float32)
            for key in ("required", "received", "valuation")
        })
        if temporal:
            self.observation_space["balance"] = spaces.Box(-1, 1, (count,), dtype=np.float32)
        self.action_space = spaces.Box(-1, 1, (count,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.obs = {k: self.np_random.random(s.shape, dtype=np.float32)
                    for k, s in self.observation_space.spaces.items()}
        return self.obs, {}

    def step(self, action):
        target = self.obs["required"] - self.obs["received"]
        reward = -float(np.square(action - target).mean())
        return self.reset()[0], reward, False, False, {}


class PolicyTest(unittest.TestCase):
    policy = EquivariantPolicy

    def build(self, count=5):
        return PPO(self.policy, AllocationFixture(count, issubclass(self.policy, TemporalAllocationPolicy)), n_steps=8,
                   batch_size=4, n_epochs=2, seed=42, device="cpu")

    @torch.no_grad()
    def check_symmetry(self, policy):
        # Exhaust the entire group S5 in a single batch.
        perms = torch.tensor(list(itertools.permutations(range(5))))
        obs = {k: torch.rand(1, 5) for k in policy.observation_space.spaces}
        batch = {k: v[0, perms] for k, v in obs.items()}
        actions = torch.rand(1, 5)
        values, logp, entropy = policy.evaluate_actions(batch, actions[0, perms])
        law = policy.get_distribution(batch).distribution
        for tensor in (law.mean, law.stddev):
            torch.testing.assert_close(tensor, tensor[0, perms], atol=1e-6, rtol=1e-5)
        for tensor in (values, logp, entropy):
            torch.testing.assert_close(tensor, tensor[:1].expand_as(tensor), atol=2e-6, rtol=1e-5)
        self.assertGreater(law.mean[0].std().item(), 1e-6)

    @torch.no_grad()
    def test_population_transfer(self):
        source = self.build().policy
        obs = {k: torch.rand(2, 5) for k in source.observation_space.spaces}
        original = source.get_distribution(obs).distribution
        for count in (10, 20, 100):
            target = source.for_population(count)
            for name, value in source.state_dict().items():
                self.assertTrue(torch.equal(value, target.state_dict()[name]))
            # Replication preserves all mean/max summaries. Each copy must
            # keep the original score, even for asymmetric person profiles.
            copies = count // 5
            larger = {key: value.repeat(1, copies) for key, value in obs.items()}
            law = target.get_distribution(larger).distribution
            torch.testing.assert_close(law.mean, original.mean.repeat(1, copies))
            torch.testing.assert_close(law.stddev, original.stddev.repeat(1, copies))
            torch.testing.assert_close(target.predict_values(larger), source.predict_values(obs))
        self.assertEqual(source.action_space.shape, (5,))
        with self.assertRaises(ValueError):
            source.for_population(0)

    def test_training_and_reload(self):
        model = self.build()
        self.check_symmetry(model.policy)
        before = model.policy.mlp_extractor.score[-1].weight.detach().clone()
        model.learn(16)
        self.assertFalse(torch.equal(before, model.policy.mlp_extractor.score[-1].weight))
        self.check_symmetry(model.policy)
        with BytesIO() as checkpoint:
            model.save(checkpoint)
            checkpoint.seek(0)
            restored = PPO.load(checkpoint, device="cpu")
            self.check_symmetry(restored.policy)
            obs = model.observation_space.sample()
            np.testing.assert_allclose(model.predict(obs, deterministic=True)[0],
                                       restored.predict(obs, deterministic=True)[0])

    def test_identical_people_get_identical_means(self):
        for count in (1, 3, 7):
            model = self.build(count)
            obs = {key: np.full(count, 0.3, dtype=np.float32) for key in model.observation_space.spaces}
            action, _ = model.predict(obs, deterministic=True)
            np.testing.assert_allclose(action, action[0], atol=1e-6)

    def test_rejects_position_specific_bounds(self):
        env = AllocationFixture()
        env.action_space.high[0] = 0.5
        with self.assertRaisesRegex(ValueError, "bounds"):
            PPO(self.policy, env)


class FairPolicyTest(PolicyTest):
    policy = FairAllocationPolicy


class MonotonePolicyTest(PolicyTest):
    policy = MonotoneAllocationPolicy

    @torch.no_grad()
    def check_symmetry(self, policy):
        super().check_symmetry(policy)
        # Change only one person's service history at a time, holding all
        # preferences and the four other people's histories fixed.
        for person in range(5):
            batch = {key: torch.rand(1, 5).repeat(101, 1)
                     for key in policy.observation_space.spaces}
            batch["required"][:, person] = 0.6
            batch["received"][:, person] = torch.linspace(0, 1, 101)
            law = policy.get_distribution(batch).distribution
            means = law.mean[:, person]
            self.assertTrue(torch.all(means.diff() <= 1e-6))
            self.assertGreater(means[0].item(), means[-1].item())
            others = law.mean[:, torch.arange(5) != person]
            torch.testing.assert_close(others, others[:1].expand_as(others))
            batch["required"][:, person] = 0
            idle = policy.get_distribution(batch).distribution.mean
            torch.testing.assert_close(idle, idle[:1].expand_as(idle))


class TemporalPolicyTest(MonotonePolicyTest):
    policy = TemporalAllocationPolicy

    @torch.no_grad()
    def check_symmetry(self, policy):
        super().check_symmetry(policy)
        for i in range(5):
            obs = {k: torch.full((101, 5), 0.4) for k in policy.observation_space.spaces}
            obs["balance"][:, i] = torch.linspace(-1, 1, 101)
            means = policy.get_distribution(obs).distribution.mean
            self.assertTrue(torch.all(means[:, i].diff() <= 1e-6))
            self.assertGreater(means[0, i].item(), means[-1, i].item())
            others = means[:, torch.arange(5) != i]
            torch.testing.assert_close(others, others[:1].expand_as(others))
            obs["required"][:, i] = 0
            idle = policy.get_distribution(obs).distribution.mean
            torch.testing.assert_close(idle, idle[:1].expand_as(idle))


class AttentionPolicyTest(TemporalPolicyTest):
    policy = AttentionAllocationPolicy

    def test_attention_learns_and_transfers_to_six(self):
        model = self.build()
        layer = model.policy.mlp_extractor.actor_encoder[-1]
        before = layer.qkv.weight.detach().clone()
        model.learn(16)
        self.assertFalse(torch.equal(before, layer.qkv.weight))
        policy = model.policy.for_population(6)
        # Move one distinctive profile through all six positions, including
        # the position that did not exist during training.
        obs = {k: torch.full((6, 6), 0.4) for k in policy.observation_space.spaces}
        obs["valuation"] = torch.eye(6)
        means = policy.get_distribution(obs).distribution.mean
        special = means.diagonal()
        ordinary = means[~torch.eye(6, dtype=torch.bool)]
        torch.testing.assert_close(special, special[0].expand_as(special))
        torch.testing.assert_close(ordinary, ordinary[0].expand_as(ordinary))
        self.assertGreater(abs((special[0] - ordinary[0]).item()), 1e-7)


class TrainingAuditTest(unittest.TestCase):
    def test_paired_updates_and_position_sensitive_control(self):
        from socialcop_rl.training_audit import audit_update

        for policy in (EquivariantPolicy, FairAllocationPolicy, MonotoneAllocationPolicy,
                       TemporalAllocationPolicy, AttentionAllocationPolicy, "MultiInputPolicy"):
            with self.subTest(policy=policy):
                env = AllocationFixture(3, temporal=policy in (TemporalAllocationPolicy, AttentionAllocationPolicy))
                report = audit_update(env, policy)
                self.assertEqual(report["permutations"], 6)
                self.assertEqual(report["optimizer_steps"], 4)
                errors = report["max_error"]
                if policy == "MultiInputPolicy":
                    self.assertGreater(errors["gradient"], 1e-4)
                    self.assertGreater(errors["mean"], 1e-4)
                else:
                    self.assertLess(max(errors.values()), 1e-5)
