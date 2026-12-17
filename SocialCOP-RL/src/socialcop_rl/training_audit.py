"""Check whether relabeling a fixed rollout changes a real PPO update."""

import argparse
from copy import deepcopy
from itertools import permutations
import json

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import torch

from .desks import make_env
from .policy import AttentionAllocationPolicy, TemporalAllocationPolicy


class _Capture(BaseCallback):
    def _on_step(self):
        return True

    def _on_rollout_end(self):
        # Before PPO flattens the time and environment axes for minibatching.
        self.buffer = deepcopy(self.model.rollout_buffer)


def audit_update(env, policy, seed=42):
    """Train disposable CPU policies on one rollout, with fixed minibatch order."""
    count = env.action_space.shape[0]
    if not 2 <= count <= 5:
        raise ValueError("The exhaustive training audit supports two to five people")
    model = PPO(policy, env, n_steps=8, batch_size=4, n_epochs=2, seed=seed, device="cpu")
    capture = _Capture()
    initial = deepcopy(model.policy.state_dict())
    optimizer = model.policy.optimizer
    initial_optimizer = deepcopy(optimizer.state_dict())
    model.learn(total_timesteps=8, callback=capture)
    data = capture.buffer
    probe = {key: torch.as_tensor(x[:, 0], dtype=torch.float32)
             for key, x in data.observations.items()}

    def vector(items):
        return torch.cat([x.detach().flatten() for x in items])

    def record_gradient(*_):
        gradients.append(vector(p.grad for p in model.policy.parameters() if p.grad is not None))

    errors = dict(gradient=0., parameters=0., mean=0., std=0., value=0.)
    reference = None
    draws = 0
    with optimizer.register_step_pre_hook(record_gradient):
        for order in permutations(range(count)):
            model.policy.load_state_dict(initial)
            optimizer.load_state_dict(deepcopy(initial_optimizer))
            model._n_updates = 0
            buf = deepcopy(data)
            # Returns, advantages and old joint log probabilities are scalars
            # per transition. Only person-indexed quantities change order.
            for key, values in data.observations.items():
                buf.observations[key] = values[..., order].copy()
            buf.actions = data.actions[..., order].copy()
            model.rollout_buffer = buf
            np.random.seed(seed)
            torch.manual_seed(seed)
            gradients = []
            model.train()
            with torch.no_grad():
                law = model.policy.get_distribution(probe).distribution
                outputs = dict(gradient=torch.stack(gradients),
                               parameters=vector(model.policy.parameters()),
                               mean=law.mean, std=law.stddev,
                               value=model.policy.predict_values(probe))
            if reference is None:
                # The first ordering is the identity.
                reference = {key: value.clone() for key, value in outputs.items()}
                if not outputs["gradient"].abs().any():
                    raise AssertionError("PPO supplied no nonzero gradients")
            for key, tensor in outputs.items():
                delta = (tensor - reference[key]).abs().max().item()
                if not np.isfinite(delta):
                    raise AssertionError(f"Nonfinite {key} error")
                errors[key] = max(errors[key], delta)
            draws += 1
    return {"permutations": draws, "optimizer_steps": len(gradients), "max_error": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpmpy", "minizinc"], default="cpmpy")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for policy in (TemporalAllocationPolicy, AttentionAllocationPolicy, "MultiInputPolicy"):
        env = make_env(args.backend, temporal=True)
        try:
            report = audit_update(env, policy, args.seed)
        finally:
            env.close()
        name = policy if isinstance(policy, str) else policy.__name__
        print(json.dumps({"policy": name, **report}), flush=True)
        if not isinstance(policy, str) and max(report["max_error"].values()) > 1e-5:
            raise AssertionError("PPO update exceeded the symmetry tolerance")


if __name__ == "__main__":
    main()
