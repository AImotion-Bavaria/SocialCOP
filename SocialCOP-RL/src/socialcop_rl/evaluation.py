import itertools

import numpy as np
import torch

from .allocation import metrics


@torch.no_grad()
def audit(policy, observation):
    """Measure departures from the symmetry identities for every reordering."""
    n = len(observation["required"])
    if n > 7:
        raise ValueError("Exhaustive audit supports at most seven people")
    permutations = torch.tensor(list(itertools.permutations(range(n))), device=policy.device)
    batch = {key: torch.as_tensor(value, device=policy.device)[permutations]
             for key, value in observation.items()}
    distribution = policy.get_distribution(batch).distribution
    values = policy.predict_values(batch)
    return {
        "mean": (distribution.mean - distribution.mean[0, permutations]).abs().max().item(),
        "std": (distribution.stddev - distribution.stddev[0, permutations]).abs().max().item(),
        "value": (values - values[0]).abs().max().item(),
    }


def evaluate(model, env, weeks, *, seed=42):
    obs, _ = env.reset(seed=seed)
    total = np.zeros(env.action_space.shape)
    filled = np.zeros_like(total)
    excess = 0
    utility = 0
    error = 0
    for _ in range(weeks):
        if model is None:
            action = np.zeros_like(total)
        else:
            report = audit(model.policy, obs)
            error = max(error, *report.values())
            action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(action)
        demand, assigned = info["required"], info["received"]
        total += demand
        filled += np.minimum(demand, assigned)
        excess += np.maximum(assigned - demand, 0).sum()
        utility += info["utilities"].mean()
    coverage = np.divide(filled, total, out=np.ones_like(total), where=total > 0)
    scores = metrics(total, filled, coverage, total > 0)
    scores.update(excess_days=float(excess), mean_utility=float(utility / weeks),
                  symmetry_error=error if model is not None else None)
    if error > 1e-5:
        raise AssertionError(f"Permutation error {error}")
    return scores
