import itertools

import numpy as np
import torch

from .allocation import metrics


@torch.no_grad()
def audit(policy, observation, *, samples=None, seed=42):
    """Check all permutations for small groups, or seeded samples on request."""
    n = len(observation["required"])
    if samples is None:
        if n > 7:
            raise ValueError("Set samples explicitly for groups larger than seven")
        orders = list(itertools.permutations(range(n)))
    else:
        if samples < 1:
            raise ValueError("Expected a positive number of permutations")
        rng = np.random.default_rng(seed)
        orders = np.stack([np.arange(n)] + [rng.permutation(n) for _ in range(samples)])
    permutations = torch.as_tensor(orders, device=policy.device)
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
    excess = 0
    utility = 0
    error = 0
    for _ in range(weeks):
        if model is None:
            action = np.zeros(env.action_space.shape)
        else:
            report = audit(model.policy, obs)
            error = max(error, *report.values())
            action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(action)
        demand, assigned = info["required"], info["received"]
        excess += np.maximum(assigned - demand, 0).sum()
        utility += info["utilities"].mean()
    records = list(env.history.values())
    total = np.array([h.total for h in records])
    filled = np.array([h.filled for h in records])
    coverage = np.divide(filled, total, out=np.ones_like(total), where=total > 0)
    scores = metrics(total, filled, coverage, total > 0)
    scores.update(excess_days=float(excess), mean_utility=float(utility / weeks),
                  symmetry_error=error if model is not None else None)
    if "balance" in info:
        wins = np.array([h.wins for h in records])
        claims = np.array([h.claims for h in records])
        scores["contested_days"] = dict(ids=list(map(str, env.history)), wins=wins.tolist(),
                                        claims=claims.tolist(), balance=(wins - claims).tolist())
    if error > 1e-5:
        raise AssertionError(f"Permutation error {error}")
    return scores
