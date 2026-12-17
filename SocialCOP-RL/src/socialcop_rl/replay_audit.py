"""Replay a heterogeneous desk allocation episode under a change of person order."""

import argparse
from contextlib import closing
from dataclasses import replace
import json

import numpy as np
from stable_baselines3 import PPO

from .desks import examples, make_env
from .policy import TemporalAllocationPolicy


def mixed_weeks():
    data = examples()
    return [
        replace(data["1"], partners=[[1], [], [], [2], []]),
        replace(data["one_desk"], requests=[2, 1, 0, 1, 2], max_wfh=5,
                wanted=[[0, 1], [0], [], [0], [0, 1]]),
        replace(data["2"], desks=3),
        data["3"],
    ]


def replay(policy, backend, seed, rounds, *, compensate=False):
    if rounds < 1:
        raise ValueError("Expected positive rounds")
    cycle = mixed_weeks()
    weeks = [cycle[i % len(cycle)] for i in range(rounds)]
    rng = np.random.default_rng(seed)
    # A five-cycle moves every person and differs from its inverse.
    indices = rng.permutation(5)
    order = np.empty_like(indices)
    order[indices] = np.roll(indices, 1)
    inverse = np.argsort(order)
    moved = [week.permute(order) for week in weeks]
    max_error = 0.0
    with (
        closing(make_env(backend, weeks, temporal=True, compensate=compensate)) as left,
        closing(make_env(backend, moved, temporal=True, compensate=compensate)) as right,
    ):
        obs, _ = left.reset(seed=seed)
        other, _ = right.reset(seed=seed)
        for i in range(rounds):
            label = f"seed={seed}, week={i + 1}"
            action, _ = policy.predict(obs, deterministic=True)
            shifted, _ = policy.predict(other, deterministic=True)
            np.testing.assert_allclose(shifted, action[order], atol=1e-5, rtol=0, err_msg=label)
            max_error = max(max_error, float(np.max(np.abs(shifted - action[order]))))
            # Couple the random draw by identity so solver tie breaks are comparable.
            slots = rng.permutation(5)
            obs, reward, _, _, info = left.step_with_order(action, slots)
            other, score, _, _, result = right.step_with_order(shifted, inverse[slots])
            np.testing.assert_allclose(score, reward, atol=1e-12, rtol=0, err_msg=label)
            for original, permuted in ((obs, other), (info, result)):
                for key in ("schedule", "utilities", "wins", "claims", "balance", "received", "required", "valuation"):
                    if key in original:
                        np.testing.assert_array_equal(permuted[key], np.asarray(original[key])[order],
                                                      err_msg=f"{label}, {key}")
        return dict(compensate=compensate, seed=seed, weeks=rounds, order=order.tolist(), max_action_error=max_error,
                    outstanding_claims=float(np.maximum(left.claims - left.wins, 0).sum()),
                    coverage=left.coverage.tolist(), wins=left.wins.tolist(), claims=left.claims.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--backend", choices=["cpmpy", "minizinc"], default="cpmpy")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 42])
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--compensate", action="store_true")
    args = parser.parse_args()
    policy = PPO.load(args.checkpoint, device="cpu").policy
    if not isinstance(policy, TemporalAllocationPolicy) or policy.action_space.shape != (5,):
        parser.error("Expected a five-person temporal checkpoint")
    for seed in args.seeds:
        print(json.dumps(replay(policy, args.backend, seed, args.rounds, compensate=args.compensate)), flush=True)


if __name__ == "__main__":
    main()
