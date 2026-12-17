"""Evaluate a trusted five-person PPO checkpoint on larger desk lotteries."""

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
import torch

from .desks import Week, make_env
from .evaluation import audit
from .policy import FairAllocationPolicy, TemporalAllocationPolicy


def preferred_day_week(count, split=False):
    if count < 5 or count % 5:
        raise ValueError("The desk experiment requires a positive multiple of five")
    # Interleave two preference groups so position does not encode a contiguous block.
    wanted = [[1 if split and i % 5 >= 3 else 0] for i in range(count)]
    return Week(count // 5, 4, [1] * count, wanted,
                [False] * count, [[] for _ in range(count)])


def run(source, count, rounds, seed, backend, split=False):
    policy = source.for_population(count)
    for name, value in source.state_dict().items():
        if not torch.equal(value, policy.state_dict()[name]):
            raise AssertionError(f"Transfer changed {name}")
    # Asymmetric inputs make it possible to detect incorrect row mappings.
    rng = np.random.default_rng(seed)
    probe = {key: rng.uniform(box.low, box.high).astype(box.dtype)
             for key, box in policy.observation_space.spaces.items()}
    errors = audit(policy, probe, samples=None if count == 5 else 120, seed=seed)
    if not all(np.isfinite(v) and v <= 1e-5 for v in errors.values()):
        raise AssertionError(errors)
    week = preferred_day_week(count, split)
    preferred = np.array([days[0] for days in week.wanted])
    env = make_env(backend, [week] * rounds, temporal=isinstance(policy, TemporalAllocationPolicy))
    wins = np.zeros(count, dtype=int)
    try:
        obs, _ = env.reset(seed=seed)
        for _ in range(rounds):
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, _, _, info = env.step(action)
            schedule = np.array(info["schedule"], dtype=object)
            if not np.all(info["received"] == 1):
                raise AssertionError("Invalid weekly attendance")
            for day in range(5):
                desks = [x for x in schedule[:, day] if x is not None]
                if len(set(desks)) != week.desks or len(desks) != week.desks:
                    raise AssertionError("Invalid desk occupancy")
            wins += np.array([row[d] is not None for row, d in zip(schedule, preferred)])
    finally:
        env.close()
    groups = {}
    for day in np.unique(preferred):
        group = wins[preferred == day]
        groups[("Monday", "Tuesday")[day]] = {
            "people": len(group), "equal_share": rounds * week.desks / len(group),
            "min_wins": int(group.min()), "max_wins": int(group.max()),
            "mean_wins": float(group.mean()), "unserved": int((group == 0).sum()),
        }
    return dict(people=count, desks=week.desks, weeks=rounds, symmetry=errors, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, help="Positive multiples of five")
    parser.add_argument("--split", action="store_true", help="60%% prefer Monday and 40%% Tuesday")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=["cpmpy", "minizinc"], default="cpmpy")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.sizes is None:
        args.sizes = [5, 10, 20, 100] if args.backend == "cpmpy" else [5, 10, 20]
    from .backends import objective_scale
    for count in args.sizes:
        try:
            objective_scale(count, signed_bits=64 if args.backend == "cpmpy" else 32)
            preferred_day_week(count)
        except ValueError as exc:
            parser.error(f"{args.backend}, {count} people: {exc}")
    source = PPO.load(args.checkpoint, device="cpu").policy
    if not isinstance(source, FairAllocationPolicy) or source.action_space.shape != (5,):
        parser.error("Expected a five-person demand-aware PPO checkpoint")
    for count in args.sizes:
        print(json.dumps(run(source, count, args.rounds, args.seed, args.backend, args.split)), flush=True)


if __name__ == "__main__":
    main()
