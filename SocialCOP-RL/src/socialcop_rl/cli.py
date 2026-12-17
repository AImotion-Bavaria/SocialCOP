"""Train once, evaluate and audit the same checkpoint on either backend."""

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from .desks import examples, make_env
from .evaluation import evaluate
from .policy import FairAllocationPolicy, MonotoneAllocationPolicy


def audit_positions(model, backend, seed=42):
    env = make_env(backend, [examples()["one_desk"]])
    obs, _ = env.reset(seed=seed)
    action, _ = model.predict(obs, deterministic=True)
    np.testing.assert_allclose(action, action[0], atol=1e-6)
    counts = np.zeros(5, dtype=int)
    for order in permutations(range(5)):
        env.reset(seed=seed)
        _, _, _, _, info = env.step_with_order(action, order)
        winners = [i for i, row in enumerate(info["schedule"]) if row[0] is not None]
        if len(winners) != 1:
            raise AssertionError(f"Expected exactly one Monday allocation: {winners}")
        counts[winners[0]] += 1
        np.testing.assert_array_equal(info["received"], np.ones(5))
    np.testing.assert_array_equal(counts, [24] * 5)
    return counts.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpmpy", "minizinc"], default="cpmpy")
    parser.add_argument("--compare", action="store_true", help="Evaluate one policy on both backends")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--monotone", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--evaluate", type=Path, help="Load a trusted checkpoint instead of training")
    parser.add_argument("--audit", action="store_true", help="Check all 120 one-desk permutations")
    args = parser.parse_args()
    if args.evaluate:
        model = PPO.load(args.evaluate, device="cpu")
        if not isinstance(model.policy, FairAllocationPolicy):
            parser.error("Expected a demand-aware policy checkpoint")
    else:
        if args.steps < 8 or args.steps % 8:
            parser.error("--steps must be a positive multiple of eight")
        env = make_env(args.backend, shuffle=True)
        policy = MonotoneAllocationPolicy if args.monotone else FairAllocationPolicy
        model = PPO(policy, env, n_steps=8, batch_size=8, n_epochs=4, seed=args.seed,
                    policy_kwargs={"log_std_init": -1.0}, device="cpu")
        model.learn(total_timesteps=args.steps)
        env.close()
        if args.save:
            model.save(args.save)
    data = examples()
    weeks = [data[str(i)] for i in range(4)]
    if args.reverse:
        weeks.reverse()
    for backend in (["cpmpy", "minizinc"] if args.compare else [args.backend]):
        env = make_env(backend, weeks)
        result = {"backend": backend, "policy": type(model.policy).__name__, "seed": args.seed}
        result.update(evaluate(model, env, len(weeks), seed=args.seed))
        result["equal_weights"] = evaluate(None, env, len(weeks), seed=args.seed)
        if args.audit:
            result["monday_wins"] = audit_positions(model, backend, args.seed)
        print(json.dumps(result), flush=True)
        env.close()


if __name__ == "__main__":
    main()
