"""Train, evaluate and audit a weekly desk policy with one selected solver."""

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from .desks import examples, make_env
from .evaluation import evaluate
from .policy import AttentionAllocationPolicy, FairAllocationPolicy, MonotoneAllocationPolicy, TemporalAllocationPolicy


def monday_winner(schedule):
    winners = [i for i, row in enumerate(schedule) if row[0] is not None]
    if len(winners) != 1:
        raise AssertionError(f"Expected exactly one Monday allocation: {winners}")
    return winners[0]


def audit_positions(model, backend, seed=42):
    env = make_env(backend, [examples()["one_desk"]], temporal=isinstance(model.policy, TemporalAllocationPolicy))
    obs, _ = env.reset(seed=seed)
    action, _ = model.predict(obs, deterministic=True)
    np.testing.assert_allclose(action, action[0], atol=1e-6)
    counts = np.zeros(5, dtype=int)
    for order in permutations(range(5)):
        env.reset(seed=seed)
        _, _, _, _, info = env.step_with_order(action, order)
        counts[monday_winner(info["schedule"])] += 1
        np.testing.assert_array_equal(info["received"], np.ones(5))
    np.testing.assert_array_equal(counts, [24] * 5)
    return counts.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpmpy", "minizinc"], default="cpmpy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--reverse", action="store_true")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--monotone", action="store_true")
    variant.add_argument("--temporal", action="store_true", help="Account for wins on contested preferred days")
    variant.add_argument("--attention", action="store_true", help="Temporal policy with self-attention")
    parser.add_argument("--rounds", type=int, default=0, help="Also replay one contested Monday over N weeks")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--evaluate", type=Path, help="Load a trusted checkpoint instead of training")
    parser.add_argument("--audit", action="store_true", help="Check all 120 one-desk permutations")
    parser.add_argument("--compensate", action="store_true", help="Prioritize unpaid contested-day claims")
    args = parser.parse_args()
    temporal_training = args.temporal or args.attention
    if args.compensate and not (temporal_training or args.evaluate):
        parser.error("--compensate requires --temporal, --attention or a temporal checkpoint")
    if args.rounds < 0:
        parser.error("--rounds must be nonnegative")
    if args.evaluate and (temporal_training or args.monotone):
        parser.error("The checkpoint already specifies the policy. Omit training variants.")
    from importlib.util import find_spec
    if find_spec(args.backend) is None:
        parser.error(f"Install the selected backend with pip install '.[{args.backend}]'")
    if args.evaluate:
        model = PPO.load(args.evaluate, device="cpu")
        if not isinstance(model.policy, FairAllocationPolicy):
            parser.error("Expected a demand-aware policy checkpoint")
    else:
        if args.steps < 8 or args.steps % 8:
            parser.error("--steps must be a positive multiple of eight")
        env = make_env(args.backend, shuffle=True, temporal=temporal_training, compensate=args.compensate)
        policy = MonotoneAllocationPolicy if args.monotone else FairAllocationPolicy
        if temporal_training:
            policy = AttentionAllocationPolicy if args.attention else TemporalAllocationPolicy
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
    backend = args.backend
    temporal = isinstance(model.policy, TemporalAllocationPolicy)
    if args.compensate and not temporal:
        parser.error("--compensate requires a temporal checkpoint")
    env = make_env(backend, weeks, temporal=temporal, compensate=args.compensate)
    result = {"compensate": args.compensate, "backend": backend, "policy": type(model.policy).__name__, "seed": args.seed}
    result.update(evaluate(model, env, len(weeks), seed=args.seed))
    result["equal_weights"] = evaluate(None, env, len(weeks), seed=args.seed)
    if args.rounds:
        repeated = make_env(backend, [data["one_desk"]] * args.rounds, temporal=temporal, compensate=args.compensate)
        obs, _ = repeated.reset(seed=args.seed)
        winners = []
        for _ in range(args.rounds):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _, info = repeated.step(action)
            winners.append(monday_winner(info["schedule"]))
        result["repeated_mondays"] = {
            "winners": winners, "wins": np.bincount(winners, minlength=5).tolist(),
            "equal_share": args.rounds / 5,
        }
        repeated.close()
    if args.audit:
        result["monday_wins"] = audit_positions(model, backend, args.seed)
    print(json.dumps(result), flush=True)
    env.close()


if __name__ == "__main__":
    main()
