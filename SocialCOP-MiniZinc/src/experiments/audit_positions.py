"""Audit actual Monday assignments under every possible solver-slot lottery."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from experiment_runner_normalized import GiniEnv, parse_json
from socialcop_rl.allocation import FairAllocationEnv
from socialcop_rl.policy import MonotoneAllocationPolicy


def desk_experiment():
    exp = parse_json(Path(__file__).with_name("test.json"))[0]
    exp.path = str(Path(__file__).resolve().parents[2] / exp.path)
    exp.model_inst = ("table_assignment_generic.mzn", ["one_desk.dzn"])
    return exp


def monday_winner(schedule):
    winners = [i for i, row in enumerate(schedule) if row[0] is not None]
    if len(winners) != 1:
        raise AssertionError(f"Expected exactly one Monday allocation, got {winners}")
    return winners[0]


def check_lottery(model, env, orders):
    obs, _ = env.reset(seed=42)
    action, _ = model.predict(obs, deterministic=True)
    np.testing.assert_allclose(action, action[0], atol=1e-6)
    counts = np.zeros(len(action), dtype=int)
    for order in orders:
        env.reset(seed=42)
        _, _, _, _, info = env.step_with_order(action, np.asarray(order))
        counts[monday_winner(info["schedule"])] += 1
        np.testing.assert_array_equal(info["received"], np.ones(len(action)))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Optional trusted PPO checkpoint")
    args = parser.parse_args()
    env = FairAllocationEnv(GiniEnv(desk_experiment(), None))
    model = (PPO.load(args.model, device="cpu") if args.model else
             PPO(MonotoneAllocationPolicy, env, seed=42, device="cpu"))
    counts = check_lottery(model, env, permutations(range(5)))
    print("Monday assignments over 120 slot permutations:", counts.tolist())
    np.testing.assert_array_equal(counts, [24] * 5)
    env.close()


if __name__ == "__main__":
    main()
