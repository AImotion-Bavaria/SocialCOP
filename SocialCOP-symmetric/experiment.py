"""Train on doors 2-5, then enumerate all prize locations without retraining."""

import argparse
import csv
from itertools import permutations
import sys

import numpy as np
from stable_baselines3 import PPO
import torch

from door_bandit import DoorBanditEnv
from policies import DoorPolicy


KINDS = ("mlp", "pooled", "sets", "attention")


def build(kind, count, seed, first=0):
    policy = "MlpPolicy" if kind == "mlp" else DoorPolicy
    kwargs = {} if kind == "mlp" else {"kind": kind, "ortho_init": False}
    return PPO(policy, DoorBanditEnv(count, first), policy_kwargs=kwargs, seed=seed,
               device="cpu", n_steps=128, batch_size=64, n_epochs=4, learning_rate=0.003)


def transfer(source, count):
    if not isinstance(source, DoorPolicy) or source.kind == "pooled":
        raise ValueError("Fixed-size policy cannot be resized without changing learned layers")
    target = build(source.kind, count, 0).policy
    target.load_state_dict(source.state_dict(), strict=True)
    target.set_training_mode(False)
    return target


@torch.no_grad()
def evaluate(policy):
    policy.set_training_mode(False)
    n = int(policy.action_space.n)
    inputs = torch.eye(n)
    probs = policy.get_distribution(inputs).distribution.probs
    values = policy.predict_values(inputs)
    # All n! permutations for small sizes. For larger sets, sample reproducibly.
    if n <= 6:
        orders = torch.tensor(list(permutations(range(n))))
    else:
        rng = np.random.default_rng(42)
        orders = torch.tensor(np.stack([rng.permutation(n) for _ in range(120)]))
    # Permuting the columns of one-hot inputs moves the prize by the inverse.
    moved = orders.argsort(dim=1)
    error = (probs[moved] - probs[:, orders].permute(1, 0, 2)).abs().max()
    value_error = ((values[moved] - values).abs() / values.abs().clamp_min(1)).max()
    # Split ties uniformly so a first-index argmax cannot masquerade as success.
    ties = torch.isclose(probs, probs.amax(dim=1, keepdim=True), atol=1e-6, rtol=0)
    hits = ties.diagonal().float() / ties.sum(dim=1)
    return dict(greedy=float(hits.mean()), first_door=float(hits[0]),
                prize_probability=float(probs.diagonal().mean()),
                permutations=len(orders), actor_error=float(error), scaled_critic_error=float(value_error))


def run(steps, seeds, sizes):
    for seed in seeds:
        for kind in KINDS:
            model = build(kind, 5, seed, first=1)
            model.learn(steps)
            for n in sizes:
                row = dict(seed=seed, model=kind, steps=model.num_timesteps, doors=n)
                if n != 5 and kind in ("mlp", "pooled"):
                    yield dict(row, status="fixed_size")
                    continue
                policy = model.policy if n == 5 else transfer(model.policy, n)
                metrics = evaluate(policy)
                if kind in ("sets", "attention") and max(metrics["actor_error"], metrics["scaled_critic_error"]) > 1e-5:
                    raise AssertionError((row, metrics))
                yield dict(row, status="ok", **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 42])
    parser.add_argument("--sizes", nargs="+", type=int, default=[5, 6, 10, 20, 100])
    args = parser.parse_args()
    if args.steps < 128 or args.steps % 128 or not all(2 <= n <= 100 for n in args.sizes):
        parser.error("Use positive multiples of 128 steps and 2 to 100 doors")
    torch.set_num_threads(1)
    fields = "seed model steps doors status greedy first_door prize_probability permutations actor_error scaled_critic_error"
    writer = csv.DictWriter(sys.stdout, fieldnames=fields.split(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(run(args.steps, args.seeds, args.sizes))


if __name__ == "__main__":
    main()
