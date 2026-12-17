"""Train and compare allocation policies with the same solver and action budget."""

import argparse
from dataclasses import replace
from pathlib import Path

from stable_baselines3 import PPO

from experiment_runner_normalized import EquivariantPolicy, GiniEnv, parse_json
from socialcop_rl.allocation import FairAllocationEnv
from socialcop_rl.policy import FairAllocationPolicy, MonotoneAllocationPolicy
from socialcop_rl.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--monotone", action="store_true",
                        help="Guarantee nondecreasing priority as unmet need increases")
    parser.add_argument("--steps", type=int, default=32, help="Multiple of eight solver calls per policy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare", action="store_true", help="Also train the original equivariant policy")
    parser.add_argument("--evaluate", type=Path, help="Evaluate a saved demand-aware PPO model without training")
    parser.add_argument("--reverse", action="store_true", help="Reverse the evaluation weeks")
    parser.add_argument("--save", type=Path, help="Optional destination for the demand-aware PPO model")
    args = parser.parse_args()
    if args.steps < 8 or args.steps % 8:
        parser.error("--steps must be a positive multiple of eight")
    exp = parse_json(Path(__file__).with_name("test.json"))[0]
    exp.path = str(Path(__file__).resolve().parents[2] / exp.path)
    weeks = len(exp.model_inst[1])
    model_file, files = exp.model_inst
    evaluation = replace(exp, model_inst=(model_file, files[::-1] if args.reverse else files))
    if args.compare:
        uniform = FairAllocationEnv(GiniEnv(evaluation, experiment_runner=None))
        print("Equal weights with history", evaluate(None, uniform, weeks), flush=True)
        uniform.close()
    if args.evaluate:
        model = PPO.load(args.evaluate, device="cpu")
        if not isinstance(model.policy, FairAllocationPolicy):
            parser.error("--evaluate expects a FairAllocationPolicy checkpoint")
        test = FairAllocationEnv(GiniEnv(evaluation, experiment_runner=None))
        print("Saved policy", evaluate(model, test, weeks))
        test.close()
        return
    for improved in ([False, True] if args.compare else [True]):
        base = GiniEnv(exp, experiment_runner=None)
        policy = MonotoneAllocationPolicy if args.monotone else FairAllocationPolicy
        if not improved:
            policy = EquivariantPolicy
        env = FairAllocationEnv(base, shuffle=True) if improved else base
        model = PPO(policy, env, n_steps=8, batch_size=8, n_epochs=4, seed=args.seed,
                    policy_kwargs={"log_std_init": -1.0} if improved else {}, device="cpu")
        model.learn(total_timesteps=args.steps)
        test = GiniEnv(evaluation, experiment_runner=None)
        if improved:
            test = FairAllocationEnv(test)
        scores = evaluate(model, test, weeks)
        print(policy.__name__, scores, flush=True)
        if improved and args.save:
            model.save(args.save)
        test.close()
        env.close()


if __name__ == "__main__":
    main()
