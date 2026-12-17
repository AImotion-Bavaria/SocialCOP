"""Run a short PPO comparison on the bundled five-person MiniZinc instance."""

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from experiment_runner_normalized import EquivariantPolicy, GiniEnv, parse_json
from socialcop_rl.evaluation import audit


def main():
    experiment = parse_json(Path(__file__).with_name("test.json"))[0]
    experiment.path = str(Path(__file__).resolve().parents[2] / experiment.path)
    env = GiniEnv(experiment, experiment_runner=None)
    env.reset(seed=42)
    observations = []
    for _ in experiment.model_inst[1]:
        obs, _, _, _, _ = env.step(np.zeros(experiment.num_agents))
        assert env.observation_space.contains(obs)
        observations.append(obs)

    def errors(policy):
        reports = [audit(policy, obs) for obs in observations]
        return {key: max(row[key] for row in reports) for key in reports[0]}

    for policy in ("MultiInputPolicy", EquivariantPolicy):
        model = PPO(policy, env, n_steps=4, batch_size=4, n_epochs=1, seed=42, device="cpu")
        before = errors(model.policy)
        model.learn(total_timesteps=4)
        after = errors(model.policy)
        print(type(model.policy).__name__, "before", before, "after", after)
        if policy is EquivariantPolicy and max(*before.values(), *after.values()) > 1e-5:
            raise AssertionError("Symmetry tolerance exceeded")
    env.close()


if __name__ == "__main__":
    main()
