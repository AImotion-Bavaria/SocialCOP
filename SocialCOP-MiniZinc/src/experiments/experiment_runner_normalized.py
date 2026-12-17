import os
from contextlib import closing
import sys
import sqlite3
import logging
import pickle
import datetime
from os.path import dirname
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from hyperparam import ppo_hyper_params
from fairness_models import (
    rawls,
    leximin,
    utilitarian,
    utilitarian_envy_free,
    envy_free,
    envy_min,
    leximin_pareto
)

# Add src folder to Python path
src = dirname(os.path.join(os.path.dirname(__file__), '../'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../runners'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../models'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../experiments'))
sys.path.append(src)
# Import custom modules
from experiment import Experiment, parse_json
from runners.envy_freeness import ENVY_PAIRS
from util.social_mapping_reader import read_social_mapping, UTILITY_ARRAY, ASSIGNED, REQUIRED

# Import external libraries
import gymnasium as gym
from gymnasium import spaces
from gymnasium.spaces import Dict, Box

from socialcop_rl.policy import EquivariantPolicy
from minizinc import Model, Solver, Instance, Result, Status
import numpy as np
from gini import calculate_gini

# Define base and result directories
base_dir = os.path.dirname(__file__)
result_dir = os.path.join('src/experiments/results')

# Constants
FORCE_OVERRIDE = True  # Use cached versions if False


models_dir = "src/experiments/trained_models/new/trained_mz"
file_dir = "src/experiments/trained_models/new/trained_mz.zip"
logdir = "src/experiments/trained_models/new/logs"

configurations_map = {
      "rawls" : rawls,  #check
      "leximin": leximin, #check
      "utilitarian" : utilitarian, #check
      "leximin_pareto":  leximin_pareto, #check
      "utilitarian_envy_free":utilitarian_envy_free, #check
      "envy_free": envy_free, #check
      "envy_min": envy_min #check
}

def objective(trial: optuna.Trial, experiment: Experiment, policy) -> float:
    #mit weniger zeitschritten --> dann
    """
    Objective function for Optuna hyperparameter optimization.

    Parameters:
    trial (optuna.Trial): Optuna trial object.
    method (str): Method to use for training.

    Returns:
    float: Mean reward of the best trial.
    """
    N_TIMESTEPS = experiment.iterations# int(2e4)
    N_EVALUATIONS = 10
    EVAL_FREQ = max(1, int(N_TIMESTEPS / N_EVALUATIONS))
    N_EVAL_EPISODES = 10

    trial_id = os.path.join(experiment.get_identifier(), str(trial.number))
    env = GiniEnv(experiment, experiment_runner=None)
    kwargs = ppo_hyper_params(trial)

    model = PPO(policy, env, verbose=0, **kwargs, n_epochs=5) # SAC / DQN=discrete

    eval_envs = GiniEnv(experiment, experiment_runner=None)

    eval_callback = EvalCallback(
        eval_envs,
        best_model_save_path=os.path.join(models_dir, trial_id),
        log_path=os.path.join(logdir, trial_id),
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
        verbose=1,
    )

    try:
        nan_encountered = False
        model.learn(N_TIMESTEPS, callback=eval_callback)
    except AssertionError as e:
        print(e)
        nan_encountered = True
    finally:
        model.env.close()
        eval_envs.close()

    if nan_encountered:
        return float("nan")

    if trial.should_prune():
        raise optuna.exceptions.TrialPruned()

    return eval_callback.last_mean_reward


class GiniEnv(gym.Env):
    metadata = {'render.modes': ['console']}


    def __init__(self, experiment, experiment_runner, render_mode=None,  ):
        super(GiniEnv, self).__init__()
        self.experiment = experiment
        self.experiment_runner = experiment_runner

        self.action_space = Box(low=-1, high=1, shape=(self.experiment.num_agents,), dtype=np.float64) # evtl. continouus
        #needs to be n_agents
        self.observation_space = Dict({
            "required": Box(low=0, high=1, shape=(self.experiment.num_agents,), dtype=np.float64),
            "received": Box(low=0, high=1, shape=(self.experiment.num_agents,), dtype=np.float64),
            "valuation": Box(low=0, high=1, shape=(self.experiment.num_agents,), dtype=np.float64)
        })
        self.render_mode = render_mode
        self.previous_valuations = np.zeros(self.experiment.num_agents)
        self.reset()

    def reset(self, seed=None, options=None ):
        super().reset(seed=seed)
        self.index = 0
        self.observation = {
                "required": np.zeros(self.experiment.num_agents, dtype=np.float64),
                "received": np.zeros(self.experiment.num_agents, dtype=np.float64),
                "valuation": np.zeros(self.experiment.num_agents, dtype=np.float64),
        }
        self.gini_index = calculate_gini(self.observation["valuation"])
        self.steps = 0
        return self.observation, {}

    def step(self, action):
        requested, received, utilities = self.allocate(action)
        self.observation = dict(self.observation, required=requested / 5, received=received / 5)
        self.observation["valuation"] = (0.1*self.observation["valuation"]) + utilities
        min_val = np.min(self.observation["valuation"])
        max_val = np.max(self.observation["valuation"])
        if max_val > min_val:
            self.observation["valuation"] = (self.observation["valuation"] - min_val) / (max_val - min_val)
        else:
            self.observation["valuation"] = np.zeros_like(self.observation["valuation"])
        self.gini_index = calculate_gini(self.observation["valuation"])
        ratios = np.divide(received, requested, out=np.zeros_like(received), where=requested > 0)
        self.reward = float(100 * (ratios.sum() - self.gini_index))


        #self.gini_index = calculate_gini(self.observation["valuation"])


        self.steps += 1
        terminated = self.steps >=9
        truncated=False
        self.info={}
        self.info["required"] = requested
        self.info["received"] = received
        self.info["utilities"] = utilities
        self.info["valuation"] = self.observation["valuation"]
        self.info["gini"] = self.gini_index
        self.info["sum_rec"] = sum(received)
        self.index += 1
        if self.render_mode == "console":
            print("action: " + str(action) + "received" + str(self.observation["received"]) + "valuation" + str(self.observation["valuation"]) +" reward :"+str(self.reward)+"\n\n")
        return self.observation, self.reward, terminated, truncated, self.info



    def allocate(self, action, *, history=None, person_at=None):
        """Apply one weight per person to the shared MiniZinc model."""
        self.action = ((np.clip(action, -1, 1) + 1) * 100).astype(int)
        model_file, data_files = self.experiment.model_inst
        folder = self.experiment.path
        self.schedule = None
        if person_at is not None:
            if history is None or model_file != "table_assignment_generic.mzn":
                raise ValueError("Solver permutations require the history-aware desk model")
            model = Model(os.path.join(folder, "table_assignment_slots.mzn"))
            model["person_at"] = (person_at + 1).tolist()
            person = "person_at[a]"
        else:
            model = Model(os.path.join(folder, model_file))
            person = "a"
        mapping_path = os.path.join(folder, "social_mapping.json")
        social_mapping = read_social_mapping(mapping_path)
        model.add_file(os.path.join(folder, "data", data_files[self.index % len(data_files)]))
        # The table model declares wanted_number_days as a parameter of type
        # set of int. Expose the scalar counts as solution variables.
        model.add_string(
            f"array[{social_mapping['agents_array']}] of var int: requested_days;"
            f"constraint forall(a in {social_mapping['agents_array']})"
            f"(requested_days[a] = sum({social_mapping[REQUIRED]}[{person}]));"
        )
        solver = Solver.lookup(self.experiment.solver)
        start_time = datetime.datetime.now()
        if history is None:
            result = configurations_map[self.experiment.configuration](
                model, social_mapping, solver, weights=self.action.tolist()
            )
        else:
            from socialcop_rl.backends.minizinc import solve_with_history
            if self.experiment.configuration != "rawls" or model_file != "table_assignment_generic.mzn":
                raise ValueError("Historical coverage requires the Rawls table assignment model")
            weights = self.action
            if person_at is not None:
                weights = weights[person_at]
                history = tuple(vector[person_at] for vector in history)
            result = solve_with_history(model, solver, weights, *history)
        if result is None or result.solution is None:
            raise RuntimeError(f"No allocation for {model_file}: {getattr(result, 'status', None)}")
        end_time = datetime.datetime.now()
        elapsed_time = end_time - start_time


        requested = np.asarray(result["requested_days"], dtype=np.float64)
        received = np.asarray(result[social_mapping[ASSIGNED]], dtype=np.float64)
        utils = np.asarray(result[social_mapping[UTILITY_ARRAY]], dtype=np.float64)
        if person_at is not None:
            inverse = np.argsort(person_at)
            requested, received, utils = requested[inverse], received[inverse], utils[inverse]
            self.schedule = [result["assigned"][i] for i in inverse]
        if self.experiment_runner is not None:
            utils = utils.tolist()
            db_result = {"model": self.experiment.problem, "data_files" : "".join(self.experiment.model_inst[1]),
                        "utilities" : utils, "max_utility" : max(utils), "min_utility" : min(utils), "sum_utility" : sum(utils),
                        "solving_runtime" : elapsed_time.total_seconds() ,
                        "solver" : self.experiment.solver, "configuration" : self.experiment.configuration,
                        "envy_pairs" : result[ENVY_PAIRS] if hasattr(result.solution, ENVY_PAIRS) else None}

            pickle_output = os.path.join(result_dir, self.experiment.get_result_filename())
            # write a pickle file
            with open(pickle_output, 'wb') as handle:
                pickle.dump(db_result, handle, protocol=pickle.HIGHEST_PROTOCOL)

            # write to database
            create_database(self.experiment_runner.database_name)
            insert_into_results(self.experiment_runner.database_name, db_result)

        return requested, received, np.asarray(utils, dtype=np.float64)

    def render(self, mode='console'):
        if self.render_mode == 'console':
            print(f"reward:{self.reward} Predicted action: {self.action} received: {self.info['received']}, valuation: {self.info['valuation']}")

    def close(self):
        pass



def test(render_mode, experiment, experiment_runner):
        env = DummyVecEnv([lambda: GiniEnv(render_mode='console', experiment=experiment, experiment_runner=experiment_runner)])
        final_model_path = os.path.join(models_dir, f"{experiment.get_identifier()}_best_model.zip")
        model = PPO.load(final_model_path, env=env)
        unique_logdir = os.path.join(logdir, f"{experiment.solver}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
        obs = env.reset()
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(unique_logdir)
        for step in range(50):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                print(f' reward:{reward} Predicted action: {action} received: {info[-1]["received"]}, valuation: {info[-1]["valuation"]} ')
                writer.add_scalar("Test/Reward", reward, step)
                writer.add_scalar("Test/Gini_Index", calculate_gini(info[-1]["valuation"]), step)
                writer.add_scalar("Test/Sum_rec", info[-1]["sum_rec"], step)
                env.render()
                if done.any():
                    print("reward", reward, "last call of episode", info[-1]["terminal_observation"], "Gini Index: ", calculate_gini(info[-1]["valuation"]))  # always use last element
                    print("Episode finished.")
                    break

#def train(env):
 #   model = PPO('MultiInputPolicy', env, verbose=1, ent_coef=0.1, tensorboard_log=logdir, n_steps=52, batch_size=52, n_epochs=10)
  #  model.learn(total_timesteps=1000, tb_log_name="greedy", callback=TensorboardCallback())
   # model.save(models_dir)


class ExperimentRunner:

    def __init__(self, database_name, policy="MultiInputPolicy") -> None:
        self.policy = policy
        self.database_name = database_name

    def run_all_experiments(self, experiments):
        for experiment in experiments:
            experiment : Experiment = experiment

            logging.info("------------- Running experiment ... "+ experiment.get_identifier())
            try :
                self.run_experiment(experiment)
            except Exception:
                logging.exception("Experiment failed")
                raise


    def run_experiment(self, experiment : Experiment):
        pickle_output = result_dir + "/"+ experiment.get_result_filename()

        if os.path.exists(pickle_output) and not FORCE_OVERRIDE:
            with open(pickle_output, 'rb') as handle:
                db_result = pickle.load(handle)
            print("Already exists")
            return db_result


        N_TRIALS = experiment.iterations
        N_JOBS = 2
        N_STARTUP_TRIALS = 2
        TIMEOUT = int(60 * 15)

        pruner = MedianPruner(n_startup_trials=N_STARTUP_TRIALS, n_warmup_steps=2)
        sampler = TPESampler(n_startup_trials=N_STARTUP_TRIALS)
        #db_path = "db.sqlite3"
        suffix = "_equivariant" if self.policy is EquivariantPolicy else ""
        study = optuna.create_study(study_name=f"test{experiment.get_identifier()}_experiment_normalized_rawls_test{suffix}",sampler=sampler, storage="sqlite:///db.sqlite3", pruner=pruner, direction="maximize", load_if_exists=True)
        try:
            study.optimize(lambda trial: objective(trial, experiment, self.policy), n_trials=N_TRIALS, n_jobs=N_JOBS, timeout=TIMEOUT)
               #study.optimize(lambda trial: objective(trial, experiment, self.policy), n_jobs=N_JOBS, timeout=TIMEOUT)
        except KeyboardInterrupt:
            pass

        print("Number of finished trials: ", len(study.trials))

        print("Best trial:")
        trial = study.best_trial

        print(f"  Value: {trial.value}")

        print("  Params: ")
        for key, value in trial.params.items():
            print(f"    {key}: {value}")

            # Rebuild environment
        env = GiniEnv(render_mode='console', experiment=experiment, experiment_runner=self)

            # Get best hyperparameters and remove 'policy' if present
        best_params = ppo_hyper_params(optuna.trial.FixedTrial(trial.params))
        policy = self.policy
        best_params = {k: v for k, v in best_params.items() if k != "policy"}

            # Train final model
        model = PPO(policy, env, verbose=1, **best_params)
        model.learn(total_timesteps=100)

            # Save the final model
        final_model_path = os.path.join(models_dir, f"{experiment.get_identifier()}_normalized_best_model_test_2{suffix}.zip")
        model.save(final_model_path)

        print(f"Final trained model saved at: {os.path.abspath(final_model_path)}")



           #env = GiniEnv(grid_size=5, render_mode='console', start="generic_preferences.dzn", experiment=experiment)
           #train(env)
           #env.test(iterations=10, filedir=file_dir, start="generic_preferences.dzn", model_name=PPO)

def create_database(database_name):
    with closing(sqlite3.connect(database_name)) as conn, conn:
        cursor = conn.cursor()

        # Create Results table
        cursor.execute('''CREATE TABLE IF NOT EXISTS Results (
                            timestamp TEXT,
                            model TEXT,
                            data_files TEXT,
                            utility_vector TEXT,
                            max_utility INTEGER,
                            min_utility INTEGER,
                            sum_utility INTEGER,
                            solving_runtime REAL,
                            solver TEXT,
                            configuration TEXT,
                            envy_pairs INTEGER
                        )''')

        conn.commit()

import sqlite3

def insert_into_results(database_name, db_result):
    with closing(sqlite3.connect(database_name)) as conn, conn:
        cursor = conn.cursor()

        # Insert a new row into the Results table
        cursor.execute('''INSERT INTO Results
                        (timestamp, model, data_files, utility_vector, max_utility, min_utility, sum_utility, solving_runtime, solver, configuration, envy_pairs)
                        VALUES (CURRENT_TIMESTAMP, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                        (db_result["model"], db_result["data_files"], f'{db_result["utilities"]}', db_result["max_utility"],
                        db_result["min_utility"], db_result["sum_utility"], db_result["solving_runtime"], db_result["solver"], db_result["configuration"], db_result["envy_pairs"]))

        conn.commit()



if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--equivariant", action="store_true")
    args = parser.parse_args()
    if args.equivariant:
        result_dir = os.path.join(result_dir, "equivariant")
        models_dir = os.path.join(models_dir, "equivariant")
        logdir = os.path.join(logdir, "equivariant")
    os.makedirs(result_dir, exist_ok=True)

    database_name = os.path.join(result_dir, 'test.db')
    create_database(database_name)
    print(f"Database '{database_name}' created successfully.")

    filename =  os.path.join(os.path.dirname(__file__), 'test.json')
    experiments = parse_json(filename)

    policy = EquivariantPolicy if args.equivariant else "MultiInputPolicy"
    experiment_runner = ExperimentRunner(database_name, policy)
    #env = DummyVecEnv([lambda: GiniEnv(grid_size=5, render_mode='console', experiment=experiments[0], experiment_runner=ExperimentRunner(database_name)),])

    #train(env)
    #env = GiniEnv(render_mode='console', experiment=experiments[0], experiment_runner=experiment_runner)
   # for experiment in experiments:
    #print("Running experiment: ", experiments[1].get_identifier())
    #test(render_mode='console', experiment=experiments[1], experiment_runner=experiment_runner)
    experiment_runner.run_all_experiments(experiments)
