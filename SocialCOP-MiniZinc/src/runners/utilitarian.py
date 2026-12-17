from simple_runner import SimpleRunner
from minizinc import Model, Solver, Instance, Result
import sys 
import os 
sys.path.append(os.path.join(os.path.dirname(__file__), '../'))
from on_result_runner import OnResultRunner

from util.social_mapping_reader import UTILITY_UPPER_BOUND, read_social_mapping, AGENTS_ARRAY, UTILITY_ARRAY, TIME_SPAN, MAIN_VARIABLES, NUM_AGENTS
UTILITARIAN_OBJECTIVE = "utilitarian_objective"

def utilitarian_objective(instance : Instance, social_mapper):
    instance.add_string(f"\nvar int: {UTILITARIAN_OBJECTIVE};")
    instance.add_string(f"\nconstraint {UTILITARIAN_OBJECTIVE} = sum({social_mapper[UTILITY_ARRAY]});")

def optimize_utilitarian_objective(instance : Instance, social_mapper = None):
    instance.add_string(f"\nsolve maximize ({UTILITARIAN_OBJECTIVE});")

def optimize_utilitarian_objective_weight(instance: Instance, social_mapper, experiment=None):
    agents = social_mapper[AGENTS_ARRAY]
    utilities = social_mapper[UTILITY_ARRAY]
    instance.add_string(f"\narray[{agents}] of int: weights;")
    instance.add_string(f"\nvar int: total_weight = sum(a in {agents}) ({utilities}[a] * weights[a]);")
    # Cancel the common positive scale factor so the bound is not a free variable.
    instance.add_string(f"\nsolve maximize {UTILITARIAN_OBJECTIVE} * 100 + total_weight;")


def get_better_utilitarian(instance : Instance, res : Result, social_mapper = None):
    # enforce that the next solution needs to be better than the current one
    instance.add_string(f"\nconstraint {UTILITARIAN_OBJECTIVE} > {res[UTILITARIAN_OBJECTIVE]};")

def prepare_utilitarian_runner(social_mapping, use_weights=False):
    simple_runner = SimpleRunner(social_mapping)
    simple_runner.add(utilitarian_objective)
    if use_weights:
        simple_runner.add(optimize_utilitarian_objective_weight)
    else:
        simple_runner.add(optimize_utilitarian_objective)
    return simple_runner

if __name__ == "__main__":
    import os
    social_selection_model = Model(os.path.join(os.path.dirname(__file__), '../models/social_selection/social_selection.mzn'))
    n_agents = 5
    # we can also set some parameters to the Model instance right here in Python (or read from dzh)
    social_selection_model["m"] = 3
    social_selection_model["n"] = n_agents 
    social_selection_model["weights"] = [1+i for i in range(n_agents)]
    # Find the MiniZinc solver configuration for Gecode
    gecode = Solver.lookup("gecode")
    
    # now let's read the social mapping file 
    social_mapping_file = os.path.join(os.path.dirname(__file__), '../models/social_selection/social_mapping.json')
    social_mapping = read_social_mapping(social_mapping_file)

    simple_runner = SimpleRunner(social_mapping)
    # insert all decision variables to calculate the utilitarian objective for this model
    simple_runner.add(utilitarian_objective)
    # actually optimize for the utilitarian objective
    simple_runner.add(optimize_utilitarian_objective)
    result = simple_runner.run(social_selection_model, gecode)
    print(result["selected"])

    # solve the same model using an on result runner 
    on_result_runner = OnResultRunner(social_mapping)
    # insert all decision variables to calculate the utilitarian objective for this model
    on_result_runner.add(utilitarian_objective)
    # optimize for the utilitarian objective using on result constraints
    on_result_runner.add_on_result_handler(get_better_utilitarian)
