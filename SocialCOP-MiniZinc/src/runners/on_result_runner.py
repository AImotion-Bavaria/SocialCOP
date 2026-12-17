from datetime import timedelta
from time import monotonic
from simple_runner import SimpleRunner
from minizinc import Model, Solver, Instance, Status 
import sys 
import os 
import logging

sys.path.append(os.path.join(os.path.dirname(__file__), '../'))

from util.social_mapping_reader import read_social_mapping, AGENTS_ARRAY, UTILITY_ARRAY, NUM_AGENTS
from util.mzn_debugger import create_debug_folder, log_and_debug_generated_files

"""
An on_result_runner implements tree search (Branch-and-Bound)
where on having a result from a previous search, new constraints get posted
"""

class OnResultRunner(SimpleRunner):
    def __init__(self, social_mapping) -> None:
        super().__init__(social_mapping)
        self.on_result_handlers = [] # a list of functions applied after seeing a result

    def add_on_result_handler(self, handler):
        self.on_result_handlers.append(handler)

    def solve(self, inst: Instance):
        """Keep the last feasible solution once a stricter bound is infeasible."""
        deadline = monotonic() + self.timeout.total_seconds() if self.timeout is not None else None
        result = inst.solve(timeout=self.timeout)
        step = 0
        while (self.on_result_handlers and result.solution is not None
               and result.status in (Status.SATISFIED, Status.OPTIMAL_SOLUTION)):
            with inst.branch() as child:
                for handler in self.on_result_handlers:
                    handler(child, result)
                if self.debug:
                    log_and_debug_generated_files(child, "on_result_runner_child", step, self.debug_dir)
                remaining = None
                if deadline is not None:
                    remaining = timedelta(seconds=deadline - monotonic())
                    if remaining <= timedelta(0):
                        raise TimeoutError("Improvement search exceeded its time limit")
                candidate = child.solve(timeout=remaining)
            if candidate.status == Status.UNSATISFIABLE:
                break
            result = candidate
            step += 1
        return [result]


if __name__ == "__main__":    
    logging.basicConfig(level=logging.INFO)
    debug_dir = create_debug_folder(os.path.dirname(__file__))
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

    # solve the same model using an on result runner 
    on_result_runner = OnResultRunner(social_mapping)
    from utilitarian import utilitarian_objective, get_better_utilitarian
    # insert all decision variables to calculate the utilitarian objective for this model
    on_result_runner.add(utilitarian_objective)
    # optimize for the utilitarian objective using on result constraints
    on_result_runner.add_on_result_handler(get_better_utilitarian)
    on_result_runner.run(social_selection_model)