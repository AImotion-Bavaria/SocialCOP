import unittest

from minizinc import Solver, Status
from mzn_support import tabular
from nash import prepare_nash_runner
from rawls_normalized import prepare_rawls_runner
from utilitarian import prepare_utilitarian_runner


class WeightedRunnerTest(unittest.TestCase):
    def test_weights_break_ties_in_both_directions(self):
        for factory in (prepare_rawls_runner, prepare_utilitarian_runner, prepare_nash_runner):
            for weights, expected in [([10, 0], [5, 2]), ([0, 10], [2, 5])]:
                with self.subTest(runner=factory.__module__, weights=weights):
                    model, mapping = tabular([[5, 2], [2, 5]])
                    runner = factory(mapping, use_weights=True)
                    result = runner.run(model, weights=weights)
                    self.assertEqual(result.status, Status.OPTIMAL_SOLUTION)
                    self.assertEqual(result["utilities"], expected)

    def test_original_solver_argument_without_weights(self):
        model, mapping = tabular([[9, 1], [4, 4]])
        result = prepare_nash_runner(mapping).run(model, Solver.lookup("gecode"))
        self.assertEqual(result["utilities"], [4, 4])
