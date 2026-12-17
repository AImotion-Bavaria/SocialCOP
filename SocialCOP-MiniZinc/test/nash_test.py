import unittest
from contextlib import nullcontext
from datetime import timedelta
from unittest.mock import Mock, patch

from minizinc import Solver, Status
from mzn_support import tabular
from experiments.cluster_results.nash_utilitarian import calculate_gini
from experiments.experiment_runner_nash import configurations_map
from on_result_runner import OnResultRunner


class NashTest(unittest.TestCase):
    def test_strict_improvements_and_sum_tiebreak(self):
        # The largest sum is 21. The maximum product is 36, with sums 12 and 13.
        model, mapping = tabular([[20, 1], [12, 2], [6, 6], [9, 4]])
        result = configurations_map["utilitarian_nash"](model, mapping, Solver.lookup("gecode"))
        self.assertEqual(result.status, Status.OPTIMAL_SOLUTION)
        self.assertEqual(result["utilities"], [9, 4])
        self.assertEqual(result["nash_objective"], 36)
        self.assertEqual(result["utilitarian_objective"], 13)

    def test_infeasible_first_solve(self):
        model, mapping = tabular([[1, 2]])
        model.add_string("constraint false;")
        result = configurations_map["utilitarian_nash"](model, mapping, Solver.lookup("gecode"))
        self.assertEqual(result.status, Status.UNSATISFIABLE)
        self.assertIsNone(result.solution)

    def test_gini(self):
        self.assertEqual(calculate_gini([0, 0]), 0)
        self.assertAlmostEqual(calculate_gini([17, 14, 20]), 12 / 153)


class ImprovementSearchTest(unittest.TestCase):
    def setUp(self):
        self.runner = OnResultRunner({})
        self.instance = Mock()
        self.instance.solve.return_value = Mock(status=Status.OPTIMAL_SOLUTION, solution=object())
        self.child = Mock()
        self.instance.branch.return_value = nullcontext(self.child)
        self.runner.add_on_result_handler(Mock())

    def test_unknown_stops_search(self):
        self.child.solve.return_value = Mock(status=Status.UNKNOWN, solution=None)
        self.assertEqual(self.runner.solve(self.instance)[-1].status, Status.UNKNOWN)
        self.child.solve.assert_called_once()

    def test_solver_error_propagates(self):
        self.child.solve.side_effect = RuntimeError("solver failed")
        with self.assertRaisesRegex(RuntimeError, "solver failed"):
            self.runner.solve(self.instance)
        self.child.solve.assert_called_once()

    def test_shared_time_limit(self):
        self.runner.timeout = timedelta(seconds=1)
        with patch("on_result_runner.monotonic", side_effect=[0, 2]):
            with self.assertRaises(TimeoutError):
                self.runner.solve(self.instance)
        self.child.solve.assert_not_called()

    def test_no_handler_solves_once(self):
        OnResultRunner({}).solve(self.instance)
        self.instance.branch.assert_not_called()
