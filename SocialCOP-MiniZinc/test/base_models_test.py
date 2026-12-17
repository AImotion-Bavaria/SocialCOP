import unittest

from minizinc import Status
from mzn_support import load_model
from simple_runner import SimpleRunner


class BaseModelsTest(unittest.TestCase):
    def solve(self, name, data=None, **parameters):
        model, mapping = load_model(name, data, **parameters)
        result = SimpleRunner(mapping).run(model)
        self.assertIn(result.status, (Status.SATISFIED, Status.OPTIMAL_SOLUTION))
        self.assertIsNotNone(result.solution)
        self.assertTrue(result[mapping["utility_array"]])
        return result

    def test_plain_tabular(self):
        result = self.solve("plain_tabular", "plain_tabular.dzn")
        self.assertEqual(result["drawn_solution"], [result["solution_index"], *result["utilities"]])

    def test_table_assignment(self):
        self.solve("table_assignment", "data/1.dzn")

    def test_social_selection(self):
        weights = [1, 2, 3, 4, 5]
        result = self.solve("social_selection", n=5, m=3, weights=weights)
        selected = result["selected"]
        self.assertEqual(sum(selected), 3)
        self.assertEqual(result["utilities"], [a * b for a, b in zip(selected, weights)])
        self.assertEqual(result["selection_weight"], sum(result["utilities"]))

    def test_impossible_selection(self):
        model, mapping = load_model("social_selection", n=2, m=3, weights=[1, 1])
        result = SimpleRunner(mapping).run(model)
        self.assertEqual(result.status, Status.UNSATISFIABLE)
        self.assertIsNone(result.solution)

    def test_photo_placement(self):
        self.solve("photo_placement", "data/4.dzn")

    def test_project_assignment(self):
        self.solve("project_assignment", "project_assignment_1_with_old_solutions.dzn")

    def test_bus_tour(self):
        self.solve("bus_tour", "data/bus_tour_1.dzn")
