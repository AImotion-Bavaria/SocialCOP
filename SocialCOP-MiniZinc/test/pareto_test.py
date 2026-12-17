import unittest

from mzn_support import load_model, tabular
from pareto_runner import prepare_pareto_runner


class ParetoTest(unittest.TestCase):
    def check_front(self, fixture, expected):
        model, mapping = fixture
        utilities, results = prepare_pareto_runner(mapping).run(model)
        self.assertCountEqual(utilities, expected)
        self.assertEqual([result["utilities"] for result in results], utilities)

    def test_plain_tabular(self):
        self.check_front(load_model("plain_tabular", "pareto_test.dzn"), [[5, 6, 7]])

    def test_incomparable_duplicates_and_dominated_rows(self):
        rows = [[1, 1], [4, 2], [2, 4], [4, 2], [3, 3], [3, 2]]
        self.check_front(tabular(rows), [[4, 2], [2, 4], [3, 3]])
