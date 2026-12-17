import unittest

from minizinc import Status
from minizinc.dzn import parse_dzn
from mzn_support import TEST, tabular
from rawls import prepare_rawls_runner


class RawlsTest(unittest.TestCase):
    def check_maximin(self, rows):
        model, mapping = tabular(rows)
        result = prepare_rawls_runner(mapping).run(model)
        self.assertEqual(result.status, Status.OPTIMAL_SOLUTION)
        # Any feasible row tied for the best minimum is valid.
        optimum = max(map(min, rows))
        self.assertEqual(result.objective, optimum)
        self.assertIn(result["utilities"], rows)
        self.assertEqual(min(result["utilities"]), optimum)

    def test_existing_instances(self):
        for suffix in ("", "2", "3", "4", "5", "6"):
            with self.subTest(instance=f"rawls{suffix}.dzn"):
                data = parse_dzn(TEST / f"rawls{suffix}.dzn")
                rows = data["utility_array"] if "utility_array" in data else data["values"]
                self.assertTrue(all(len(row) == data["dimension"] for row in rows))
                self.check_maximin(rows)

    def test_prefers_higher_minimum_over_larger_total(self):
        self.check_maximin([[100, 1], [4, 4], [2, 90]])
