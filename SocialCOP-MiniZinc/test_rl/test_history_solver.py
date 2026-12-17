"""Check the solver hierarchy even when the policy strongly favors one person."""

from pathlib import Path
import sys
import unittest

from minizinc import Model, Solver
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from socialcop_rl.backends.minizinc import solve_with_history


class HistorySolverTest(unittest.TestCase):
    def solve(self, utilities, demand, credit):
        model = Model()
        model.add_string("""
            int: n_agents = 2;
            set of int: Agents = 1..n_agents;
            array[Agents] of int: requested_days = [1, 1];
            array[Agents] of var 0..1: got_table;
            constraint sum(got_table) = 1;
            array[Agents] of var 0..13: utilities;
        """)
        model.add_string(f"constraint utilities = {utilities};")
        return solve_with_history(model, Solver.lookup("gecode"), np.array([200, 0]),
                                  np.array(demand), np.array(credit))

    def test_rawls_before_history(self):
        result = self.solve("[1 + got_table[1], 3]", [1, 1], [1, 0])
        self.assertEqual(result["got_table"], [1, 0])

    def test_history_before_policy(self):
        result = self.solve("[1 + got_table[1], 1 + got_table[2]]", [1, 1], [1, 0])
        self.assertEqual(result["got_table"], [0, 1])
        self.assertEqual(result["coverage_floor"], 50)

    def test_policy_breaks_remaining_tie(self):
        result = self.solve("[1 + got_table[1], 1 + got_table[2]]", [0, 0], [0, 0])
        self.assertEqual(result["got_table"], [1, 0])
    def test_equal_floor_avoids_concentrating_shortfalls(self):
        model = Model()
        model.add_string("""
            int: n_agents = 3;
            set of int: Agents = 1..n_agents;
            array[Agents] of int: requested_days = [4, 4, 4];
            array[Agents] of var 2..4: got_table;
            constraint sum(got_table) = 8;
            array[Agents] of var 2..4: utilities = got_table;
        """)
        result = solve_with_history(model, Solver.lookup("gecode"), np.array([200, 0, 0]),
                                    np.zeros(3), np.zeros(3))
        self.assertEqual(sorted(result["got_table"]), [2, 3, 3])
        self.assertEqual(result["coverage_floor"], 50)
