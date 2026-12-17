from dataclasses import replace
import unittest

import numpy as np

from uuid import uuid4

from socialcop_rl.desks import Stakeholder, Week, examples
from socialcop_rl.temporal import selection_credit


class LedgerTest(unittest.TestCase):
    def test_partner_ids_and_invalid_rosters(self):
        a, b = uuid4(), uuid4()
        alice = Stakeholder(a, 2, partners=(b,))
        bob = Stakeholder(b, 1)
        week = Week.from_stakeholders(1, 5, [alice, bob])
        moved = week.permute([1, 0])
        self.assertEqual(moved.ids, (b, a))
        self.assertEqual(moved.partners, [[], [0]])
        with self.assertRaisesRegex(ValueError, "unique UUID"):
            Week.from_stakeholders(1, 5, [bob, bob])
        with self.assertRaisesRegex(ValueError, "Partner absent"):
            Week.from_stakeholders(1, 5, [alice])

    def test_multiple_desks_and_uncontested_days(self):
        week = replace(examples()["one_desk"], desks=2, requests=[2, 1, 1, 1, 0],
                       wanted=[[0, 1], [0], [0], [2], [0]])
        schedule = [[None] * 5 for _ in range(5)]
        schedule[0][:2] = ["A", "A"]
        schedule[2][0] = "B"
        schedule[3][2] = "A"
        wins, claims = selection_credit(week, schedule)
        np.testing.assert_array_equal(wins, [1, 0, 1, 0, 0])
        np.testing.assert_allclose(claims, [2/3, 2/3, 2/3, 0, 0])
        order = np.array([4, 2, 3, 0, 1])
        moved = selection_credit(week.permute(order), [schedule[i] for i in order])
        np.testing.assert_array_equal(moved[0], wins[order])
        np.testing.assert_allclose(moved[1], claims[order])

    def test_three_consecutive_wins(self):
        week = replace(examples()["one_desk"], wanted=[[0], [0], [], [], []])
        schedule = [[None] * 5 for _ in range(5)]
        schedule[0][0] = "A"
        wins, claims = selection_credit(week, schedule)
        np.testing.assert_allclose(3 * (wins - claims), [1.5, -1.5, 0, 0, 0])
