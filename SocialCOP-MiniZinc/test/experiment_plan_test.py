import unittest

from mzn_support import SRC
from experiments.experiment import parse_json


class ExperimentPlanTest(unittest.TestCase):
    def test_classic_plan(self):
        experiments = parse_json(SRC / "experiments/test_classic.json")
        self.assertTrue(experiments)
        self.assertEqual(experiments[0].problem, "table_assignment")

    def test_rl_plan(self):
        experiments = parse_json(SRC / "experiments/test.json")
        self.assertEqual({e.solver for e in experiments}, {"chuffed", "gecode"})
        for experiment in experiments:
            self.assertEqual(experiment.num_agents, 5)
            self.assertEqual(experiment.iterations, 10)
            folder = SRC.parent / experiment.path
            model, data = experiment.model_inst
            self.assertTrue((folder / model).is_file())
            for filename in data:
                self.assertTrue((folder / "data" / filename).is_file(), filename)
