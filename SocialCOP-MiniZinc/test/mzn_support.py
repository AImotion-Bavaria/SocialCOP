"""Shared fixtures for the MiniZinc integration tests."""
import sys
from pathlib import Path

from minizinc import Model

TEST = Path(__file__).resolve().parent
SRC = TEST.parent / "src"
MODELS = SRC / "models"
sys.path[:0] = [str(SRC), str(SRC / "runners")]

from util.social_mapping_reader import read_social_mapping


def load_model(name, data=None, **parameters):
    folder = MODELS / name
    model = Model(folder / f"{name}.mzn")
    if data:
        model.add_file(folder / data)
    for key, value in parameters.items():
        model[key] = value
    return model, read_social_mapping(folder / "social_mapping.json")


def tabular(rows):
    return load_model(
        "plain_tabular",
        n_agents=len(rows[0]),
        example_solution_utils=[[i, *row] for i, row in enumerate(rows, 1)],
    )
