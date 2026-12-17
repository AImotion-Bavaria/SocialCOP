"""Common inputs, person mapping and Gym interface for both desk solvers."""

from dataclasses import dataclass
import json
from pathlib import Path

from gymnasium import spaces
import numpy as np

from .allocation import FairAllocationEnv


@dataclass(frozen=True)
class Week:
    desks: int
    max_wfh: int
    requests: list[int]
    wanted: list[list[int]]
    breaks: list[bool]
    partners: list[list[int]]

    def __post_init__(self):
        n = len(self.requests)
        if not n or self.desks < 1 or self.max_wfh not in range(6):
            raise ValueError("Invalid desk capacity, group size or home office limit")
        if any(len(x) != n for x in (self.wanted, self.breaks, self.partners)):
            raise ValueError("Expected one entry per person")
        if any(d not in range(6) for d in self.requests):
            raise ValueError("Each person can request zero to five days")
        for rows, size in ((self.wanted, 5), (self.partners, n)):
            if any(len(set(r)) != len(r) or any(v not in range(size) for v in r) for r in rows):
                raise ValueError("Duplicate or invalid weekday or partner")

    def permute(self, order):
        inverse = np.argsort(order)
        return Week(self.desks, self.max_wfh, [self.requests[i] for i in order],
                    [self.wanted[i] for i in order], [self.breaks[i] for i in order],
                    [sorted(int(inverse[j]) for j in self.partners[i]) for i in order])


def examples():
    data = json.loads(Path(__file__).with_name("weeks.json").read_text())
    return {key: Week(**values) for key, values in data.items()}


class DeskAllocator:
    def __init__(self, weeks, backend):
        if backend == "cpmpy":
            from .backends.cpmpy import solve
        elif backend == "minizinc":
            from .backends.minizinc import solve
        else:
            raise ValueError(f"Unknown backend {backend}")
        self.solve = solve
        self.weeks = weeks
        self.requests = [np.asarray(w.requests, dtype=float) for w in weeks]
        if not weeks or len({len(r) for r in self.requests}) != 1:
            raise ValueError("All weeks must contain the same people")
        shape = self.requests[0].shape
        self.action_space = spaces.Box(-1, 1, shape, dtype=np.float64)
        self.observation_space = spaces.Dict({
            key: spaces.Box(0, 1, shape, dtype=np.float64)
            for key in ("required", "received", "valuation")
        })

    def allocate(self, action, *, history, person_at):
        action = np.asarray(action)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Expected one finite weight per person")
        weights = ((np.clip(action, -1, 1) + 1) * 100).astype(int)
        week = self.weeks[self.index].permute(person_at)
        slots, utilities = self.solve(week, weights[person_at], *(v[person_at] for v in history))
        inverse = np.argsort(person_at)
        self.schedule = [slots[i] for i in inverse]
        received = np.array([sum(v is not None for v in row) for row in self.schedule], dtype=float)
        return self.requests[self.index], received, np.asarray(utilities, dtype=float)[inverse]

    def close(self):
        pass


def make_env(backend="cpmpy", weeks=None, *, shuffle=False):
    if weeks is None:
        data = examples()
        weeks = [data[str(i)] for i in range(4)]
    return FairAllocationEnv(DeskAllocator(weeks, backend), shuffle=shuffle)
