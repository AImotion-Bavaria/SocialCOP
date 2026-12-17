"""Common inputs, person mapping and Gym interface for both desk solvers."""

from dataclasses import dataclass
import json
from uuid import UUID, uuid5, NAMESPACE_URL
from pathlib import Path

from gymnasium import spaces
import numpy as np

from .allocation import FairAllocationEnv


@dataclass(frozen=True)
class Stakeholder:
    """One person's weekly inputs. Reuse the same UUID across weeks."""
    id: UUID
    demand: int
    wanted: tuple[int, ...] = ()
    breaks: bool = False
    partners: tuple[UUID, ...] = ()


@dataclass(frozen=True)
class Week:
    desks: int
    max_wfh: int
    requests: list[int]
    wanted: list[list[int]]
    breaks: list[bool]
    partners: list[list[int]]

    ids: tuple[UUID, ...] | None = None

    @property
    def roster(self):
        if self.ids is not None:
            return self.ids
        # Legacy array fixtures assume the same people in the same initial order.
        return tuple(uuid5(NAMESPACE_URL, f"socialcop:legacy:{i}") for i in range(len(self.requests)))

    @classmethod
    def from_stakeholders(cls, desks, max_wfh, people):
        people = list(people)
        ids = tuple(person.id for person in people)
        positions = {key: i for i, key in enumerate(ids)}
        try:
            partners = [[positions[key] for key in person.partners] for person in people]
        except KeyError as exc:
            raise ValueError(f"Partner absent from this week: {exc}") from exc
        return cls(desks, max_wfh, [p.demand for p in people],
                   [list(p.wanted) for p in people], [p.breaks for p in people], partners, ids)

    def __post_init__(self):
        n = len(self.requests)
        if self.ids is not None:
            ids = tuple(self.ids)
            if len(ids) != n or not all(isinstance(key, UUID) for key in ids) or len(set(ids)) != n:
                raise ValueError("Expected one unique UUID per stakeholder")
            object.__setattr__(self, "ids", ids)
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
        ids = self.roster
        return Week(self.desks, self.max_wfh, [self.requests[i] for i in order],
                    [self.wanted[i] for i in order], [self.breaks[i] for i in order],
                    [sorted(int(inverse[j]) for j in self.partners[i]) for i in order],
                    tuple(ids[i] for i in order))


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
        self.deficit = None
        self.weeks = weeks
        self.rosters = [week.roster for week in weeks]
        self.requests = [np.asarray(w.requests, dtype=float) for w in weeks]
        if not weeks or len({len(r) for r in self.requests}) != 1:
            raise ValueError("Gym requires a fixed population size. Use AllocationSession for varying sizes.")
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
        options = {}
        if self.deficit is not None:
            from .temporal import repayment_targets
            debt, eligible = repayment_targets(week, self.deficit[person_at])
            if debt.any():
                options["repayment"] = (debt, eligible)
        slots, utilities = self.solve(week, weights[person_at], *(v[person_at] for v in history), **options)
        inverse = np.argsort(person_at)
        self.schedule = [slots[i] for i in inverse]
        received = np.array([sum(v is not None for v in row) for row in self.schedule], dtype=float)
        return self.requests[self.index], received, np.asarray(utilities, dtype=float)[inverse]

    def close(self):
        pass


def make_env(backend="cpmpy", weeks=None, *, shuffle=False, temporal=False, compensate=False):
    if compensate and not temporal:
        raise ValueError("Compensation requires temporal history")
    if weeks is None:
        data = examples()
        weeks = [data[str(i)] for i in range(4)]
    allocator = DeskAllocator(weeks, backend)
    if temporal:
        from .temporal import TemporalAllocationEnv
        return TemporalAllocationEnv(allocator, shuffle=shuffle, compensate=compensate)
    return FairAllocationEnv(allocator, shuffle=shuffle)
