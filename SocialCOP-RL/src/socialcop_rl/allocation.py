"""Demand-aware weekly desk allocation with a running service history."""

from dataclasses import dataclass
from pathlib import Path
import re

import gymnasium as gym
import numpy as np


def read_requests(path, n):
    # Parse only the numeric assignment. The other DZN fields contain enums
    # unsupported by the Python parser. The solver cross-checks this at step().
    text = re.sub(r"%[^\n]*", "", Path(path).read_text(encoding="utf-8"))
    match = re.search(r"\bwanted_number_days\s*=\s*\[.*?\]\s*;", text, re.S)
    if not match:
        raise ValueError(f"Missing wanted_number_days in {path}")
    from minizinc.dzn import parse_dzn
    days = parse_dzn(match.group())["wanted_number_days"]
    if len(days) != n or any(len(day) != 1 for day in days):
        raise ValueError("Expected one requested day count per person")
    requests = np.array([next(iter(day)) for day in days], dtype=np.float64)
    if np.any((requests < 0) | (requests > 5)):
        raise ValueError("Weekly demand must be between zero and five")
    return requests


def metrics(requested, received, coverage, active):
    filled = np.minimum(requested, received)
    demand = requested.sum()
    return {
        "fulfilled": float(filled.sum() / demand) if demand else 1.0,
        "worst_coverage": float(coverage[active].min()) if active.any() else 1.0,
        "excess_days": float((received - filled).sum()),
    }


@dataclass(frozen=True)
class History:
    total: float = 0.0
    filled: float = 0.0
    utility: float = 0.0
    wins: int = 0
    claims: float = 0.0


class FairAllocationEnv(gym.Env):
    """Keep the public person order stable while randomizing internal solver slots."""

    def __init__(self, base, *, shuffle=False):
        self.base = base
        self.action_space = base.action_space
        self.observation_space = base.observation_space
        self.shuffle = shuffle
        if hasattr(base, "requests"):
            self.requests = base.requests
        else:
            # Original MiniZinc experiments supply DZN files directly.
            exp = base.experiment
            self.requests = [read_requests(Path(exp.path) / "data" / name, exp.num_agents)
                             for name in exp.model_inst[1]]
        if not self.requests:
            raise ValueError("At least one weekly instance is required")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.order = np.arange(len(self.requests))
        if self.shuffle:
            self.np_random.shuffle(self.order)
        self.week = 0
        self.history = dict((options or {}).get("history", {}))
        self._load_roster()
        return self.observe(), {"ids": self.ids}

    def _load_roster(self):
        rosters = getattr(self.base, "rosters", None)
        self.ids = (rosters[self.order[self.week]] if rosters is not None
                    else tuple(range(len(self.requests[0]))))
        records = [self.history.get(key, History()) for key in self.ids]
        self.total = np.array([h.total for h in records], dtype=float)
        self.filled = np.array([h.filled for h in records], dtype=float)
        self.coverage = np.divide(self.filled, self.total, out=np.ones_like(self.total),
                                  where=self.total > 0)
        self.utility = np.array([h.utility for h in records], dtype=float)
        self.wins = np.array([h.wins for h in records], dtype=int)
        self.claims = np.array([h.claims for h in records], dtype=float)

    def _record_week(self, info):
        for i, key in enumerate(self.ids):
            self.history[key] = History(float(self.total[i]), float(self.filled[i]),
                                        float(self.utility[i]), int(self.wins[i]), float(self.claims[i]))
        info["ids"] = self.ids

    def observe(self):
        demand = self.requests[self.order[self.week]] if self.week < len(self.order) else np.zeros_like(self.total)
        return {"required": demand / 5, "received": self.coverage.copy(), "valuation": self.utility.copy()}

    def step(self, action):
        # Sample independently even when the policy uses deterministic prediction.
        return self.step_with_order(action, self.np_random.permutation(len(self.total)))

    def step_with_order(self, action, order):
        """Replay a specific solver-slot draw for controlled audits."""
        if self.week >= len(self.order):
            raise RuntimeError("Reset after the final week")
        order = np.asarray(order)
        if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(len(self.total))):
            raise ValueError("Expected a permutation of person indices")
        self.base.index = int(self.order[self.week])
        requested, received, utility = self.base.allocate(
            action, history=(self.total, self.filled), person_at=order
        )
        if not np.array_equal(requested, self.requests[self.base.index]):
            raise ValueError("Observed demand disagrees with the solver")
        self.total += requested
        self.filled += np.minimum(requested, received)
        np.divide(self.filled, self.total, out=self.coverage, where=self.total > 0)
        # Two five-day preference terms, one break term, at most n partner points.
        self.utility = np.clip(utility / (11 + len(requested)), 0, 1)
        report = metrics(requested, received, self.coverage, self.total > 0)
        reward = (0.5 * report["fulfilled"] + 0.3 * report["worst_coverage"]
                  + 0.2 * self.utility.mean() - report["excess_days"] / (5 * len(requested)))
        self.week += 1
        info = dict(report, required=requested, received=received, utilities=utility)
        if getattr(self.base, "schedule", None) is not None:
            info["schedule"] = self.base.schedule
        self._record_week(info)
        if self.week < len(self.order):
            self._load_roster()
        info["next_ids"] = self.ids
        return self.observe(), float(reward), self.week == len(self.order), False, info

    def close(self):
        self.base.close()
