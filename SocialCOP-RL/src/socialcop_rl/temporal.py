"""Track selection on contested preferred days separately from weekly coverage."""

import gymnasium as gym
import numpy as np

from .allocation import FairAllocationEnv


def contested_days(week):
    interested = np.array([[request > 0 and day in wanted for day in range(5)]
                           for request, wanted in zip(week.requests, week.wanted, strict=True)])
    return interested & (interested.sum(axis=0) > week.desks)


def repayment_targets(week, deficit):
    """Past unpaid claims in hundredths, capped at this week's opportunities."""
    eligible = contested_days(week)
    debt = np.rint(np.clip(deficit, 0, eligible.sum(axis=1)) * 100).astype(int)
    return debt, eligible


def selection_credit(week, schedule):
    """Return wins and equal-share claims in the original person order."""
    interested = contested_days(week)
    attendance = np.array([[desk is not None for desk in row] for row in schedule])
    if attendance.shape != interested.shape:
        raise ValueError("Expected a complete five-day schedule for every person")
    count = interested.sum(axis=0)
    probability = np.divide(week.desks, count, out=np.zeros(5), where=count > 0)
    wins = (interested & attendance).sum(axis=1)
    return wins, (interested * probability).sum(axis=1)


class TemporalAllocationEnv(FairAllocationEnv):
    """Additional observation of wins minus expected selections over this episode."""

    def __init__(self, base, *, shuffle=False, compensate=False):
        self.compensate = compensate
        super().__init__(base, shuffle=shuffle)
        self.observation_space = gym.spaces.Dict({
            **base.observation_space.spaces,
            "balance": gym.spaces.Box(-1, 1, self.action_space.shape, dtype=np.float64),
        })

    def observe(self):
        # Bound only the network input. Retain the full ledger for audits.
        return dict(super().observe(), balance=np.tanh(self.wins - self.claims))

    def step_with_order(self, action, order):
        if self.compensate:
            self.base.deficit = self.claims - self.wins
        return super().step_with_order(action, order)

    def _record_week(self, info):
        wins, claims = selection_credit(self.base.weeks[self.base.index], info["schedule"])
        self.wins += wins
        self.claims += claims
        info.update(wins=self.wins.copy(), claims=self.claims.copy(), balance=self.wins - self.claims)
        super()._record_week(info)
