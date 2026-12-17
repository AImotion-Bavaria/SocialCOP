"""Run a trained policy on changing weekly rosters without resetting identity history."""

from contextlib import closing

import numpy as np

from .desks import make_env
from .policy import FairAllocationPolicy, TemporalAllocationPolicy


class AllocationSession:
    """One in-memory episode. The policy weights stay fixed across weekly solves."""

    def __init__(self, policy, backend="cpmpy", *, compensate=False, seed=None):
        if not isinstance(policy, FairAllocationPolicy):
            raise TypeError("Expected a demand-aware policy")
        self.temporal = isinstance(policy, TemporalAllocationPolicy)
        if compensate and not self.temporal:
            raise ValueError("Compensation requires a temporal policy")
        self.policy = policy
        self.backend = backend
        self.compensate = compensate
        self.rng = np.random.default_rng(seed)
        self.history = {}

    def allocate(self, week):
        """Return the five-day desk schedule keyed by stakeholder UUID."""
        if week.ids is None:
            raise ValueError("Changing rosters require explicit stakeholder UUIDs")
        count = len(week.ids)
        policy = self.policy
        if policy.action_space.shape != (count,):
            policy = policy.for_population(count)
        with closing(make_env(self.backend, [week], temporal=self.temporal,
                              compensate=self.compensate)) as env:
            obs, _ = env.reset(options={"history": self.history})
            action, _ = policy.predict(obs, deterministic=True)
            _, _, _, _, info = env.step_with_order(action, self.rng.permutation(count))
            self.history = env.history
            return dict(zip(info["ids"], info["schedule"], strict=True))
