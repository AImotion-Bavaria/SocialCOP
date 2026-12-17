"""Seedable one-step version of SocialCOP-MiniZinc's DoorBanditEnv."""

import gymnasium as gym
import numpy as np


class DoorBanditEnv(gym.Env):
    def __init__(self, num_doors=5, ignore_door_up_to=0):
        if not 0 <= ignore_door_up_to < num_doors:
            raise ValueError("At least one prize position must remain")
        self.first = ignore_door_up_to
        self.action_space = gym.spaces.Discrete(num_doors)
        self.observation_space = gym.spaces.Box(0, 1, (num_doors,), dtype=np.int8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.prize = int(self.np_random.integers(self.first, self.action_space.n))
        self.obs = np.zeros(self.action_space.n, dtype=np.int8)
        self.obs[self.prize] = 1
        return self.obs.copy(), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Invalid door")
        return self.obs.copy(), 100 if action == self.prize else -1, True, False, {}
