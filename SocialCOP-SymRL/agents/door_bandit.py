import gymnasium as gym
from gymnasium import spaces
import numpy as np

class DoorBanditEnv(gym.Env):
    """A one-step environment where the agent selects the door containing the prize.

    Doors:  [0]  [1]  [2]  [3]  [4]
            ---- ---- ---- ---- ----
            | X| | X| |  | |  | |  |
            ---- ---- ---- ---- ----
            | 0| | 0| | 1| | 0| | 0|
            ---- ---- ---- ---- ----

    ignore_door_up_to=1 ignores doors 0 and 1. This can be used during training and testing
    That way, we see if the policy generalizes. With a standard MLP, it doesn't
    Prize_door in this example is door 2, so the observation is [0, 0, 1, 0, 0]

    Action space: Discrete(num_doors) - the door to pick
    Observation space: a binary array indicating the prize door (it has a one on it)
    """

    def __init__(self, num_doors=5, ignore_door_up_to = 0):
        super(DoorBanditEnv, self).__init__()
        self.num_doors = num_doors
        self.ignore_door_up_to = ignore_door_up_to
        self.action_space = spaces.Discrete(num_doors)
        # Update observation space to be a binary array of length num_doors
        self.observation_space = spaces.Box(low=0, high=1, shape=(num_doors,), dtype=np.int8)
        self.prize_door = np.random.randint(num_doors)
        
    def reset(self, seed=41):
        self.prize_door = np.random.randint(self.ignore_door_up_to, self.num_doors)
        # Create observation array with 1 at prize door location
        observation = np.zeros(self.num_doors, dtype=np.int8)
        observation[self.prize_door] = 1
        return observation, {}  # In Gymnasium, reset returns (observation, info)

    def step(self, action):
        '''
        Step function for the DoorBanditEnv environment.
        The agent selects a door, and the environment returns the reward based on whether the selected door
        contains the prize.
        Always done after one step
        '''
        assert self.action_space.contains(action), "Invalid action"
        if action == self.prize_door:
            reward = 100
        else:
            reward = -1
        done = True
        # Return current observation state
        observation = np.zeros(self.num_doors, dtype=np.int8)
        observation[self.prize_door] = 1
        truncated = False
        return observation, reward, done, truncated, {}

    def render(self, mode='human'):
        pass

    def close(self):
        pass

# Example usage
if __name__ == "__main__":
    env = DoorBanditEnv(num_doors=5)
    obs = env.reset()
    print(f"Initial observation: {obs}")
    action = 2  # Example action
    obs, reward, done, truncated, info = env.step(action)
    print(f"Action: {action}, Reward: {reward}, Done: {done}")