import numpy as np
import gymnasium as gym
from gymnasium import spaces


class AIFirewallEnv(gym.Env):

    def __init__(self, features, labels):

        super().__init__()

        self.features = np.asarray(features, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)

        self.current_index = 0

        # Two possible firewall actions:
        # 0 = ALLOW
        # 1 = BLOCK
        self.action_space = spaces.Discrete(2)

        # Observation is the processed traffic feature vector
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.features.shape[1],),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_index = 0

        observation = self.features[self.current_index]

        return observation, {}

    def step(self, action):

        true_label = self.labels[self.current_index]

        # Correct decision
        if action == true_label:
            reward = 1.0
        else:
            reward = -1.0

        self.current_index += 1

        terminated = self.current_index >= len(self.features)

        if not terminated:
            observation = self.features[self.current_index]
        else:
            observation = np.zeros(
                self.features.shape[1],
                dtype=np.float32
            )

        info = {
            "true_label": int(true_label),
            "action": int(action)
        }

        return observation, reward, terminated, False, info