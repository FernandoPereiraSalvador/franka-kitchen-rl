import numpy as np
import random
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity=50000, seed=42):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state, action, reward, next_state,
             terminated, truncated):
        self.buffer.append((
            np.array(state, dtype=np.float32, copy=True),
            np.array(action, dtype=np.float32, copy=True),
            float(reward),
            np.array(next_state, dtype=np.float32, copy=True),
            bool(terminated),
            bool(truncated),
        ))

    def sample(self, batch_size):
        samples = self.rng.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, terminated, truncated = (
            zip(*samples)
        )

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.float32),
            np.array(rewards, dtype=np.float32).reshape(-1, 1),
            np.array(next_states, dtype=np.float32),
            np.array(terminated, dtype=np.float32).reshape(-1, 1),
            np.array(truncated, dtype=np.float32).reshape(-1, 1),
        )

    def __len__(self):
        return len(self.buffer)