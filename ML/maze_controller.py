import numpy as np


class Controller:
    def __init__(self, policy=None):
        self.target = np.zeros(2)
        self.policy = policy

    def set_target(self, target):
        self.target = np.asarray(target[:2], dtype=float)

    def step(self, state, info):
        if self.policy is not None:
            ctrl = np.asarray(self.policy(state), dtype=float)
        else:
            ctrl = np.random.uniform(low=-1.0, high=1.0, size=8)
        return np.clip(ctrl, -1.0, 1.0)