import numpy as np


class Simulator:

    def __init__(self, n_paths=1000, n_steps=252, seed=None):
        self.n_paths = n_paths
        self.n_steps = n_steps
        self.seed = seed

    def simulate_gbm(self, s0, mu, sigma, horizon_years=1.0):
        if self.seed is not None:
            np.random.seed(self.seed)
        dt = horizon_years / self.n_steps
        paths = np.zeros((self.n_paths, self.n_steps + 1))
        paths[:, 0] = s0
        for t in range(1, self.n_steps + 1):
            z = np.random.normal(size=self.n_paths)
            growth = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
            paths[:, t] = paths[:, t - 1] * np.exp(growth)
        return paths

    def run(self, model, s0, horizon_years=1.0):
        if self.seed is not None:
            np.random.seed(self.seed)
        return model.simulate(s0, self.n_paths, self.n_steps, horizon_years)
