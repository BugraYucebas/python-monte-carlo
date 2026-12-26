import numpy as np


class PriceModel:

    def __init__(self, name):
        self.name = name

    def simulate(self, s0, n_paths, n_steps, horizon_years):
        raise NotImplementedError("subclasses must implement simulate()")

    def __str__(self):
        return self.name


class GBMModel(PriceModel):

    def __init__(self, mu, sigma):
        super().__init__("GBM")
        self.mu = mu
        self.sigma = sigma

    def simulate(self, s0, n_paths, n_steps, horizon_years):
        dt = horizon_years / n_steps
        z = np.random.normal(size=(n_paths, n_steps))
        drift = (self.mu - 0.5 * self.sigma ** 2) * dt
        increments = drift + self.sigma * np.sqrt(dt) * z
        log_paths = np.cumsum(increments, axis=1)
        paths = np.empty((n_paths, n_steps + 1))
        paths[:, 0] = s0
        paths[:, 1:] = s0 * np.exp(log_paths)
        return paths


class CorrelatedGBMModel(PriceModel):

    def __init__(self, mu, cov):
        super().__init__("Correlated GBM")
        self.mu = np.asarray(mu, dtype=float)
        self.cov = np.asarray(cov, dtype=float)
        self.cholesky = np.linalg.cholesky(self.cov)

    def simulate(self, s0, n_paths, n_steps, horizon_years):
        s0 = np.asarray(s0, dtype=float)
        n_assets = len(s0)
        dt = horizon_years / n_steps
        shocks = np.random.normal(size=(n_paths, n_steps, n_assets))
        z = shocks @ self.cholesky.T
        drift = (self.mu - 0.5 * np.diag(self.cov)) * dt
        increments = drift + np.sqrt(dt) * z
        log_paths = np.cumsum(increments, axis=1)
        paths = np.empty((n_paths, n_steps + 1, n_assets))
        paths[:, 0, :] = s0
        paths[:, 1:, :] = s0 * np.exp(log_paths)
        return paths
