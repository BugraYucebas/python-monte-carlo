import numpy as np


class Portfolio:

    def __init__(self, weights, initial_value):
        self.weights = dict(weights)
        self.initial_value = initial_value
        if any(weight < 0 for weight in self.weights.values()):
            raise ValueError("weights must not be negative")
        if abs(sum(self.weights.values()) - 1.0) > 1e-6:
            raise ValueError("weights must sum to 1")

    @property
    def assets(self):
        return list(self.weights)

    def units(self, start_prices):
        weights = np.array([self.weights[asset] for asset in self.assets])
        start_prices = np.asarray(start_prices, dtype=float)
        return self.initial_value * weights / start_prices

    def value_paths(self, asset_paths, start_prices):
        return asset_paths @ self.units(start_prices)

    def __str__(self):
        parts = ", ".join(f"{asset} {weight:.0%}"
                          for asset, weight in self.weights.items())
        return f"Portfolio({self.initial_value:.2f}: {parts})"
