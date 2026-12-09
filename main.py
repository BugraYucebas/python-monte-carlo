import os

import numpy as np

from data_loader import DataLoader
from simulator import Simulator

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample_prices.csv")


def main():
    loader = DataLoader(DATA_PATH)
    prices = loader.load()
    mu, sigma = loader.estimate_parameters()
    print(f"Loaded {len(prices)} prices from {DATA_PATH}")
    print(f"Estimated drift: {mu:.4f}, volatility: {sigma:.4f}")

    s0 = prices.iloc[-1]
    simulator = Simulator(n_paths=1000, n_steps=252, seed=42)
    paths = simulator.simulate_gbm(s0, mu, sigma, horizon_years=1.0)
    final_values = paths[:, -1]

    print(f"Start price: {s0:.2f}")
    print(f"Mean final price after 1 year: {final_values.mean():.2f}")
    print(f"5th percentile of final price: {np.percentile(final_values, 5):.2f}")


if __name__ == "__main__":
    main()
