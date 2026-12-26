import os

import numpy as np

from data_loader import DataLoader, MultiAssetLoader
from models import CorrelatedGBMModel, GBMModel
from portfolio import Portfolio
from risk_metrics import RiskMetrics
from simulator import Simulator

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample_prices.csv")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PORTFOLIO_PATH = os.path.join(BASE_DIR, "data", "portfolio_prices.csv")
WEIGHTS = {"ASSET_A": 0.5, "ASSET_B": 0.3, "ASSET_C": 0.2}
INITIAL_VALUE = 10000.0
TARGET_VALUE = 11000.0
N_PATHS = 5000
N_STEPS = 252
SEED = 42
HORIZON_YEARS = 1.0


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

    metrics = RiskMetrics(final_values, s0)
    print(f"VaR 95%: {metrics.var(0.95):.2f}, "
          f"CVaR 95%: {metrics.cvar(0.95):.2f}")

    model = GBMModel(mu, sigma)
    model_paths = simulator.run(model, s0, horizon_years=1.0)
    print(f"{model} model mean final price: {model_paths[:, -1].mean():.2f}"
          f" (analytical: {s0 * np.exp(mu * 1.0):.2f})")

    run_portfolio()


def run_portfolio():
    portfolio = Portfolio(WEIGHTS, INITIAL_VALUE)
    loader = MultiAssetLoader(PORTFOLIO_PATH, columns=portfolio.assets)
    prices = loader.load()
    mu, sigma = loader.estimate_parameters()

    print()
    print(f"Loaded {len(prices)} prices for {len(portfolio.assets)} assets "
          f"from {PORTFOLIO_PATH}")
    for asset in portfolio.assets:
        print(f"{asset}: drift {mu[asset]:.4f}, volatility {sigma[asset]:.4f}")
    print("Correlation of log returns:")
    print(loader.correlation().round(2))

    s0 = prices.iloc[-1].values
    model = CorrelatedGBMModel(mu.values, loader.covariance())
    simulator = Simulator(n_paths=N_PATHS, n_steps=N_STEPS, seed=SEED)
    asset_paths = simulator.run(model, s0, horizon_years=HORIZON_YEARS)
    value_paths = portfolio.value_paths(asset_paths, s0)
    metrics = RiskMetrics(value_paths[:, -1], INITIAL_VALUE)
    summary = metrics.summary((0.95, 0.99))

    print()
    print(f"{portfolio}, {N_PATHS} paths, {model} model, "
          f"{HORIZON_YEARS:g} year")
    print(f"Mean final value: {summary['mean']:.2f}")
    print(f"Median final value: {summary['median']:.2f}")
    for level in ("95%", "99%"):
        print(f"VaR {level}: {summary['VaR ' + level]:.2f}, "
              f"CVaR {level}: {summary['CVaR ' + level]:.2f}")
    print(f"Probability of loss: {summary['probability_of_loss']:.1%}")
    target_probability = metrics.probability_of_target(TARGET_VALUE)
    print(f"Probability of reaching {TARGET_VALUE:.2f}: "
          f"{target_probability:.1%}")


if __name__ == "__main__":
    main()
