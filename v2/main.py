"""RiskPaths: Monte Carlo risk simulation of a portfolio.

Reads the settings from a JSON file, estimates the parameters from
historical prices, simulates the portfolio with two models (correlated GBM
and historical bootstrap) and prints, saves and plots their risk measures.
"""

import argparse
import json
import logging
import os

import matplotlib
import numpy as np
import pandas as pd

from data import estimate, load_prices
from simulation import risk_summary, simulate_bootstrap, simulate_gbm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COLORS = {"GBM": "#257de0", "Bootstrap": "#f47230"}
logger = logging.getLogger("riskpaths")


def load_config(path):
    """Read and check the JSON settings file and return them as a dict.

    Raises ValueError if the weights are negative or do not sum to 1, or if
    the number of paths or the horizon is not positive.
    """
    with open(path, encoding="utf-8") as file:
        config = json.load(file)
    weights = config["weights"].values()
    # A small tolerance, because decimal weights such as 0.1 are not
    # exact in floating point.
    if min(weights) < 0 or abs(sum(weights) - 1) > 1e-6:
        raise ValueError("weights must be non-negative and sum to 1")
    if config["n_paths"] < 1 or config["horizon_days"] < 1:
        raise ValueError("n_paths and horizon_days must be at least 1")
    # Relative paths are read from the config file's own folder, so the
    # program works whatever the current directory is.
    folder = os.path.dirname(os.path.abspath(path))
    for key in ("data_file", "output_dir"):
        config[key] = os.path.join(folder, config[key])
    return config


def parse_args(argv=None):
    """Define and read the command-line options."""
    parser = argparse.ArgumentParser(
        description="RiskPaths: Monte Carlo portfolio risk simulator.")
    parser.add_argument("--config", metavar="FILE",
                        default=os.path.join(BASE_DIR, "config.json"),
                        help="JSON settings file (default: config.json)")
    parser.add_argument("--paths", type=int, metavar="N",
                        help="number of simulated paths")
    parser.add_argument("--seed", type=int, metavar="N", help="random seed")
    parser.add_argument("--no-plot", action="store_true",
                        help="do not draw the figure")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="show debug messages")
    return parser.parse_args(argv)


def run(config):
    """Estimate the parameters, simulate both models and value the paths.

    Returns a dict mapping each model name to its portfolio value paths of
    shape (n_paths, horizon_days + 1).
    """
    assets = list(config["weights"])
    prices = load_prices(config["data_file"], assets, config["min_rows"])
    mu, sigma, cov, log_returns = estimate(prices, config["trading_days"])
    for name, drift, vol in zip(assets, mu, sigma):
        logger.info("%s: drift %.4f, volatility %.4f", name, drift, vol)
    # The simulation starts from the most recent observed prices.
    s0 = prices.iloc[-1].values
    weights = np.array(list(config["weights"].values()))
    # Buy and hold: the units bought on day 0 never change.
    units = config["initial_value"] * weights / s0
    n_paths, n_steps = config["n_paths"], config["horizon_days"]
    years = n_steps / config["trading_days"]
    seed = config["seed"]
    asset_paths = {
        "GBM": simulate_gbm(mu, cov, s0, n_paths, n_steps, years, seed),
        "Bootstrap": simulate_bootstrap(log_returns, s0, n_paths, n_steps,
                                        seed),
    }
    logger.info("Simulated %d paths x %d days per model", n_paths, n_steps)
    # Portfolio value = sum of units x price, for every path and day.
    return {name: paths @ units for name, paths in asset_paths.items()}


def format_table(table):
    """Format the results table with percentages and thousands separators."""
    lines = [" " * 22 + "".join(f"{name:>14}" for name in table.columns)]
    for label, row in table.iterrows():
        if label.startswith("P(") or label == "Mean max drawdown":
            cells = [f"{value:.1%}" for value in row]
        else:
            cells = [f"{value:,.2f}" for value in row]
        lines.append(f"{label:<22}" + "".join(f"{c:>14}" for c in cells))
    return "\n".join(lines)


def plot(values, config, path):
    """Save a fan chart of the GBM model and the final-value histograms."""
    # Agg only draws to files: no window opens, no display is needed.
    matplotlib.use("Agg")
    # Imported after the backend is chosen, as matplotlib requires.
    import matplotlib.pyplot as plt
    initial, target = config["initial_value"], config["target_value"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    gbm = values["GBM"]
    days = np.arange(gbm.shape[1])
    low, q1, median, q3, high = np.percentile(gbm, [5, 25, 50, 75, 95],
                                              axis=0)
    left.fill_between(days, low, high, color="#cce3fd", label="5-95%")
    left.fill_between(days, q1, q3, color="#84b9f3", label="25-75%")
    left.plot(days, median, color="#1757ac", linewidth=2, label="Median")
    left.axhline(initial, color="#666666", linestyle="--", linewidth=1,
                 label="Initial value")
    if target is not None:
        left.axhline(target, color="#191919", linestyle=":", linewidth=1,
                     label="Target")
    left.set(title="Portfolio value, GBM model", xlabel="Trading days ahead",
             ylabel="Portfolio value")
    left.legend(loc="upper left", frameon=False, fontsize=8)
    for name, paths in values.items():
        final = paths[:, -1]
        # Step histograms let the two distributions overlap readably.
        right.hist(final, bins=60, histtype="step", linewidth=2,
                   color=COLORS[name], label=name)
        var = initial - np.percentile(final, 5)
        right.axvline(initial - var, color=COLORS[name], linestyle="--",
                      linewidth=1, label=f"{name} VaR 95%: {var:,.0f}")
    right.set(title="Final portfolio value", xlabel="Portfolio value",
              ylabel="Number of paths")
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.grid(True, color="#e7e7e7")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    """Run the whole analysis; return 0 on success and 2 on invalid input."""
    args = parse_args(argv)
    # force=True replaces earlier handlers, so calling main() twice in
    # one session does not print every message twice.
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s", force=True)
    try:
        config = load_config(args.config)
        if args.paths is not None:
            config["n_paths"] = args.paths
        # Seed 0 is valid, so test for None rather than for falsiness.
        if args.seed is not None:
            config["seed"] = args.seed
        values = run(config)
    except (OSError, KeyError, ValueError) as error:
        # One clear message instead of a traceback; exit code 2 tells a
        # calling script that the input was invalid.
        logger.error("%s", error)
        return 2
    summaries = {name: risk_summary(paths, config["initial_value"],
                                    config["target_value"],
                                    config["confidence_levels"])
                 for name, paths in values.items()}
    table = pd.DataFrame(summaries)
    print(format_table(table))
    os.makedirs(config["output_dir"], exist_ok=True)
    table.to_csv(os.path.join(config["output_dir"], "summary.csv"))
    if not args.no_plot:
        plot(values, config, os.path.join(config["output_dir"],
                                          "results.png"))
    logger.info("Results saved in %s", config["output_dir"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
