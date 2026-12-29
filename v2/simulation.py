"""Simulate future price paths and measure the risk of a portfolio."""

import numpy as np


def simulate_gbm(mu, cov, s0, n_paths, n_steps, years, seed=None):
    """Simulate correlated geometric Brownian motion for several assets.

    Returns price paths of shape (n_paths, n_steps + 1, n_assets) starting
    from the prices s0. The same seed always gives the same paths.
    """
    np.random.seed(seed)
    dt = years / n_steps
    # Draw every shock at once instead of looping over time steps.
    shocks = np.random.normal(size=(n_paths, n_steps, len(s0)))
    # Independent shocks times the Cholesky factor L of the covariance
    # (cov = L @ L.T) have exactly the estimated covariance.
    z = shocks @ np.linalg.cholesky(cov).T
    # The diagonal of the covariance holds each asset's variance.
    increments = (mu - 0.5 * np.diag(cov)) * dt + np.sqrt(dt) * z
    return grow(s0, increments)


def simulate_bootstrap(log_returns, s0, n_paths, n_steps, seed=None):
    """Simulate paths by replaying randomly chosen historical days.

    Each simulated day reuses the log-returns of one historical day, drawn
    with replacement. No distribution is assumed, so the fat tails of the
    data are kept. Returns paths of shape (n_paths, n_steps + 1, n_assets).
    """
    np.random.seed(seed)
    days = np.random.randint(0, len(log_returns), size=(n_paths, n_steps))
    # Taking whole rows keeps the returns of one day together, which
    # preserves the correlation between assets.
    return grow(s0, log_returns[days])


def grow(s0, increments):
    """Turn daily log-increments into price paths that start at s0."""
    start = np.zeros((len(increments), 1, len(s0)))
    # Summing log-increments along time gives the log-price at each step;
    # the leading zeros make the first column equal to s0.
    log_paths = np.concatenate([start, np.cumsum(increments, axis=1)], axis=1)
    return s0 * np.exp(log_paths)


def risk_summary(values, initial, target=None, levels=(0.95, 0.99)):
    """Return the risk measures of simulated portfolio value paths.

    values has shape (n_paths, n_steps + 1). VaR and CVaR are positive
    losses measured from the initial value: a VaR 95% of 1,000 means that
    95% of the scenarios lose at most 1,000. Probabilities are shares of
    scenarios. Returns a dict that keeps the order of the printed table.
    """
    final = values[:, -1]
    summary = {
        "Mean final value": final.mean(),
        "Median final value": np.median(final),
        # The mean of a boolean array is the share of True values.
        "P(loss)": np.mean(final < initial),
    }
    for level in levels:
        # Only the worst (1 - level) share of scenarios ends below cutoff.
        cutoff = np.percentile(final, (1 - level) * 100)
        summary[f"VaR {level:.0%}"] = initial - cutoff
        # CVaR averages the losses beyond the VaR, so it is never smaller.
        summary[f"CVaR {level:.0%}"] = initial - final[final <= cutoff].mean()
    if target is not None:
        summary["P(final >= target)"] = np.mean(final >= target)
        # A path touches the target if its highest value reaches it.
        summary["P(touch target)"] = np.mean(values.max(axis=1) >= target)
    # Drawdown: fall from the highest value reached so far on each path.
    peaks = np.maximum.accumulate(values, axis=1)
    summary["Mean max drawdown"] = (1 - values / peaks).max(axis=1).mean()
    return summary
