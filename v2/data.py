"""Load historical prices and estimate the parameters of the models."""

import numpy as np
import pandas as pd


def load_prices(path, assets, min_rows=30):
    """Read the price columns of the given assets and check them.

    The CSV file must have the dates in its first column and one column per
    asset. Raises ValueError if a column is missing, if a price is not a
    number or not strictly positive, or if there are fewer than min_rows
    dates. Returns a DataFrame with one column per asset.
    """
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    missing = [name for name in assets if name not in prices.columns]
    if missing:
        raise ValueError(f"columns {missing} not found in {path}")
    # Drop a date if any asset is missing there, so every row is a
    # complete observation of all assets.
    prices = prices[assets].dropna()
    # A column containing text is read as strings instead of numbers.
    if not all(np.issubdtype(kind, np.number) for kind in prices.dtypes):
        raise ValueError(f"non-numeric prices in {path}")
    # The logarithm of a zero or negative price is undefined.
    if (prices <= 0).any().any():
        raise ValueError(f"prices must be strictly positive in {path}")
    if len(prices) < min_rows:
        raise ValueError(f"only {len(prices)} prices in {path}, "
                         f"at least {min_rows} are needed")
    return prices


def estimate(prices, trading_days=252):
    """Estimate annual drift, volatility and covariance from daily prices.

    Returns (mu, sigma, cov, log_returns): mu and sigma are arrays with one
    value per asset, cov is the annual covariance matrix and log_returns
    the array of daily log-returns used by the bootstrap.
    """
    # Log-returns add up over time, which is what GBM assumes; the
    # first day has no previous price and is dropped.
    log_returns = np.log(prices / prices.shift(1)).dropna()
    # Variance grows linearly with time, so daily volatility scales
    # with the square root of the number of trading days.
    sigma = log_returns.std() * np.sqrt(trading_days)
    # Under GBM the mean log-return is mu - sigma^2 / 2, so the
    # correction is added back to recover the drift mu.
    mu = log_returns.mean() * trading_days + 0.5 * sigma ** 2
    cov = log_returns.cov().values * trading_days
    return mu.values, sigma.values, cov, log_returns.values
