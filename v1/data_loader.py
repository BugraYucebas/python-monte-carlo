import numpy as np
import pandas as pd


class DataLoader:

    def __init__(self, path, price_column="Close"):
        self.path = path
        self.price_column = price_column
        self.prices = None

    def load(self):
        df = pd.read_csv(self.path, index_col=0, parse_dates=True)
        if self.price_column not in df.columns:
            raise KeyError(f"column '{self.price_column}' not found in {self.path}")
        self.prices = df[self.price_column].dropna()
        return self.prices

    def log_returns(self):
        if self.prices is None:
            self.load()
        return np.log(self.prices / self.prices.shift(1)).dropna()

    def estimate_parameters(self, trading_days=252):
        returns = self.log_returns()
        sigma = returns.std() * np.sqrt(trading_days)
        mu = returns.mean() * trading_days + 0.5 * sigma ** 2
        return mu, sigma


class MultiAssetLoader(DataLoader):

    def __init__(self, path, columns=None):
        super().__init__(path)
        self.columns = columns

    def load(self):
        df = pd.read_csv(self.path, index_col=0, parse_dates=True)
        columns = list(df.columns)
        if self.columns is not None:
            columns = list(self.columns)
        missing = [name for name in columns if name not in df.columns]
        if missing:
            raise KeyError(f"columns {missing} not found in {self.path}")
        self.prices = df[columns].dropna()
        return self.prices

    def covariance(self, trading_days=252):
        return self.log_returns().cov().values * trading_days

    def correlation(self):
        return self.log_returns().corr()
