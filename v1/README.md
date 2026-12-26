# RiskPaths – v1

Second version of the project. Everything from v0 still runs unchanged; v1
adds a multi-asset portfolio and proper risk metrics on top of it.

## What it adds over v0

1. `PriceModel` parent class with two models: `GBMModel` (single asset,
   vectorised over time steps) and `CorrelatedGBMModel` (several assets whose
   random shocks are correlated through a Cholesky decomposition of the
   covariance matrix).
2. `MultiAssetLoader`: reads several price columns at once and estimates the
   drift, volatility, covariance and correlation of every asset.
3. `Portfolio`: holds the asset weights and initial value, checks that the
   weights are valid, and turns simulated asset paths into portfolio values.
4. `RiskMetrics`: Value at Risk (VaR), Conditional VaR (Expected Shortfall),
   probability of loss and probability of reaching a target value.
5. `main.py` first runs the v0 single-asset simulation (same output as v0,
   plus VaR/CVaR and a check against the analytical GBM mean), then simulates
   a 3-asset portfolio of 10,000 over one year with 5,000 paths.

## Files

| File                       | Role                                                        |
|----------------------------|-------------------------------------------------------------|
| `main.py`                  | Entry point: single-asset run (v0) and portfolio run        |
| `data_loader.py`           | `DataLoader` (v0) and `MultiAssetLoader` (new)              |
| `simulator.py`             | `Simulator`: v0 GBM loop plus `run()` for any price model   |
| `models.py`                | `PriceModel`, `GBMModel`, `CorrelatedGBMModel`              |
| `portfolio.py`             | `Portfolio`: weights, units held, portfolio value paths     |
| `risk_metrics.py`          | `RiskMetrics`: VaR, CVaR, probabilities, summary            |
| `data/sample_prices.csv`   | Single-asset prices (same file as v0)                       |
| `data/portfolio_prices.csv`| Daily prices of three assets `ASSET_A`, `ASSET_B`, `ASSET_C` |

Both data files are synthetic (generated with fixed seeds), not real market
data.

## How to run

From this folder, after installing the requirements (see the main README):

```bash
python main.py
```

Expected output:

```
Loaded 783 prices from .../v1/data/sample_prices.csv
Estimated drift: -0.1743, volatility: 0.1796
Start price: 55.40
Mean final price after 1 year: 46.56
5th percentile of final price: 34.12
VaR 95%: 21.28, CVaR 95%: 23.85
GBM model mean final price: 46.52 (analytical: 46.54)

Loaded 783 prices for 3 assets from .../v1/data/portfolio_prices.csv
ASSET_A: drift 0.2660, volatility 0.2445
ASSET_B: drift -0.0580, volatility 0.1778
ASSET_C: drift -0.0800, volatility 0.1220
Correlation of log returns:
         ASSET_A  ASSET_B  ASSET_C
ASSET_A     1.00      0.6     0.28
ASSET_B     0.60      1.0     0.40
ASSET_C     0.28      0.4     1.00

Portfolio(10000.00: ASSET_A 50%, ASSET_B 30%, ASSET_C 20%), 5000 paths, Correlated GBM model, 1 year
Mean final value: 11202.64
Median final value: 10939.11
VaR 95%: 1792.69, CVaR 95%: 2322.98
VaR 99%: 2628.43, CVaR 99%: 3025.22
Probability of loss: 29.0%
Probability of reaching 11000.00: 48.7%
```

VaR and CVaR are losses in currency units measured from the initial value
(for example, with 95% confidence the portfolio does not lose more than
1,792.69 over the year).
