# RiskPaths (short version)

Monte Carlo risk simulator for a three-asset portfolio. It estimates drift and
covariance from historical prices, simulates one year of portfolio values with
two models (correlated GBM and historical bootstrap) and reports VaR, CVaR,
probability of loss, probability of reaching a target and maximum drawdown.

## Files

| File | Role |
|---|---|
| `main.py` | Config file, command line, logging, results table, CSV and figure |
| `data.py` | Loads and validates prices, estimates drift, volatility and covariance |
| `simulation.py` | GBM and bootstrap simulations, risk measures |
| `config.json` | Portfolio, horizon, number of paths, seed, confidence levels |
| `data/portfolio_prices.csv` | Synthetic daily prices of three assets, 2023-2025 |
| `report.pdf` | Draft project report (source in `report/report.html`) |

## Run

```
pip install -r requirements.txt
python main.py
python main.py --paths 20000 --seed 7
python main.py --config other.json --no-plot -v
```

Results are printed and saved to `outputs/summary.csv` and
`outputs/results.png`. Invalid settings or data stop with a one-line error and
exit code 2.
