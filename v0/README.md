# RiskPaths – v0

First runnable version of the project.

## What it does

1. Loads daily closing prices from `data/sample_prices.csv` (synthetic data).
2. Computes daily log returns and estimates the annual drift and volatility.
3. Simulates 1,000 price paths over one year (252 trading days) with a
   Geometric Brownian Motion model (fixed seed, so results are reproducible).
4. Prints the starting price, the mean final price and the 5th percentile of
   the final price.

## Files

| File             | Role                                                   |
|------------------|--------------------------------------------------------|
| `main.py`        | Entry point: runs the whole pipeline and prints results |
| `data_loader.py` | `DataLoader` class: reads the CSV and estimates parameters |
| `simulator.py`   | `Simulator` class: generates the GBM price paths        |
| `data/`          | Input data (`sample_prices.csv`)                        |

## How to run

From this folder, after installing the requirements (see the main README):

```bash
python main.py
```

Expected output (example):

```
Loaded 783 prices from .../v0/data/sample_prices.csv
Estimated drift: -0.1743, volatility: 0.1796
Start price: 55.40
Mean final price after 1 year: 46.56
5th percentile of final price: 34.12
```
