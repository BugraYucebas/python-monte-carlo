# RiskPaths – Monte Carlo risk simulation (Group 11)

Intro to Python project. RiskPaths estimates the future risk of a financial
asset/portfolio by simulating many possible price paths (Monte Carlo,
Geometric Brownian Motion) and summarising the distribution of outcomes.

**Group members:** Louis-Charles Mincheneau, Marco Norito Sala, Buğra Yücebas

## Contents

| Folder / file      | Description                                              |
|--------------------|----------------------------------------------------------|
| `v0/`              | First working version: single asset, GBM simulation      |
| `v1/`              | Second version: correlated multi-asset portfolio, PriceModel classes, VaR/CVaR risk metrics |
| `v2/`              | Final version (in progress)                              |
| `requirements.txt` | Python dependencies shared by all versions               |
| report (PDF)       | Project report (to be added)                             |

Each version folder is self-contained and has its own `README.md`.

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running a version

```bash
cd v0
python main.py
```
