# HANDOFF — RiskPaths (Monte Carlo Portfolio Risk Simulator)

Status date: 2026-12-09. This is the **starting point** of the project: the first runnable piece of V0, not V0 itself.

## 1. The assignment (course brief, summarised)

Intro to Python, M1. Team of 3. Final upload: `GROUP-#.zip` to Edunao by **Dec 19, 2026**.

Hard constraints:

- The application is not a Jupyter Notebook; code split across **≥ 3 Python files**.
- **Three runnable stages** `v0/`, `v1/`, `v2/`, each with a short `README.md`. V2 ≥ 150 lines of Python (comments excluded).
- Each stage builds on the previous one **mainly by adding code**, not rewriting.
- PEP 8, clear naming, **docstrings on every public module, class and function**, meaningful comments, `logging`, `argparse` and a config file where relevant.
- Top-level `README.md`, `requirements.txt`, and a **10–15 page PDF report with no code listings** (structure: Introduction, Informal specifications, Development plan, Design & implementation, User guide, Evaluation & discussion, Conclusion).

Grading: Problem analysis & modeling /4, Software design & structure /4, Implementation & functionality /8, Report quality /4.

## 2. Chosen topic: Option D — RiskPaths

Full plan in `Python Project — Options & Plans.md` (planning note kept locally, Option D section).

The user defines a portfolio (assets, weights, initial value) and a horizon. The tool estimates drift, volatility and correlations from historical price CSVs, simulates thousands of future price paths, and reports the distribution of final values, VaR, CVaR (Expected Shortfall), probability of loss and of hitting a target, plus a fan chart, a histogram with VaR marked, and a model comparison.

Correctness is provable: simulated means/variances vs. analytical GBM moments, VaR vs. the closed-form normal result.

## 3. Course-only rule

Use only what the course slides cover (`C:\Users\Bugra\Desktop\M1\Intro to Python\Courses\Python-1.pdf` … `Python-8.pdf`):

| Slides | Topics usable in this project |
| --- | --- |
| 1–2 | Types, branching, loops, functions, f-strings |
| 2 | Tuples, lists, dicts, sets |
| 3 | Files (`with open`), `os` / `pathlib`, modules, `json`, `pickle`, exceptions (`try/except`, `raise`) |
| 4 | Advanced functions, mutability, `copy` |
| 5 | OOP: classes, inheritance, `super()`, `__str__`, `@dataclass`; abstract base classes are taught as a parent whose methods `raise NotImplementedError` (not the `abc` module) |
| 6 | NumPy arrays and `np.random`, pandas (`read_csv`, `dropna`, `describe`, `loc/iloc`), matplotlib (`plt.subplots`, `plt.show`) |
| 7 | Pythonic code, efficiency / timing (`time`), `logging`, `argparse` |
| 8 | Flask (web) — not planned for this project |

## 4. What exists now

| File | Content |
| --- | --- |
| `data_loader.py` | `DataLoader`: reads a price CSV with pandas (`Date` index, `Close` column), computes daily log-returns, estimates annualised drift `mu` and volatility `sigma` (252 trading days). Raises `KeyError` if the price column is missing. |
| `simulator.py` | `Simulator`: simulates single-asset GBM paths step by step (loop over time steps, NumPy over paths), seeded with `np.random.seed`. Returns an array of shape `(n_paths, n_steps + 1)`. |
| `main.py` | Hard-coded run: loads `data/sample_prices.csv`, estimates parameters, simulates 1000 paths over 1 year, prints the mean final price and the 5th percentile. |
| `data/sample_prices.csv` | **Synthetic** daily close prices (783 business days, 2023-01-02 → 2025-12-31), generated from a random walk with a fixed seed. Not real market data; replace or complement with real CSVs later. |
| `requirements.txt` | `numpy`, `pandas` |
| `.gitignore` | Python caches, virtual envs, editor folders |

Run (from anywhere; the data path is resolved relative to `main.py`):

```text
python main.py
```

Current output:

```text
Loaded 783 prices from ...\data\sample_prices.csv
Estimated drift: -0.1743, volatility: 0.1796
Start price: 55.40
Mean final price after 1 year: 46.56
5th percentile of final price: 34.12
```

Sanity check already passes: analytical GBM mean `S0 * exp(mu * T)` = 55.40 × e^(−0.1743) ≈ 46.53 vs. simulated 46.56.

On this machine the interpreter with numpy/pandas is `C:\Users\Bugra\anaconda3\python.exe` (the Windows Store `python` alias has no packages).

## 5. Deliberately missing (known gaps at this stage)

- **No docstrings or comments yet.** Required before submission (every public module, class, function).
- No `README.md` (top-level or per stage).
- No `RiskMetrics` module: the 5th percentile is computed inline in `main.py`.
- No config file, no `argparse`, no `logging` — `main.py` uses `print` and constants.
- No input validation beyond the missing-column check (empty file, non-positive prices, too few rows).
- No tests, no plots.

## 6. Next steps

Plan from the options note; owners A = data and parameter estimation, B = models and simulator, C = metrics, visualization, CLI and testing.

**Finish V0 (tag `v0`)**

1. Add `risk_metrics.py` with a basic percentile-based VaR on final values; move the inline percentile out of `main.py`.
2. Add docstrings everywhere and a `README.md` with run instructions.
3. Tag `v0`.

**V1 — add, don't rewrite**

1. `models.py`: `PriceModel` parent class whose `simulate()` raises `NotImplementedError`; `GBMModel` subclass. `Simulator` delegates to a model instead of hard-coding GBM.
2. `portfolio.py`: `Portfolio` with an asset → weight dict; aggregates asset paths into portfolio values.
3. Multi-asset: `DataLoader` loads several CSVs; covariance of log-returns; correlated shocks via Cholesky (`np.linalg.cholesky`).
4. `RiskMetrics`: VaR, CVaR, probability of loss, probability of hitting a target, summary stats.
5. Vectorise the time loop (`np.cumsum` of log increments) and time both versions with `time` for the report.

**V2 — polish and robustness**

1. `BootstrapModel` (historical resampling) as a second `PriceModel` subclass; compare to GBM.
2. `cli.py` with `argparse` + a JSON config (`config.json`: assets, weights, horizon, n_paths, seed, confidence levels).
3. `logging` instead of `print`; custom exceptions for bad inputs.
4. `plotter.py` (matplotlib): fan chart, histogram with VaR line, model comparison.
5. `tests/` with `unittest`: GBM mean/variance vs. formulas, normal VaR vs. closed form, same seed → same result, validation errors.

**Packaging (last week)**

- Freeze code by Dec 12; export tags into folders: `mkdir v0 && git archive v0 | tar -x -C v0` (same for v1, v2).
- Final layout: `README.md`, `requirements.txt`, `report.pdf`, `data/`, `v0/`, `v1/`, `v2/` (+ `tests/` in v2).
- Test each version in a fresh virtual environment with `pip install -r requirements.txt`.

## 7. Conventions

- PEP 8, snake_case functions and modules, CapWords classes.
- Keep V0 public names stable (`DataLoader.load`, `DataLoader.estimate_parameters`, `Simulator.simulate_gbm`) so later stages add code instead of renaming.
- Fixed seeds for every reported number, so results are reproducible.
