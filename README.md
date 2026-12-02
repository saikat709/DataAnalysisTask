# UCI Numeric Regression Benchmark

Modular Python benchmark that downloads 10 numeric regression datasets from the UCI Machine Learning Repository and evaluates regression algorithms across all datasets, printing comparison tables (rows = algorithms, columns = datasets).

## Project Structure

- `download_datasets.py` — Downloads 10 numeric UCI regression datasets into `datasets/` and records metadata in `datasets/manifest.json`.
- `datasets/` — Local CSV cache of the 10 numeric datasets.
- `algorithms/` — One file per regression algorithm:
  - `base.py` — `BaseRegressor` abstract base class.
  - `ols.py` — Ordinary Least Squares (`OLSRegression`).
  - `lasso.py` — Lasso (`LassoRegression`).
  - `ridge.py` — Ridge (`RidgeRegression`).
- `main.py` — Evaluates all registered algorithms on all 10 datasets (80/20 train/test split, standardized features) and prints the comparison tables.

## Usage

```bash
.venv/bin/python main.py
```

Options:
- `--metric {rmse,r2,mae,all}` — Choose which metric table(s) to display (default: `all`, which prints RMSE and R²).
- `--redownload` — Force re-download of all 10 UCI datasets.

## Adding a New Algorithm

1. Create a new file in `algorithms/`, e.g., `algorithms/elastic_net.py`, subclassing `BaseRegressor` and implementing `fit_predict(X_train, y_train, X_test)`.
2. Import and append an instance of your new class to `ALGORITHMS` in `algorithms/__init__.py`.
3. Re-run `.venv/bin/python main.py`.
