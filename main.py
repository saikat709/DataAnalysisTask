import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from tabulate import tabulate

from algorithms import ALGORITHMS
from download_datasets import DATASETS_DIR, download_all_datasets


def load_dataset(entry: dict) -> tuple[np.ndarray, np.ndarray]:
    """Load feature matrix X and target vector y from a local CSV file."""
    df = pd.read_csv(DATASETS_DIR / entry["file"])
    y = df["__target__"].to_numpy(dtype=float)
    X = df.drop(columns=["__target__"]).to_numpy(dtype=float)
    return X, y


def evaluate_all(test_size: float = 0.2, random_state: int = 42) -> dict[str, pd.DataFrame]:
    """Run every registered algorithm across all 10 datasets and return metric tables."""
    manifest = download_all_datasets(force=False)

    dataset_names = [entry["short_name"] for entry in manifest]
    algo_names = [algo.name for algo in ALGORITHMS]

    rmse_table = pd.DataFrame(index=algo_names, columns=dataset_names, dtype=float)
    r2_table = pd.DataFrame(index=algo_names, columns=dataset_names, dtype=float)
    mae_table = pd.DataFrame(index=algo_names, columns=dataset_names, dtype=float)

    for entry in manifest:
        ds_name = entry["short_name"]
        X, y = load_dataset(entry)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        for algo in ALGORITHMS:
            y_pred = algo.fit_predict(X_train, y_train, X_test)
            rmse_table.loc[algo.name, ds_name] = root_mean_squared_error(y_test, y_pred)
            r2_table.loc[algo.name, ds_name] = r2_score(y_test, y_pred)
            mae_table.loc[algo.name, ds_name] = mean_absolute_error(y_test, y_pred)

    return {"rmse": rmse_table, "r2": r2_table, "mae": mae_table}


def print_metric_table(title: str, df: pd.DataFrame, floatfmt: str = ".4f") -> None:
    """Pretty-print a DataFrame where rows are algorithms and columns are datasets."""
    print(f"\n=== {title} (Rows: Algorithms | Columns: Datasets) ===")
    formatted = df.map(lambda v: f"{v:{floatfmt}}")
    print(
        tabulate(
            formatted,
            headers="keys",
            tablefmt="grid",
            showindex=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run regression algorithms across 10 numeric UCI datasets."
    )
    parser.add_argument(
        "--metric",
        choices=["rmse", "r2", "mae", "all"],
        default="all",
        help="Metric table to display (default: all -> RMSE and R2, or specify one).",
    )
    parser.add_argument(
        "--redownload",
        action="store_true",
        help="Force re-download of all 10 UCI datasets before running.",
    )
    args = parser.parse_args()

    if args.redownload:
        download_all_datasets(force=True)

    results = evaluate_all()

    if args.metric == "all":
        print_metric_table("RMSE (lower is better)", results["rmse"])
        print_metric_table("R2 Score (higher is better)", results["r2"])
    elif args.metric == "rmse":
        print_metric_table("RMSE (lower is better)", results["rmse"])
    elif args.metric == "r2":
        print_metric_table("R2 Score (higher is better)", results["r2"])
    elif args.metric == "mae":
        print_metric_table("MAE (lower is better)", results["mae"])


if __name__ == "__main__":
    main()
