import json
from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"

# 10 numeric regression datasets from the UCI Machine Learning Repository.
DATASET_SPECS = [
    {"uci_id": 9, "slug": "auto_mpg", "short_name": "AutoMPG", "target_col": "mpg"},
    {"uci_id": 165, "slug": "concrete_strength", "short_name": "Concrete", "target_col": "Concrete compressive strength"},
    {"uci_id": 186, "slug": "wine_quality", "short_name": "WineQuality", "target_col": "quality"},
    {"uci_id": 189, "slug": "parkinsons_telemonitoring", "short_name": "Parkinsons", "target_col": "total_UPDRS"},
    {"uci_id": 242, "slug": "energy_efficiency", "short_name": "EnergyEff", "target_col": "Y1"},
    {"uci_id": 291, "slug": "airfoil_self_noise", "short_name": "Airfoil", "target_col": "scaled-sound-pressure"},
    {"uci_id": 294, "slug": "power_plant", "short_name": "PowerPlant", "target_col": "PE"},
    {"uci_id": 477, "slug": "real_estate", "short_name": "RealEstate", "target_col": "Y house price of unit area"},
    {"uci_id": 374, "slug": "appliances_energy", "short_name": "Appliances", "target_col": "Appliances"},
    {"uci_id": 1, "slug": "abalone", "short_name": "Abalone", "target_col": "Rings"},
]


def download_all_datasets(force: bool = False) -> list[dict]:
    """Download the 10 numeric UCI datasets as local CSVs and write manifest.json."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DATASETS_DIR / "manifest.json"

    if manifest_path.exists() and not force:
        with manifest_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if len(existing) == len(DATASET_SPECS) and all(
            (DATASETS_DIR / item["file"]).exists() for item in existing
        ):
            return existing

    manifest: list[dict] = []
    for spec in DATASET_SPECS:
        uci_id = spec["uci_id"]
        print(f"Downloading UCI ID {uci_id} ({spec['short_name']})...")
        ds = fetch_ucirepo(id=uci_id)

        X = ds.data.features.copy()
        y_df = ds.data.targets.copy()

        # Keep only numeric feature columns so every dataset is strictly numeric.
        numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        X = X[numeric_cols]

        target_col = spec["target_col"]
        if target_col not in y_df.columns:
            target_col = y_df.columns[0]

        df = X.copy()
        df["__target__"] = pd.to_numeric(y_df[target_col], errors="coerce")
        df = df.dropna().reset_index(drop=True)

        csv_name = f"{spec['slug']}.csv"
        csv_path = DATASETS_DIR / csv_name
        df.to_csv(csv_path, index=False)

        entry = {
            "uci_id": uci_id,
            "name": ds.metadata.name,
            "short_name": spec["short_name"],
            "slug": spec["slug"],
            "file": csv_name,
            "target_col": target_col,
            "num_samples": int(len(df)),
            "num_features": int(len(numeric_cols)),
            "repository_url": ds.metadata.repository_url,
        }
        manifest.append(entry)
        print(
            f"  Saved {csv_name}: {entry['num_samples']} rows, "
            f"{entry['num_features']} numeric features (target={target_col})"
        )

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    download_all_datasets(force=True)
