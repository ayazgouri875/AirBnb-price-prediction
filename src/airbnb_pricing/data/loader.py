"""Data loading utilities for Inside Airbnb listings."""

from pathlib import Path
import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[3] / "data" / "raw" / "listings.csv"


def load_listings(path: str | Path | None = None) -> pd.DataFrame:
    """Load raw Inside Airbnb listings CSV into a DataFrame.

    Args:
        path: Optional path to the CSV file. Defaults to ``data/raw/listings.csv``.

    Returns:
        Raw listings DataFrame.

    Raises:
        FileNotFoundError: If the target CSV does not exist.
    """
    csv_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Listings dataset not found at: {csv_path}")
    return pd.read_csv(csv_path, low_memory=False)
