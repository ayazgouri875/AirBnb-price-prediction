"""Data cleaning and type normalization for Inside Airbnb listings."""

import re
import numpy as np
import pandas as pd

EMPTY_COLUMNS = [
    "neighbourhood_group_cleansed",
    "bathrooms",
    "calendar_updated",
]

BOOLEAN_COLUMNS = [
    "host_is_superhost",
    "host_has_profile_pic",
    "host_identity_verified",
    "has_availability",
    "instant_bookable",
]

PERCENT_COLUMNS = [
    "host_response_rate",
    "host_acceptance_rate",
]

_BATH_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def parse_price(series: pd.Series) -> pd.Series:
    """Parse currency strings like '$1,250.00 ' into floats."""
    cleaned = (
        series.astype(str)
        .str.replace(r"[\$,\s]", "", regex=True)
        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def parse_percentage(series: pd.Series) -> pd.Series:
    """Parse percentage strings like '98%' into floats in [0, 100]."""
    cleaned = (
        series.astype(str)
        .str.replace("%", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def parse_boolean(series: pd.Series) -> pd.Series:
    """Convert Inside Airbnb 't'/'f' flags into 1.0/0.0 floats (preserving NaN)."""
    mapping = {"t": 1.0, "f": 0.0, True: 1.0, False: 0.0, 1: 1.0, 0: 0.0}
    return series.map(mapping).astype("float64")


def parse_bathrooms(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Extract numeric bathroom count and shared-bath indicator from ``bathrooms_text``.

    Handles values such as '1 bath', '2.5 baths', 'Half-bath', and 'Shared half-bath'.
    """
    text = series.fillna("").astype(str).str.lower()
    is_shared = text.str.contains("shared", regex=False).astype("float64")

    def _extract_count(val: str) -> float:
        if not val or val == "nan":
            return np.nan
        if "half" in val:
            return 0.5
        match = _BATH_NUM_RE.search(val)
        return float(match.group(1)) if match else np.nan

    counts = text.map(_extract_count).astype("float64")
    return counts, is_shared


def clean_listings(
    df: pd.DataFrame,
    min_price: float = 10.0,
    max_price_quantile: float = 0.995,
) -> pd.DataFrame:
    """Clean raw listings data and normalize core numeric/boolean fields.

    Args:
        df: Raw listings DataFrame.
        min_price: Minimum valid nightly price in USD.
        max_price_quantile: Upper quantile threshold to trim extreme price outliers.
            Set to 1.0 to disable upper quantile filtering.

    Returns:
        Cleaned copy of the DataFrame.
    """
    cleaned = df.copy()

    # Drop columns that are 100% null in the SF snapshot
    cols_to_drop = [c for c in EMPTY_COLUMNS if c in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    if "id" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["id"])

    # Parse target price and filter invalid / extreme outliers
    cleaned["price"] = parse_price(cleaned["price"])
    cleaned = cleaned[cleaned["price"].notna() & (cleaned["price"] >= min_price)].copy()

    if 0 < max_price_quantile < 1.0 and len(cleaned) > 0:
        upper_cap = cleaned["price"].quantile(max_price_quantile)
        cleaned = cleaned[cleaned["price"] <= upper_cap].copy()

    # Normalize percentages and booleans
    for col in PERCENT_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = parse_percentage(cleaned[col])

    for col in BOOLEAN_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = parse_boolean(cleaned[col])

    # Parse bathrooms_text into numeric bathrooms + shared indicator
    if "bathrooms_text" in cleaned.columns:
        bath_count, is_shared_bath = parse_bathrooms(cleaned["bathrooms_text"])
        cleaned["bathrooms_num"] = bath_count
        cleaned["is_shared_bath"] = is_shared_bath

    return cleaned.reset_index(drop=True)
