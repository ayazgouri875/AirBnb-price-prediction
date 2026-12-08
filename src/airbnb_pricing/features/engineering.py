"""Feature engineering and leakage-free preprocessing for Airbnb price prediction."""

import json
import math
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# San Francisco landmark coordinates
SF_DOWNTOWN_LAT, SF_DOWNTOWN_LON = 37.7879, -122.4075
SF_WHARF_LAT, SF_WHARF_LON = 37.8080, -122.4177
SNAPSHOT_DATE = pd.Timestamp("2022-12-04")

AMENITY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "has_pool": ("pool",),
    "has_hot_tub": ("hot tub", "jacuzzi"),
    "has_ac": ("air conditioning", "central air"),
    "has_elevator": ("elevator",),
    "has_gym": ("gym", "fitness"),
    "has_kitchen": ("kitchen",),
    "has_washer": ("washer",),
    "has_parking": ("parking", "garage"),
    "has_waterfront": ("waterfront", "ocean view", "bay view"),
    "has_patio_balcony": ("patio", "balcony"),
    "has_self_checkin": ("self check-in", "keypad", "lockbox"),
}

REVIEW_SCORE_COLUMNS = [
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value",
]

NUMERIC_FEATURES = [
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms_num",
    "is_shared_bath",
    "minimum_nights",
    "maximum_nights",
    "availability_30",
    "availability_60",
    "availability_90",
    "availability_365",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "reviews_per_month",
    "review_scores_mean",
    "has_reviews",
    "host_listings_count",
    "host_total_listings_count",
    "host_response_rate",
    "host_acceptance_rate",
    "host_is_superhost",
    "host_identity_verified",
    "host_tenure_days",
    "host_verifications_count",
    "instant_bookable",
    "has_availability",
    "amenities_count",
    "dist_to_downtown_km",
    "dist_to_wharf_km",
    "latitude",
    "longitude",
    *AMENITY_KEYWORDS.keys(),
]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "room_type",
    "property_type",
    "host_response_time",
]


def haversine_km(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: float,
    lon2: float,
) -> np.ndarray:
    """Compute great-circle distance in kilometers between coordinates and a fixed point."""
    r_earth = 6371.0
    lat1_rad = np.radians(np.asarray(lat1, dtype=float))
    lon1_rad = np.radians(np.asarray(lon1, dtype=float))
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * math.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _parse_list_field(raw_val: object) -> list[str]:
    """Parse JSON-encoded or Python-list-like string fields safely."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return []
    text = str(raw_val).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(x).lower() for x in parsed]
    except (json.JSONDecodeError, TypeError):
        pass
    # Fallback for single-quoted list strings
    cleaned = text.strip("[]")
    if not cleaned:
        return []
    return [item.strip(" '\"\t").lower() for item in cleaned.split(",") if item.strip()]


def extract_amenity_features(series: pd.Series) -> pd.DataFrame:
    """Extract ``amenities_count`` and binary flags for high-signal amenities."""
    parsed_lists = series.map(_parse_list_field)
    data: dict[str, list[float]] = {"amenities_count": [float(len(items)) for items in parsed_lists]}
    joined = [" | ".join(items) for items in parsed_lists]

    for feat_name, keywords in AMENITY_KEYWORDS.items():
        data[feat_name] = [
            1.0 if any(kw in text for kw in keywords) else 0.0
            for text in joined
        ]
    return pd.DataFrame(data, index=series.index)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered geospatial, amenity, host, and review features.

    Does not fit any stateful scalers or encoders so it is safe to apply before
    train/test splitting without data leakage.
    """
    feat = df.copy()

    # Geospatial distances
    if {"latitude", "longitude"}.issubset(feat.columns):
        feat["dist_to_downtown_km"] = haversine_km(
            feat["latitude"], feat["longitude"], SF_DOWNTOWN_LAT, SF_DOWNTOWN_LON
        )
        feat["dist_to_wharf_km"] = haversine_km(
            feat["latitude"], feat["longitude"], SF_WHARF_LAT, SF_WHARF_LON
        )

    # Amenities
    if "amenities" in feat.columns:
        amenity_df = extract_amenity_features(feat["amenities"])
        for col in amenity_df.columns:
            feat[col] = amenity_df[col]

    # Host tenure in days
    if "host_since" in feat.columns:
        host_dates = pd.to_datetime(feat["host_since"], errors="coerce")
        feat["host_tenure_days"] = (SNAPSHOT_DATE - host_dates).dt.days.clip(lower=0).astype("float64")

    # Host verifications count
    if "host_verifications" in feat.columns:
        feat["host_verifications_count"] = feat["host_verifications"].map(
            lambda v: float(len(_parse_list_field(v)))
        )

    # Review summary features
    if "number_of_reviews" in feat.columns:
        feat["has_reviews"] = (feat["number_of_reviews"].fillna(0) > 0).astype("float64")

    available_review_cols = [c for c in REVIEW_SCORE_COLUMNS if c in feat.columns]
    if available_review_cols:
        feat["review_scores_mean"] = feat[available_review_cols].mean(axis=1)

    # Log-transformed target
    if "price" in feat.columns:
        feat["log_price"] = np.log1p(feat["price"])

    return feat


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return available numeric and categorical feature names present in ``df``."""
    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    return num_cols, cat_cols


def build_preprocessor(
    numeric_features: Iterable[str],
    categorical_features: Iterable[str],
) -> ColumnTransformer:
    """Build a leakage-free scikit-learn ColumnTransformer."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=15,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, list(numeric_features)),
            ("cat", categorical_pipe, list(categorical_features)),
        ],
        remainder="drop",
    )
