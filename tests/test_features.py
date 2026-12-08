"""Unit tests for feature engineering and preprocessing."""

import numpy as np
import pandas as pd

from airbnb_pricing.features.engineering import (
    SF_DOWNTOWN_LAT,
    SF_DOWNTOWN_LON,
    build_preprocessor,
    engineer_features,
    extract_amenity_features,
    get_feature_columns,
    haversine_km,
)


def test_haversine_zero_distance():
    dist = haversine_km(np.array([SF_DOWNTOWN_LAT]), np.array([SF_DOWNTOWN_LON]), SF_DOWNTOWN_LAT, SF_DOWNTOWN_LON)
    assert np.isclose(dist[0], 0.0, atol=1e-6)


def test_extract_amenity_features():
    s = pd.Series(['["Wifi", "Kitchen", "Hot tub", "Free parking on premises"]', "[]"])
    res = extract_amenity_features(s)
    assert res["amenities_count"].tolist() == [4.0, 0.0]
    assert res["has_kitchen"].tolist() == [1.0, 0.0]
    assert res["has_hot_tub"].tolist() == [1.0, 0.0]
    assert res["has_parking"].tolist() == [1.0, 0.0]
    assert res["has_pool"].tolist() == [0.0, 0.0]


def test_engineer_features_and_preprocessor():
    df = pd.DataFrame(
        {
            "price": [150.0, 200.0, 90.0],
            "latitude": [37.78, 37.79, 37.75],
            "longitude": [-122.41, -122.42, -122.44],
            "amenities": ['["Wifi", "Kitchen"]', '["Pool", "Gym"]', '["Washer"]'],
            "host_since": ["2018-01-01", "2020-06-15", "2015-03-10"],
            "host_verifications": ["['email', 'phone']", "['phone']", "[]"],
            "number_of_reviews": [12, 0, 5],
            "review_scores_rating": [4.9, np.nan, 4.5],
            "accommodates": [2, 4, 1],
            "neighbourhood_cleansed": ["Mission", "Pacific Heights", "Mission"],
            "room_type": ["Entire home/apt", "Entire home/apt", "Private room"],
        }
    )
    feat = engineer_features(df)
    assert np.isclose(feat["log_price"].iloc[0], np.log1p(150.0))
    assert feat["has_reviews"].tolist() == [1.0, 0.0, 1.0]
    assert feat["host_verifications_count"].tolist() == [2.0, 1.0, 0.0]

    num_cols, cat_cols = get_feature_columns(feat)
    pre = build_preprocessor(num_cols, cat_cols)
    transformed = pre.fit_transform(feat[num_cols + cat_cols])
    assert transformed.shape[0] == 3
    assert not np.isnan(transformed).any()
