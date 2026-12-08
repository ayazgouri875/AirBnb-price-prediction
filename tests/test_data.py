"""Unit tests for data loading and cleaning."""

import numpy as np
import pandas as pd
import pytest

from airbnb_pricing.data.cleaner import (
    clean_listings,
    parse_bathrooms,
    parse_boolean,
    parse_percentage,
    parse_price,
)


def test_parse_price():
    s = pd.Series(["$55.00 ", "$1,250.00", "invalid", None])
    res = parse_price(s)
    assert res.iloc[0] == 55.0
    assert res.iloc[1] == 1250.0
    assert np.isnan(res.iloc[2])
    assert np.isnan(res.iloc[3])


def test_parse_percentage():
    s = pd.Series(["100%", " 89% ", None])
    res = parse_percentage(s)
    assert res.iloc[0] == 100.0
    assert res.iloc[1] == 89.0
    assert np.isnan(res.iloc[2])


def test_parse_boolean():
    s = pd.Series(["t", "f", None])
    res = parse_boolean(s)
    assert res.iloc[0] == 1.0
    assert res.iloc[1] == 0.0
    assert np.isnan(res.iloc[2])


def test_parse_bathrooms():
    s = pd.Series(["1 bath", "2.5 baths", "Half-bath", "Shared half-bath", None])
    counts, shared = parse_bathrooms(s)
    assert counts.tolist()[:4] == [1.0, 2.5, 0.5, 0.5]
    assert np.isnan(counts.iloc[4])
    assert shared.tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]


def test_clean_listings_filters_and_normalizes():
    raw = pd.DataFrame(
        {
            "id": [1, 1, 2, 3],
            "price": ["$100.00", "$100.00", "$0.00", "$250.00"],
            "bathrooms_text": ["1 bath", "1 bath", "1 bath", "2 baths"],
            "host_response_rate": ["95%", "95%", "100%", None],
            "host_is_superhost": ["t", "t", "f", "f"],
            "bathrooms": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    cleaned = clean_listings(raw, min_price=10.0, max_price_quantile=1.0)
    assert len(cleaned) == 2
    assert cleaned["id"].tolist() == [1, 3]
    assert "bathrooms" not in cleaned.columns
    assert cleaned["bathrooms_num"].tolist() == [1.0, 2.0]
    assert cleaned["host_is_superhost"].tolist() == [1.0, 0.0]
