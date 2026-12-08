"""Unit tests for K-Means host segmentation."""

import numpy as np
import pandas as pd

from airbnb_pricing.models.clustering import run_host_clustering


def test_run_host_clustering_smoke(tmp_path):
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame(
        {
            "price": np.concatenate([rng.normal(80, 10, 30), rng.normal(350, 30, 30)]),
            "log_price": np.log1p(np.concatenate([rng.normal(80, 10, 30), rng.normal(350, 30, 30)])),
            "accommodates": np.concatenate([rng.integers(1, 3, 30), rng.integers(4, 8, 30)]).astype(float),
            "bedrooms": np.concatenate([np.ones(30), np.full(30, 3.0)]),
            "bathrooms_num": np.concatenate([np.ones(30), np.full(30, 2.5)]),
            "minimum_nights": rng.integers(1, 30, n).astype(float),
            "host_listings_count": rng.integers(1, 5, n).astype(float),
            "amenities_count": rng.integers(10, 40, n).astype(float),
            "dist_to_downtown_km": rng.uniform(0.5, 8.0, n),
            "availability_365": rng.integers(0, 365, n).astype(float),
        }
    )

    best_k, best_sil, summary = run_host_clustering(
        df, k_range=range(2, 5), reports_dir=tmp_path / "reports"
    )
    assert best_k in (2, 3, 4)
    assert best_sil > 0.1
    assert len(summary) == best_k
    assert (tmp_path / "reports" / "cluster_profiles.csv").exists()
