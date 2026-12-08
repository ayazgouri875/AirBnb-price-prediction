"""Unit tests for model evaluation and training pipeline."""

import numpy as np
import pandas as pd

from airbnb_pricing.models.evaluate import evaluate_predictions
from airbnb_pricing.models.train import train_and_compare


def test_evaluate_predictions_perfect():
    y_true = np.log1p(np.array([100.0, 200.0, 300.0]))
    metrics = evaluate_predictions(y_true, y_true)
    assert metrics["r2_log"] == 1.0
    assert metrics["rmse_log"] == 0.0
    assert metrics["rmse_usd"] == 0.0
    assert metrics["mape_usd"] == 0.0


def test_train_and_compare_smoke(tmp_path):
    rng = np.random.default_rng(42)
    n = 80
    accommodates = rng.integers(1, 7, size=n)
    bedrooms = np.maximum(1, accommodates // 2)
    price = 60.0 + 45.0 * accommodates + rng.normal(0, 10, size=n)
    df = pd.DataFrame(
        {
            "accommodates": accommodates.astype(float),
            "bedrooms": bedrooms.astype(float),
            "beds": accommodates.astype(float),
            "amenities_count": rng.integers(5, 30, size=n).astype(float),
            "neighbourhood_cleansed": rng.choice(["Mission", "Nob Hill"], size=n),
            "room_type": rng.choice(["Entire home/apt", "Private room"], size=n),
            "log_price": np.log1p(price),
        }
    )

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    results_df, best_pipe = train_and_compare(
        df,
        cv_folds=3,
        models_dir=models_dir,
        reports_dir=reports_dir,
    )

    assert len(results_df) == 6
    assert (models_dir / "best_model.joblib").exists()
    assert (reports_dir / "model_comparison.csv").exists()
    assert best_pipe.predict(df.drop(columns=["log_price"]).head(3)).shape == (3,)
