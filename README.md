# Airbnb Price Prediction & Host Segmentation

A modular, production-structured machine learning codebase for predicting San Francisco Airbnb nightly prices and segmenting listings/hosts, inspired by and significantly improved upon [qian-lucy-wu/Airbnb-Price-Prediction](https://github.com/qian-lucy-wu/Airbnb-Price-Prediction.git).

## Key Improvements Over the Reference Repository

1. **Modular Python Package (`src/airbnb_pricing/`)**: Refactored from a single 264-cell Jupyter notebook into clean modules (`data`, `features`, `eda`, `models`, `cli`) with unit tests (`pytest`).
2. **Leakage-Free Preprocessing**:
   - Deduplicated listings by `id` (removing 992 duplicate rows present in the raw 6,789-row CSV).
   - Replaced global `StandardScaler` fitting before `train_test_split` with `sklearn.pipeline.Pipeline` + `ColumnTransformer` fit strictly on training folds.
3. **Richer Feature Engineering**:
   - Parsed `bathrooms_text` into numeric `bathrooms_num` and `is_shared_bath`.
   - Parsed JSON `amenities` lists into exact `amenities_count` plus 11 high-signal amenity flags (`has_pool`, `has_hot_tub`, `has_ac`, `has_elevator`, `has_gym`, `has_kitchen`, `has_washer`, `has_parking`, `has_waterfront`, `has_patio_balcony`, `has_self_checkin`).
   - Added Haversine geospatial distances to Downtown San Francisco and Fisherman's Wharf.
   - Retained and aggregated `review_scores_*` into `review_scores_mean` + `has_reviews`, plus `host_tenure_days` and `host_verifications_count`.
4. **Stronger Models & Dual-Space Evaluation**:
   - Added `HistGradientBoostingRegressor` and `Ridge` alongside `LinearRegression`, `LassoCV`, `DecisionTree`, and `RandomForest`.
   - Evaluated metrics in both `log1p(price)` space and original USD space (`RMSE ($)`, `MAE ($)`, `MAPE`).
5. **Actionable K-Means Host Segmentation**:
   - Excluded `id` from clustering features, tuned `k` via Silhouette score, and added 2D PCA visualization.

## Benchmark Results (San Francisco Inside Airbnb, n=5,765)

| Model | CV R² (mean ± std) | Test R² (log) | Test RMSE (log) | Test MAE ($USD) |
| :--- | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | **0.7681 ± 0.0192** | **0.7853** | **0.3225** | **$53.28** |
| RandomForest | 0.7372 ± 0.0155 | 0.7657 | 0.3369 | $54.28 |
| DecisionTree (CART) | 0.5974 ± 0.0130 | 0.6435 | 0.4155 | $68.64 |
| LinearRegression | 0.5673 ± 0.0644 | 0.6414 | 0.4168 | $71.21 |
| LassoCV | 0.5699 ± 0.0620 | 0.6396 | 0.4178 | $71.55 |
| Ridge | 0.5580 ± 0.0848 | 0.6367 | 0.4195 | $71.91 |

*(Reference notebook's best model, Random Forest, achieved R² = 0.6443 and RMSE = 0.44 in log space.)*

## Host & Listing Segments (K-Means, k=3, Silhouette=0.3164)

- **Cluster 0 (4,213 listings)** — *Standard / Compact Stays*: ~$150/night, ~2.4 guests, 1.1 bedrooms.
- **Cluster 1 (1,295 listings)** — *Large / Premium Homes*: ~$412/night, ~5.6 guests, 2.6 bedrooms, ~39 amenities.
- **Cluster 2 (257 listings)** — *Long-Term / Mega-Host Downtown Units*: ~$180/night, ~193 minimum nights, ~2,396 host listings, ~1.7 km from downtown.

## Project Structure

```text
airbnb-price-prediction/
├── data/
│   ├── README.md
│   └── raw/listings.csv
├── models/
│   └── best_model.joblib
├── reports/
│   ├── cluster_profiles.csv
│   ├── eda_summary.json
│   ├── model_comparison.csv
│   ├── top_feature_importances.csv
│   └── figures/
├── src/airbnb_pricing/
│   ├── cli.py
│   ├── data/{loader.py, cleaner.py}
│   ├── eda/analyze.py
│   ├── features/engineering.py
│   └── models/{train.py, evaluate.py, clustering.py}
├── tests/
└── pyproject.toml
```

## Quickstart

```bash
# Activate virtual environment
source .venv/bin/activate

# Run full pipeline (EDA + Model Training + Clustering)
airbnb-pricing run-all

# Predict nightly price for a listing
airbnb-pricing predict \
  --accommodates 4 \
  --bedrooms 2 \
  --bathrooms 1.5 \
  --room-type "Entire home/apt" \
  --neighbourhood "Mission"

# Run unit tests
pytest -v
```
