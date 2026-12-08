"""Model training, cross-validation, comparison, and artifact persistence."""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, Ridge
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from airbnb_pricing.features.engineering import build_preprocessor, get_feature_columns
from airbnb_pricing.models.evaluate import evaluate_predictions

DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
DEFAULT_REPORTS_DIR = Path(__file__).resolve().parents[3] / "reports"


def get_candidate_models(random_state: int = 42) -> dict[str, object]:
    """Return dictionary of candidate regression estimators."""
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=10.0),
        "LassoCV": LassoCV(cv=5, random_state=random_state, max_iter=5000),
        "DecisionTree": DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=10, random_state=random_state
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            random_state=random_state,
        ),
    }


def train_and_compare(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
    models_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, Pipeline]:
    """Train candidate models on ``log_price``, evaluate, and save the best pipeline."""
    m_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    r_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    f_dir = r_dir / "figures"
    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    num_cols, cat_cols = get_feature_columns(df)
    feature_cols = num_cols + cat_cols

    X = df[feature_cols]
    y = df["log_price"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    candidates = get_candidate_models(random_state=random_state)
    results: list[dict] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        preprocessor = build_preprocessor(num_cols, cat_cols)
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv_folds, scoring="r2", n_jobs=-1)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        metrics = evaluate_predictions(y_test, y_pred)
        results.append(
            {
                "model": name,
                "cv_r2_mean": round(float(np.mean(cv_r2)), 4),
                "cv_r2_std": round(float(np.std(cv_r2)), 4),
                **metrics,
            }
        )
        fitted_pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values(by="r2_log", ascending=False).reset_index(drop=True)
    results_df.to_csv(r_dir / "model_comparison.csv", index=False)

    best_name = str(results_df.iloc[0]["model"])
    best_pipeline = fitted_pipelines[best_name]

    # Save best model artifact + metadata
    artifact = {
        "model_name": best_name,
        "pipeline": best_pipeline,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "feature_columns": feature_cols,
    }
    joblib.dump(artifact, m_dir / "best_model.joblib")

    # Save feature importances if RandomForest or DecisionTree is available
    rf_pipe = fitted_pipelines.get("RandomForest")
    if rf_pipe is not None:
        feat_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
        importances = rf_pipe.named_steps["model"].feature_importances_
        imp_df = (
            pd.DataFrame({"feature": feat_names, "importance": importances})
            .sort_values(by="importance", ascending=False)
            .reset_index(drop=True)
        )
        imp_df.head(25).to_csv(r_dir / "top_feature_importances.csv", index=False)

    # Plot model comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(results_df["model"], results_df["r2_log"], color="#00A699")
    ax.invert_yaxis()
    ax.set_xlabel("Test R² (log1p price)")
    ax.set_title("Model Comparison on San Francisco Airbnb Price Prediction")
    for idx, val in enumerate(results_df["r2_log"]):
        ax.text(max(val, 0) + 0.01, idx, f"{val:.4f}", va="center")
    fig.tight_layout()
    fig.savefig(f_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    return results_df, best_pipeline
