"""Command-line interface for Airbnb Price Prediction & Host Segmentation."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from airbnb_pricing.data.cleaner import clean_listings
from airbnb_pricing.data.loader import load_listings
from airbnb_pricing.eda.analyze import generate_eda_report
from airbnb_pricing.features.engineering import (
    SF_DOWNTOWN_LAT,
    SF_DOWNTOWN_LON,
    SF_WHARF_LAT,
    SF_WHARF_LON,
    engineer_features,
    haversine_km,
)
from airbnb_pricing.models.clustering import run_host_clustering
from airbnb_pricing.models.train import DEFAULT_MODELS_DIR, train_and_compare


def _load_prepared_data(data_path: str | None = None) -> pd.DataFrame:
    raw = load_listings(data_path)
    cleaned = clean_listings(raw)
    return engineer_features(cleaned)


def cmd_eda(args: argparse.Namespace) -> None:
    df = _load_prepared_data(args.data)
    summary = generate_eda_report(df)
    print(f"EDA complete: {summary['n_listings']} listings, median=${summary['price_median_usd']}")


def cmd_train(args: argparse.Namespace) -> None:
    df = _load_prepared_data(args.data)
    results_df, _ = train_and_compare(df)
    print(results_df.to_string(index=False))


def cmd_cluster(args: argparse.Namespace) -> None:
    df = _load_prepared_data(args.data)
    best_k, best_sil, summary = run_host_clustering(df, n_clusters=args.k)
    print(f"Clustering complete: k={best_k}, silhouette={best_sil}")
    print(summary.to_string(index=False))


def cmd_predict(args: argparse.Namespace) -> None:
    model_path = Path(args.model) if args.model else DEFAULT_MODELS_DIR / "best_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run 'airbnb-pricing train' first."
        )
    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]

    row: dict[str, object] = {col: np.nan for col in feature_columns}
    row.update(
        {
            "accommodates": float(args.accommodates),
            "bedrooms": float(args.bedrooms),
            "bathrooms_num": float(args.bathrooms),
            "minimum_nights": float(args.minimum_nights),
            "amenities_count": float(args.amenities_count),
            "room_type": args.room_type,
            "neighbourhood_cleansed": args.neighbourhood,
            "latitude": float(args.lat),
            "longitude": float(args.lon),
            "dist_to_downtown_km": float(
                haversine_km(np.array([args.lat]), np.array([args.lon]), SF_DOWNTOWN_LAT, SF_DOWNTOWN_LON)[0]
            ),
            "dist_to_wharf_km": float(
                haversine_km(np.array([args.lat]), np.array([args.lon]), SF_WHARF_LAT, SF_WHARF_LON)[0]
            ),
        }
    )

    input_df = pd.DataFrame([{col: row.get(col, np.nan) for col in feature_columns}])
    pred_log = float(pipeline.predict(input_df)[0])
    pred_usd = float(np.expm1(pred_log))
    print(f"Model: {artifact['model_name']}")
    print(f"Predicted nightly price: ${pred_usd:.2f} (log1p={pred_log:.4f})")


def cmd_run_all(args: argparse.Namespace) -> None:
    df = _load_prepared_data(args.data)
    summary = generate_eda_report(df)
    print(f"[EDA] {summary['n_listings']} listings analyzed, median=${summary['price_median_usd']}")
    results_df, _ = train_and_compare(df)
    print("\n[Train] Model Comparison:")
    print(results_df.to_string(index=False))
    best_k, best_sil, cluster_summary = run_host_clustering(df)
    print(f"\n[Cluster] k={best_k}, silhouette={best_sil}")
    print(cluster_summary.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airbnb-pricing",
        description="Airbnb Price Prediction & Host Segmentation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eda = sub.add_parser("eda", help="Generate EDA plots and summary JSON")
    p_eda.add_argument("--data", default=None, help="Path to listings.csv")
    p_eda.set_defaults(func=cmd_eda)

    p_train = sub.add_parser("train", help="Train and compare regression models")
    p_train.add_argument("--data", default=None, help="Path to listings.csv")
    p_train.set_defaults(func=cmd_train)

    p_cluster = sub.add_parser("cluster", help="Run silhouette-tuned K-Means clustering")
    p_cluster.add_argument("--data", default=None, help="Path to listings.csv")
    p_cluster.add_argument("--k", type=int, default=None, help="Optional fixed number of clusters")
    p_cluster.set_defaults(func=cmd_cluster)

    p_pred = sub.add_parser("predict", help="Predict nightly price for a listing")
    p_pred.add_argument("--model", default=None, help="Path to best_model.joblib")
    p_pred.add_argument("--accommodates", type=int, default=2)
    p_pred.add_argument("--bedrooms", type=float, default=1.0)
    p_pred.add_argument("--bathrooms", type=float, default=1.0)
    p_pred.add_argument("--minimum-nights", type=int, default=2)
    p_pred.add_argument("--amenities-count", type=int, default=25)
    p_pred.add_argument("--room-type", default="Entire home/apt")
    p_pred.add_argument("--neighbourhood", default="Mission")
    p_pred.add_argument("--lat", type=float, default=37.7599)
    p_pred.add_argument("--lon", type=float, default=-122.4148)
    p_pred.set_defaults(func=cmd_predict)

    p_all = sub.add_parser("run-all", help="Run EDA, training, and clustering end-to-end")
    p_all.add_argument("--data", default=None, help="Path to listings.csv")
    p_all.set_defaults(func=cmd_run_all)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
