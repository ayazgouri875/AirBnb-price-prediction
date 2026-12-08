"""Exploratory data analysis and visualization generation."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DEFAULT_FIGURES_DIR = Path(__file__).resolve().parents[3] / "reports" / "figures"
DEFAULT_REPORTS_DIR = Path(__file__).resolve().parents[3] / "reports"


def generate_eda_report(
    df: pd.DataFrame,
    figures_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
) -> dict:
    """Generate EDA plots and summary statistics JSON from engineered listings data."""
    fig_dir = Path(figures_dir) if figures_dir is not None else DEFAULT_FIGURES_DIR
    rep_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", palette="muted")

    # 1. Price vs Log Price Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df["price"], bins=50, kde=True, ax=axes[0], color="#FF5A5F")
    axes[0].set_title("Nightly Price Distribution (USD)")
    axes[0].set_xlabel("Price ($)")

    sns.histplot(df["log_price"], bins=50, kde=True, ax=axes[1], color="#00A699")
    axes[1].set_title("Log-Transformed Price Distribution (log1p)")
    axes[1].set_xlabel("log1p(Price)")
    fig.tight_layout()
    fig.savefig(fig_dir / "price_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Room Type vs Log Price
    if "room_type" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        order = df.groupby("room_type")["log_price"].median().sort_values(ascending=False).index
        sns.boxplot(data=df, x="room_type", y="log_price", order=order, ax=ax)
        ax.set_title("Log Price by Room Type")
        ax.set_xlabel("Room Type")
        ax.set_ylabel("log1p(Price)")
        fig.tight_layout()
        fig.savefig(fig_dir / "room_type_vs_price.png", dpi=150)
        plt.close(fig)

    # 3. Top 15 Neighbourhoods by Listing Count
    if "neighbourhood_cleansed" in df.columns:
        top_neigh = df["neighbourhood_cleansed"].value_counts().head(15)
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.barplot(x=top_neigh.values, y=top_neigh.index, ax=ax, color="#484848")
        ax.set_title("Top 15 San Francisco Neighbourhoods by Listing Count")
        ax.set_xlabel("Number of Listings")
        ax.set_ylabel("Neighbourhood")
        fig.tight_layout()
        fig.savefig(fig_dir / "top_neighbourhoods.png", dpi=150)
        plt.close(fig)

    # 4. Correlation Heatmap of Key Numeric Features
    corr_cols = [
        c
        for c in [
            "log_price",
            "accommodates",
            "bedrooms",
            "beds",
            "bathrooms_num",
            "amenities_count",
            "dist_to_downtown_km",
            "number_of_reviews",
            "review_scores_mean",
            "host_listings_count",
            "availability_365",
        ]
        if c in df.columns
    ]
    if len(corr_cols) >= 3:
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Correlation Heatmap of Key Features")
        fig.tight_layout()
        fig.savefig(fig_dir / "correlation_heatmap.png", dpi=150)
        plt.close(fig)

    # 5. Geospatial Price Scatter
    if {"latitude", "longitude", "log_price"}.issubset(df.columns):
        fig, ax = plt.subplots(figsize=(8, 7))
        sc = ax.scatter(
            df["longitude"],
            df["latitude"],
            c=df["log_price"],
            cmap="viridis",
            s=10,
            alpha=0.6,
        )
        plt.colorbar(sc, ax=ax, label="log1p(Price)")
        ax.set_title("San Francisco Airbnb Geospatial Price Map")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        fig.tight_layout()
        fig.savefig(fig_dir / "geospatial_price_map.png", dpi=150)
        plt.close(fig)

    summary = {
        "n_listings": int(len(df)),
        "price_mean_usd": round(float(df["price"].mean()), 2),
        "price_median_usd": round(float(df["price"].median()), 2),
        "price_min_usd": round(float(df["price"].min()), 2),
        "price_max_usd": round(float(df["price"].max()), 2),
        "room_type_counts": df["room_type"].value_counts().to_dict() if "room_type" in df.columns else {},
        "top_5_neighbourhoods": (
            df["neighbourhood_cleansed"].value_counts().head(5).to_dict()
            if "neighbourhood_cleansed" in df.columns
            else {}
        ),
    }

    with open(rep_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
