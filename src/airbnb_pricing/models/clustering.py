"""Host and listing segmentation using silhouette-tuned K-Means clustering."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = [
    "log_price",
    "accommodates",
    "bedrooms",
    "bathrooms_num",
    "minimum_nights",
    "host_listings_count",
    "amenities_count",
    "dist_to_downtown_km",
    "availability_365",
]

DEFAULT_REPORTS_DIR = Path(__file__).resolve().parents[3] / "reports"


def run_host_clustering(
    df: pd.DataFrame,
    k_range: range = range(2, 8),
    n_clusters: int | None = None,
    random_state: int = 42,
    reports_dir: str | Path | None = None,
) -> tuple[int, float, pd.DataFrame]:
    """Segment listings/hosts using K-Means (excluding ``id``) with PCA visualization.

    If ``n_clusters`` is None, selects ``k`` from ``k_range`` maximizing Silhouette score.
    Returns ``(best_k, best_silhouette, cluster_profiles_df)``.
    """
    r_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    f_dir = r_dir / "figures"
    r_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    cols = [c for c in CLUSTER_FEATURES if c in df.columns]
    prep = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = prep.fit_transform(df[cols])

    k_scores: list[dict] = []
    models: dict[int, KMeans] = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels, sample_size=min(2000, len(X_scaled)), random_state=random_state))
        k_scores.append({"k": k, "inertia": float(km.inertia_), "silhouette": sil})
        models[k] = km

    scores_df = pd.DataFrame(k_scores)
    if n_clusters is None:
        best_row = scores_df.loc[scores_df["silhouette"].idxmax()]
        best_k = int(best_row["k"])
        best_sil = float(best_row["silhouette"])
    else:
        best_k = int(n_clusters)
        best_sil = float(scores_df.loc[scores_df["k"] == best_k, "silhouette"].iloc[0])

    best_model = models[best_k]
    labels = best_model.labels_

    # Profile clusters in interpretable original units
    profile_df = df[cols].copy()
    if "price" in df.columns:
        profile_df["price_usd"] = df["price"]
    profile_df["cluster"] = labels

    summary = (
        profile_df.groupby("cluster")
        .agg(
            listing_count=("cluster", "count"),
            **{
                col: (col, "mean")
                for col in (["price_usd"] if "price_usd" in profile_df.columns else []) + cols
            },
        )
        .round(2)
        .reset_index()
    )
    summary.to_csv(r_dir / "cluster_profiles.csv", index=False)

    # Plot Elbow & Silhouette
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(scores_df["k"], scores_df["inertia"], marker="o", color="#484848")
    axes[0].set_title("K-Means Elbow Curve (Inertia)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(scores_df["k"], scores_df["silhouette"], marker="o", color="#00A699")
    axes[1].axvline(best_k, linestyle="--", color="#FF5A5F", label=f"Selected k={best_k}")
    axes[1].set_title("Silhouette Score vs k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(f_dir / "clusters_silhouette_elbow.png", dpi=150)
    plt.close(fig)

    # Plot 2D PCA projection
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=12, alpha=0.65)
    plt.colorbar(scatter, ax=ax, label="Cluster")
    ax.set_title(f"Airbnb Host & Listing Segments (K-Means k={best_k}, PCA 2D)")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    fig.tight_layout()
    fig.savefig(f_dir / "clusters_pca.png", dpi=150)
    plt.close(fig)

    return best_k, round(best_sil, 4), summary
