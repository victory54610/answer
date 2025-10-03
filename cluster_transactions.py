#!/usr/bin/env python3
"""
Cluster and visualize transactions.csv with KMeans (auto K via silhouette).
Outputs figures and labeled CSVs into outputs/transactions_clustering.

Expected columns:
- amount
- hour_of_day (0-23)
- merchant_risk (0-1)
- user_7d_txn_cnt
- geo_km_from_home
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Use a non-interactive backend for headless environments
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS: List[str] = [
    "amount",
    "hour_of_day",
    "merchant_risk",
    "user_7d_txn_cnt",
    "geo_km_from_home",
]


@dataclass
class ClusteringResults:
    best_k: int
    model: KMeans
    labels: np.ndarray
    X_scaled: np.ndarray
    scaler: StandardScaler
    silhouette_scores_by_k: Dict[int, float]
    inertias_by_k: Dict[int, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cluster and visualize transactions with KMeans",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", "-i", default="transactions.csv", help="Path to CSV input")
    parser.add_argument(
        "--output-dir", "-o", default=os.path.join("outputs", "transactions_clustering"),
        help="Directory to write outputs",
    )
    parser.add_argument("--min-k", type=int, default=2, help="Minimum K for search")
    parser.add_argument("--max-k", type=int, default=8, help="Maximum K for search")
    parser.add_argument(
        "--k", type=int, default=None, help="If provided, use this K instead of auto-select",
    )
    parser.add_argument(
        "--no-boxplots", action="store_true", help="Disable feature boxplots by cluster"
    )
    parser.add_argument(
        "--random-state", type=int, default=42, help="Random seed for reproducibility"
    )
    return parser.parse_args()


def ensure_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_and_prepare_data(csv_path: str, features: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not os.path.exists(csv_path):
        print(f"[ERROR] Input file not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)

    missing_cols = [c for c in features if c not in df.columns]
    if missing_cols:
        print(f"[ERROR] Missing required columns in CSV: {missing_cols}")
        print(f"Columns found: {list(df.columns)}")
        sys.exit(1)

    # Coerce to numeric and drop rows with NA in any feature
    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    before_rows = len(df)
    df_clean = df.dropna(subset=features).copy()
    dropped = before_rows - len(df_clean)
    if dropped > 0:
        print(f"[INFO] Dropped {dropped} rows with missing/invalid feature values")

    X = df_clean[features].copy()
    return df_clean, X


def scale_features(X: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)
    return X_scaled, scaler


def evaluate_kmeans_over_k(
    X_scaled: np.ndarray, k_values: List[int], random_state: int
) -> Tuple[Dict[int, float], Dict[int, float]]:
    silhouette_scores_by_k: Dict[int, float] = {}
    inertias_by_k: Dict[int, float] = {}

    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = model.fit_predict(X_scaled)
        # Silhouette score is undefined for k=1; we ensure k>=2 in callers
        score = silhouette_score(X_scaled, labels)
        silhouette_scores_by_k[k] = float(score)
        inertias_by_k[k] = float(model.inertia_)
        print(f"[DEBUG] k={k}, silhouette={score:.4f}, inertia={model.inertia_:.2f}")

    return silhouette_scores_by_k, inertias_by_k


def select_best_k(silhouette_scores_by_k: Dict[int, float]) -> int:
    # Choose the k with the maximum silhouette score; tie-breaker: smaller k
    best_k = max(silhouette_scores_by_k.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return best_k


def fit_final_kmeans(X_scaled: np.ndarray, k: int, random_state: int) -> Tuple[KMeans, np.ndarray]:
    model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = model.fit_predict(X_scaled)
    return model, labels


def plot_silhouette_scores(scores: Dict[int, float], out_path: str) -> None:
    ks = sorted(scores.keys())
    vals = [scores[k] for k in ks]
    plt.figure(figsize=(6, 4))
    plt.plot(ks, vals, marker="o")
    plt.xlabel("簇数量 K")
    plt.ylabel("Silhouette 得分")
    plt.title("不同 K 的 Silhouette 得分")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_elbow(inertias: Dict[int, float], out_path: str) -> None:
    ks = sorted(inertias.keys())
    vals = [inertias[k] for k in ks]
    plt.figure(figsize=(6, 4))
    plt.plot(ks, vals, marker="o")
    plt.xlabel("簇数量 K")
    plt.ylabel("KMeans Inertia")
    plt.title("Elbow 曲线 (Inertia vs K)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_silhouette_diagram(
    X_scaled: np.ndarray, labels: np.ndarray, out_path: str
) -> None:
    k = len(np.unique(labels))
    sample_silhouette_values = silhouette_samples(X_scaled, labels)
    y_lower = 10
    plt.figure(figsize=(7, 5))

    for cluster_label in range(k):
        cluster_values = sample_silhouette_values[labels == cluster_label]
        cluster_values.sort()
        cluster_size = cluster_values.shape[0]
        y_upper = y_lower + cluster_size
        color = sns.color_palette("tab10", k)[cluster_label]
        plt.fill_betweenx(
            np.arange(y_lower, y_upper), 0, cluster_values, facecolor=color, edgecolor=color, alpha=0.7
        )
        plt.text(-0.05, y_lower + 0.5 * cluster_size, str(cluster_label))
        y_lower = y_upper + 10

    plt.axvline(x=np.mean(sample_silhouette_values), color="red", linestyle="--", linewidth=1)
    plt.xlabel("每个样本的 Silhouette 值")
    plt.ylabel("样本索引 (按簇分组)")
    plt.title(f"Silhouette 图 (K={k})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_pca_scatter(
    X_scaled: np.ndarray, labels: np.ndarray, out_path: str, title: str = "PCA 2D 聚类可视化"
) -> None:
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)
    plt.figure(figsize=(6, 5))
    palette = sns.color_palette("tab10", len(np.unique(labels)))
    sns.scatterplot(x=X_2d[:, 0], y=X_2d[:, 1], hue=labels, palette=palette, s=30, linewidth=0, legend="full")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title(title)
    plt.legend(title="簇标签", loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_feature_boxplots(
    df_with_labels: pd.DataFrame, features: List[str], label_col: str, out_path: str
) -> None:
    n_features = len(features)
    n_cols = 3
    n_rows = int(np.ceil(n_features / n_cols))
    plt.figure(figsize=(n_cols * 4, n_rows * 3.5))
    for idx, feat in enumerate(features, start=1):
        ax = plt.subplot(n_rows, n_cols, idx)
        sns.boxplot(data=df_with_labels, x=label_col, y=feat, palette="tab10", ax=ax)
        ax.set_title(f"{feat} 按簇分布")
        ax.set_xlabel("簇标签")
        ax.set_ylabel(feat)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def inverse_transform_centroids(
    model: KMeans, scaler: StandardScaler, feature_names: List[str]
) -> pd.DataFrame:
    centers_scaled = model.cluster_centers_
    centers = scaler.inverse_transform(centers_scaled)
    centers_df = pd.DataFrame(centers, columns=feature_names)
    centers_df.insert(0, "cluster", np.arange(len(centers_df)))
    return centers_df


def run_clustering(
    csv_path: str,
    output_dir: str,
    min_k: int,
    max_k: int,
    fixed_k: Optional[int],
    random_state: int,
    enable_boxplots: bool,
) -> ClusteringResults:
    ensure_output_dir(output_dir)

    df, X = load_and_prepare_data(csv_path, FEATURE_COLUMNS)
    X_scaled, scaler = scale_features(X)

    if fixed_k is not None:
        if fixed_k < 2:
            print("[ERROR] --k must be >= 2 for silhouette to be defined.")
            sys.exit(2)
        k_values = list(range(min_k, max_k + 1)) if fixed_k is None else [fixed_k]
        silhouette_scores_by_k, inertias_by_k = evaluate_kmeans_over_k(
            X_scaled, k_values, random_state
        )
        best_k = fixed_k
    else:
        k_values = list(range(max(2, min_k), max_k + 1))
        silhouette_scores_by_k, inertias_by_k = evaluate_kmeans_over_k(
            X_scaled, k_values, random_state
        )
        best_k = select_best_k(silhouette_scores_by_k)

    print(f"[INFO] Selected K = {best_k}")

    # Fit final model
    model, labels = fit_final_kmeans(X_scaled, best_k, random_state)

    # Attach labels and save CSV
    df_with_labels = df.copy()
    df_with_labels.insert(0, "cluster", labels)
    labeled_csv_path = os.path.join(output_dir, "transactions_with_clusters.csv")
    df_with_labels.to_csv(labeled_csv_path, index=False)
    print(f"[INFO] Wrote labeled data to: {labeled_csv_path}")

    # Save summary with centroids in original scale
    centers_df = inverse_transform_centroids(model, scaler, FEATURE_COLUMNS)
    counts = df_with_labels["cluster"].value_counts().sort_index()
    centers_df["count"] = counts.values
    summary_csv_path = os.path.join(output_dir, "cluster_summary.csv")
    centers_df.to_csv(summary_csv_path, index=False)
    print(f"[INFO] Wrote cluster summary to: {summary_csv_path}")

    # Plots
    plot_silhouette_scores(
        silhouette_scores_by_k, os.path.join(output_dir, "silhouette_scores.png")
    )
    plot_elbow(inertias_by_k, os.path.join(output_dir, "elbow_inertia.png"))
    plot_silhouette_diagram(
        X_scaled, labels, os.path.join(output_dir, f"silhouette_k_{best_k}.png")
    )
    plot_pca_scatter(
        X_scaled, labels, os.path.join(output_dir, "pca_clusters.png"),
        title=f"PCA 2D 聚类可视化 (K={best_k})",
    )

    if enable_boxplots:
        plot_feature_boxplots(
            df_with_labels, FEATURE_COLUMNS, "cluster", os.path.join(output_dir, "feature_boxplots_by_cluster.png")
        )

    return ClusteringResults(
        best_k=best_k,
        model=model,
        labels=labels,
        X_scaled=X_scaled,
        scaler=scaler,
        silhouette_scores_by_k=silhouette_scores_by_k,
        inertias_by_k=inertias_by_k,
    )


def main() -> None:
    args = parse_args()

    results = run_clustering(
        csv_path=args.input,
        output_dir=args.output_dir,
        min_k=args.min_k,
        max_k=args.max_k,
        fixed_k=args.k,
        random_state=args.random_state,
        enable_boxplots=(not args.no_boxplots),
    )

    # Print a concise summary
    print("\n=== 聚类完成 ===")
    print(f"最佳 K: {results.best_k}")
    print("Silhouette 分数：")
    for k in sorted(results.silhouette_scores_by_k):
        print(f"  K={k}: {results.silhouette_scores_by_k[k]:.4f}")


if __name__ == "__main__":
    main()
