"""
KMeans Clustering Demo - Data Mining Experiments.

Generates synthetic customer-like data (age, annual income, spending
score), standardizes the features, clusters customers into segments
with KMeans, and evaluates the result with the silhouette score.

Author: Sania Qamar (UMT Lahore)
Requirements: pip install scikit-learn numpy
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["age", "annual_income_k", "spending_score"]


def make_customers(n: int = 300, seed: int = 42) -> np.ndarray:
    """Synthetic customer data with three natural segments."""
    centers = [[25, 30, 80],    # young, lower income, high spending
               [45, 90, 50],    # mid-career, high income, moderate
               [60, 60, 20]]    # older, moderate income, low spending
    X, _ = make_blobs(n_samples=n, centers=centers,
                      cluster_std=[5, 10, 12], random_state=seed)
    return X


def main() -> None:
    X = make_customers()

    # Scaling matters: KMeans uses Euclidean distance, so features on
    # larger scales (income) would otherwise dominate the result.
    X_scaled = StandardScaler().fit_transform(X)

    model = KMeans(n_clusters=3, n_init=10, random_state=42)
    labels = model.fit_predict(X_scaled)

    print(f"Silhouette score: {silhouette_score(X_scaled, labels):.3f}")
    for cluster in range(3):
        members = X[labels == cluster]
        means = ", ".join(f"{f}={v:.1f}"
                           for f, v in zip(FEATURES, members.mean(axis=0)))
        print(f"Cluster {cluster}: {len(members):>3} customers | {means}")


if __name__ == "__main__":
    main()
