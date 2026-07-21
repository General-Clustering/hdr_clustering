from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike

from ._ellipsoid import HDREllipsoid
from ._utils import (
    as_2d_array,
    build_hdr_ellipsoids,
    connected_components,
    intersection_graph,
    labels_from_clusters,
    pairwise_squared_distances,
    resolve_n_jobs,
)


class HDRPlusPlusMerge:
    """HDR++ Merge clustering.

    The algorithm initializes centers with k-means++ sampling, assigns points to
    the nearest initial center, then repeatedly merges clusters whose HDR
    ellipsoids intersect.
    """

    def __init__(
        self,
        kmax: int = 20,
        confidence: float = 0.99,
        random_state: Optional[int] = None,
        ridge: float = 1e-6,
        max_iter: int = 100,
        n_jobs: Optional[int] = None,
    ) -> None:
        self.kmax = int(kmax)
        self.confidence = float(confidence)
        self.random_state = random_state
        self.ridge = float(ridge)
        self.max_iter = int(max_iter)
        self.n_jobs = resolve_n_jobs(n_jobs)

        self.labels_: np.ndarray | None = None
        self.cluster_centers_: np.ndarray | None = None
        self.n_clusters_: int | None = None
        self.ellipsoids_: list[HDREllipsoid] | None = None

        self.labels: np.ndarray | None = None
        self.k: int | None = None
        self.m: int | None = None
        self.centroids: np.ndarray | None = None

    def fit(self, X: ArrayLike, y: object | None = None) -> "HDRPlusPlusMerge":
        X_array = as_2d_array(X)
        n_samples = X_array.shape[0]
        init_centers = self._kmeans_plus_plus_init(X_array, min(self.kmax, n_samples))
        initial_distances = pairwise_squared_distances(X_array, init_centers)
        initial_labels = np.argmin(initial_distances, axis=1)
        clusters = [
            indices
            for center_id in range(init_centers.shape[0])
            if (indices := np.flatnonzero(initial_labels == center_id)).size > 0
        ]

        for _ in range(self.max_iter):
            if len(clusters) <= 1:
                break

            ellipsoids = build_hdr_ellipsoids(
                X_array,
                clusters,
                confidence=self.confidence,
                ridge=self.ridge,
                n_jobs=self.n_jobs,
            )
            adjacency, any_intersection = intersection_graph(ellipsoids, n_jobs=self.n_jobs)
            if not any_intersection:
                break

            components = connected_components(adjacency)
            clusters = [
                np.unique(np.concatenate([clusters[cluster_id] for cluster_id in component]))
                for component in components
            ]

        self.ellipsoids_ = build_hdr_ellipsoids(
            X_array,
            clusters,
            confidence=self.confidence,
            ridge=self.ridge,
            n_jobs=self.n_jobs,
        )
        self.n_clusters_ = len(clusters)
        self.cluster_centers_ = np.vstack([ellipsoid.center for ellipsoid in self.ellipsoids_])
        self.labels_ = labels_from_clusters(n_samples, clusters)

        self.labels = self.labels_
        self.k = self.n_clusters_
        self.m = self.n_clusters_
        self.centroids = self.cluster_centers_
        return self

    def fit_predict(self, X: ArrayLike, y: object | None = None) -> np.ndarray:
        return self.fit(X, y=y).labels_

    def predict(self, X: ArrayLike) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Call fit(X) before predict(X).")
        X_array = as_2d_array(X)
        distances = pairwise_squared_distances(X_array, self.cluster_centers_)
        return np.argmin(distances, axis=1)

    def _kmeans_plus_plus_init(self, X: np.ndarray, k: int) -> np.ndarray:
        n_samples = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        centers = [X[rng.integers(0, n_samples)]]

        for _ in range(1, k):
            distances = np.min(pairwise_squared_distances(X, np.vstack(centers)), axis=1)
            total = float(np.sum(distances))
            if not np.isfinite(total) or total <= 0.0:
                break
            probabilities = distances / total
            probabilities = np.clip(probabilities, 0.0, 1.0)
            probabilities = probabilities / float(np.sum(probabilities))
            centers.append(X[rng.choice(n_samples, p=probabilities)])

        return np.vstack(centers)


KMeansPPHDRMerge = HDRPlusPlusMerge

