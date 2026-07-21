from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike
from sklearn.cluster import KMeans

from ._ellipsoid import HDREllipsoid
from ._utils import (
    as_2d_array,
    build_hdr_ellipsoids,
    connected_components,
    intersection_graph,
    non_empty_label_clusters,
    pairwise_squared_distances,
    resolve_n_jobs,
)


class HDRXMeans:
    """HDR X-Means clustering.

    The algorithm starts from `kmax`, repeatedly fits k-means, builds one HDR
    ellipsoid per non-empty cluster, and decreases the number of clusters when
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
        n_init: int = 10,
    ) -> None:
        self.kmax = int(kmax)
        self.confidence = float(confidence)
        self.random_state = random_state
        self.ridge = float(ridge)
        self.max_iter = int(max_iter)
        self.n_jobs = resolve_n_jobs(n_jobs)
        self.n_init = int(n_init)

        self.labels_: np.ndarray | None = None
        self.cluster_centers_: np.ndarray | None = None
        self.n_clusters_: int | None = None
        self.ellipsoids_: list[HDREllipsoid] | None = None

        self.labels: np.ndarray | None = None
        self.k: int | None = None
        self.m: int | None = None
        self.centroids: np.ndarray | None = None
        self.cluster_points: list[np.ndarray] | None = None

    def fit(self, X: ArrayLike, y: object | None = None) -> "HDRXMeans":
        X_array = as_2d_array(X)
        k = min(int(self.kmax), X_array.shape[0])

        for _ in range(self.max_iter):
            if k <= 1:
                break

            labels = self._fit_kmeans(X_array, k).labels_
            clusters = non_empty_label_clusters(labels, k)
            k = len(clusters)
            if k <= 1:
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

            new_k = len(connected_components(adjacency))
            if new_k == k:
                break
            k = new_k

        final_model = self._fit_kmeans(X_array, max(1, k))
        final_labels = final_model.labels_
        final_clusters = non_empty_label_clusters(final_labels, max(1, k))

        self.labels_ = final_labels
        self.cluster_centers_ = final_model.cluster_centers_
        self.n_clusters_ = int(max(1, k))
        self.ellipsoids_ = build_hdr_ellipsoids(
            X_array,
            final_clusters,
            confidence=self.confidence,
            ridge=self.ridge,
            n_jobs=self.n_jobs,
        )

        self.labels = self.labels_
        self.k = self.n_clusters_
        self.m = self.n_clusters_
        self.centroids = self.cluster_centers_
        self.cluster_points = [final_labels == cluster_id for cluster_id in range(self.n_clusters_)]
        return self

    def fit_predict(self, X: ArrayLike, y: object | None = None) -> np.ndarray:
        return self.fit(X, y=y).labels_

    def predict(self, X: ArrayLike) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Call fit(X) before predict(X).")
        X_array = as_2d_array(X, name="X")
        distances = pairwise_squared_distances(X_array, self.cluster_centers_)
        return np.argmin(distances, axis=1)

    def _fit_kmeans(self, X: np.ndarray, k: int) -> KMeans:
        return KMeans(
            n_clusters=k,
            n_init=self.n_init,
            random_state=self.random_state,
        ).fit(X)


class XMeansHDR(HDRXMeans):
    """Backward-compatible wrapper for the previous `XMeansHDR(X, ...).fit()` API."""

    def __init__(
        self,
        X: ArrayLike | None = None,
        kmax: int = 20,
        confidence: float = 0.99,
        use_optimal_k_means: bool = True,
        random_state: Optional[int] = None,
        ridge: float = 1e-6,
        max_iter: int = 100,
        n_jobs: Optional[int] = None,
        n_init: int = 10,
    ) -> None:
        super().__init__(
            kmax=kmax,
            confidence=confidence,
            random_state=random_state,
            ridge=ridge,
            max_iter=max_iter,
            n_jobs=n_jobs,
            n_init=n_init,
        )
        self.X = None if X is None else as_2d_array(X)
        self.num = None if self.X is None else self.X.shape[0]
        self.KMax = self.kmax
        self.use_optimal_k_means = use_optimal_k_means

    def fit(self, X: ArrayLike | None = None, y: object | None = None) -> "XMeansHDR":
        if X is None:
            if self.X is None:
                raise ValueError("X must be passed to fit(X) or to XMeansHDR(X, ...).")
            X = self.X
        return super().fit(X, y=y)

